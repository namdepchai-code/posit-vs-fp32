"""Train the CIFAR-10 Posit configuration from the FP32 warm-up export."""

from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import file_digest
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter, sleep
from zipfile import ZIP_DEFLATED, ZipFile, is_zipfile
import csv
import json
import os
import shutil

import numpy as np

from cifar_data import CLASSES, balanced_prefix, batches
from diagnostics import (
    TRACE_COLUMNS, UPDATE_COLUMNS, DiagnosticTrace, class_counts, diagnostics_markdown, interpret_diagnostics,
    paired_delta,
)
from paper_resnet import CifarResNet18, PositSGD
from posit_codec import integer_cuda_peak, integer_dot_info
from measurements70 import (
    PREDICTION_COLUMNS, PeakRSS, classifier_summary, confusion_rows, cpu_device_label,
    inventory70, prediction_rows, write_packed_model,
)
from scaled_posit import (
    Domain, Precision, Tensor, as_fraction, cast, codec, cross_entropy, literal, scaled_encode, summed_fraction,
)


RECIPE = "cifar10-lu2019-paper-p8a-fp32-70ep-v1"
PAPER_POSIT = "P8a"
LAYER_ENGINE = "layer_posit_torch_fp32_mac"
FULL_COUNTS = (45_000, 5_000, 10_000)
CURVE_COLUMNS = ["epoch", "phase", "learning_rate", "train_samples", "train_loss", "train_top1_pct",
                 "val_loss", "val_top1_pct", "train_seconds"]


@dataclass(frozen=True)
class Options:
    epochs: int
    warm_epochs: int
    width: int
    batch_size: int
    calibration_batches: int
    seed: int = 17
    lr: str = "0.1"
    momentum: str = "0.9"
    decay: str = "0.0005"
    sigma: int = 2
    milestones: tuple = (14, 35, 58)
    val_every: int = 1

    def check(self):
        if not 0 < self.warm_epochs < self.epochs:
            raise ValueError("Set 0 < WARMUP_EPOCHS < EPOCHS.")
        if min(self.width, self.batch_size, self.calibration_batches, self.val_every) < 1 or self.seed < 0:
            raise ValueError("Width, batch and calibration batches must be positive. Seed must be nonnegative.")
        if Fraction(self.lr) <= 0 or not 0 <= Fraction(self.momentum) < 1 or Fraction(self.decay) < 0:
            raise ValueError("Set LR > 0, 0 <= MOMENTUM < 1 and WEIGHT_DECAY >= 0.")


class Session:
    def __init__(self, minutes=None, steps=None):
        self.until = None if minutes is None else perf_counter() + minutes * 60
        self.steps = steps

    def stop(self):
        return self.steps == 0 or (self.until is not None and perf_counter() >= self.until)

    def tick(self):
        if self.steps is not None:
            self.steps -= 1


def atomic_file(file, writer):
    file.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=file.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        writer(temporary)
        for delay in (0.05, 0.1, 0.2, 0.4, 0.8, 0):
            try:
                temporary.replace(file)
                break
            except PermissionError as error:
                if not delay or os.name != "nt" or error.winerror not in {5, 32, 33}:
                    raise
                sleep(delay)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_file(path, lambda file: file.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"))


def write_csv(path, rows, columns):
    def writer(file):
        with file.open("w", encoding="utf-8", newline="") as stream:
            data = csv.DictWriter(stream, fieldnames=columns)
            data.writeheader()
            data.writerows(rows)
    atomic_file(path, writer)


def find_output(current, previous, relative):
    local = current / relative
    if local.is_file():
        return local
    if previous and (candidate := previous / relative).is_file():
        return candidate
    return None


def carry_file(source, local):
    if source is not None and source != local:
        atomic_file(local, lambda file: shutil.copyfile(source, file))


def emit_slide_bundle(output):
    names = {"metrics.json", "curve70.csv", "val_predictions.csv", "test_predictions.csv", "confusion.csv",
             "diagnostics.md", "diagnostics.json", "quantization.csv", "optimizer_updates.csv", "group_ablation.csv",
             "epoch1_val_predictions.csv", "scales.csv", "comparison.csv", "model_fp32.npz", "model_packed.npz",
             "fp32_tensor_probe.npz", "fp32_warmup.npz"}
    files = sorted(path for path in output.rglob("*") if path.is_file() and path.name in names)
    if files:
        def writer(file):
            with ZipFile(file, "w", compression=ZIP_DEFLATED) as archive:
                for item in files:
                    archive.write(item, item.relative_to(output).as_posix())
        atomic_file(output / "slide_bundle.zip", writer)


def curve_rows(history, phase):
    return [dict(epoch=row["epoch"], phase=phase, learning_rate=row.get("lr_posit", row.get("lr_fp32")),
                 **{key: row.get(key) for key in CURVE_COLUMNS[3:]}) for row in history]


def verify_signature(data, signature, path):
    if data.get("signature") != signature:
        raise ValueError(f"Run settings or CIFAR-10 split differ for {path}. Choose a different output directory.")


def run_signature(options, data):
    return {"recipe": RECIPE, "options": json.loads(json.dumps(asdict(options))), "split": data.fingerprint}


def validate_full_protocol(options, data):
    actual = (len(data.train), len(data.val), len(data.test))
    if options.epochs != 70 or options.warm_epochs != 1 or options.width != 64 or actual != FULL_COUNTS:
        raise ValueError(f"This study requires 70 epochs, 1 FP32 warm-up epoch, width 64 and split {FULL_COUNTS}.")
    if options.sigma != 2:
        raise ValueError("Lu et al.'s calibration for this study uses sigma = 2.")


def should_validate(epoch, options):
    return epoch in (1, options.warm_epochs, options.warm_epochs + 1, options.epochs) or epoch % options.val_every == 0


def locate_fp32_warmup(requested, roots, cache_dir=None):
    member = "FP32/fp32_warmup.npz"
    if requested:
        path = Path(requested).expanduser()
        if path.is_file() and path.suffix.lower() == ".npz":
            return path
        if path.is_file() and path.suffix.lower() == ".zip":
            bundles, candidates = [path], []
        elif path.is_dir():
            bundles = sorted(path.rglob("slide_bundle.zip"))
            candidates = sorted(path.rglob("fp32_warmup.npz"))
        else:
            raise FileNotFoundError(f"FP32_WARMUP must point to the NPZ, a baseline ZIP or its output folder: {path}")
    else:
        roots = [root for root in roots if root.is_dir()]
        candidates = sorted({item.resolve() for root in roots for item in root.rglob("fp32_warmup.npz")})
        bundles = sorted({item.resolve() for root in roots for item in root.rglob("slide_bundle.zip")}) if not candidates else []
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        raise ValueError("Multiple fp32_warmup.npz files found. Set FP32_WARMUP to the export from notebook 00.")
    matching = []
    for path in bundles:
        if is_zipfile(path):
            with ZipFile(path) as archive:
                if member in archive.namelist():
                    matching.append(path)
    if len(matching) > 1:
        raise ValueError("Multiple baseline ZIP files contain fp32_warmup.npz. Choose one using FP32_WARMUP.")
    if matching:
        if cache_dir is None:
            raise ValueError("A cache directory is needed to read the FP32 warm-up from a ZIP.")
        path = matching[0]
        target = Path(cache_dir) / "fp32_warmup.npz"

        def extract(file):
            with ZipFile(path) as archive, archive.open(member) as source, file.open("wb") as output:
                shutil.copyfileobj(source, output)

        atomic_file(target, extract)
        print(f"FP32 warm-up | extracted {member} from {path}", flush=True)
        return target
    raise FileNotFoundError("Missing FP32 epoch-1 checkpoint. Run and save notebook 00, then use Kaggle Add Input "
                            "to attach its Notebook Output containing FP32/fp32_warmup.npz. "
                            "FP32_WARMUP can also point to the mounted NPZ, baseline slide_bundle.zip, or output folder.")


def encode_fp32_state(domain, values):
    # FP32 mantissas are exact integers at 24 bits. Align their binary exponents for RTZ.
    mantissas, exponent = np.frexp(values)
    mantissas = np.ldexp(mantissas, 24).astype(np.int64)
    active = mantissas != 0
    if not np.any(active):
        return Tensor(np.zeros(values.shape, dtype=codec(domain.name).dtype), domain)
    power = int(exponent[active].min())
    shift = np.where(active, exponent - power, 0)
    if int(shift.max()) > 39:
        mantissas = mantissas.astype(object)
    return scaled_encode(domain, mantissas << shift, power - 24)


def load_warmup_into_posit(file, model, optimizer, signature):
    with np.load(file, allow_pickle=False) as archive:
        verify_signature(json.loads(archive["metadata"].item()), signature, file)
        fields = model.fields()
        extra = set(archive.files) - {"metadata"} - {f"field/{name}" for name in fields}
        momentum = {f"momentum/{name}" for name in model.parameters}
        if not extra <= momentum:
            raise ValueError(f"Unexpected FP32 warm-up fields in {file}.")
        for section, names in (("field", fields), ("momentum", model.parameters if optimizer is not None else {})):
            for name, field in names.items():
                key = f"{section}/{name}"
                if section == "momentum" and key not in extra:
                    continue
                value = archive[key]
                if value.dtype != np.float32 or value.shape != field.value.codes.shape or not np.isfinite(value).all():
                    raise ValueError(f"Invalid FP32 warm-up tensor {key} in {file}.")
                role = field.role if section == "field" else "M"
                destination = np.empty(value.shape, dtype=codec(model.precision.domain(role, name, field.bn).name).dtype)
                flat = value.reshape(-1)
                for start in range(0, len(flat), 262_144):
                    region = slice(start, start + 262_144)
                    encoded = model.precision.apply(role, name, encode_fp32_state, flat[region], bn=field.bn)
                    destination.reshape(-1)[region] = encoded.codes
                tensor = Tensor(destination, model.precision.domain(role, name, field.bn))
                if section == "field":
                    field.value = tensor
                else:
                    optimizer.velocity[name] = tensor


def fp32_warmup_scores(samples, rows):
    values = [rows[item.key] for item in samples]
    actual, predicted, equal, losses = zip(*values, strict=True)
    correct = [label == guess for label, guess in zip(actual, predicted, strict=True)]
    count = len(values)
    return dict(samples=count, correct=sum(correct), top1_pct=100 * sum(correct) / count,
                mean_loss=sum(losses) / count, all_equal_logits=sum(equal), correct_by_image=correct,
                predicted_counts=np.bincount(predicted, minlength=len(CLASSES)).tolist(),
                majority_top1_pct=100 * int(np.bincount(actual).max()) / count)


def save_state(file, model, optimizer, signature, progress):
    tensors = {f"field/{name}": field.value for name, field in model.fields().items()}
    if optimizer is not None:
        tensors.update({f"velocity/{name}": value for name, value in optimizer.velocity.items()})
    meta = {"signature": signature, "progress": progress,
            "domains": {name: asdict(t.domain) for name, t in tensors.items()}}

    def writer(path):
        with path.open("wb") as stream:
            np.savez_compressed(stream, metadata=np.array(json.dumps(meta)),
                                **{name: tensor.codes for name, tensor in tensors.items()})
    atomic_file(file, writer)


def load_state(file, model, optimizer, signature, recode=False):
    with np.load(file, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        verify_signature(meta, signature, file)
        fields = model.fields()
        expected = {f"field/{name}" for name in fields}
        if not expected.issubset(meta["domains"]) or set(archive.files) != set(meta["domains"]) | {"metadata"}:
            raise ValueError(f"Incomplete Posit checkpoint {file}.")
        if optimizer is not None:
            optimizer.velocity.clear()
        for key, config in meta["domains"].items():
            kind, name = key.split("/", 1)
            if kind not in {"field", "velocity"} or name not in fields:
                raise ValueError(f"Unexpected value {key} in {file}.")
            field, codes, domain = fields[name], archive[key], Domain(**config)
            fmt = codec(domain.name)
            if (field.value.codes.shape != codes.shape or fmt.dtype != codes.dtype
                    or codes.min() < -fmt.top or codes.max() > fmt.top):
                raise ValueError(f"Invalid Posit codes for {key} in {file}.")
            role = field.role if kind == "field" else "M"
            expected_domain = model.precision.domain(role, name, field.bn)
            if not recode and domain != expected_domain:
                raise ValueError(f"Unexpected Posit format or scale for {key} in {file}.")
            source = Tensor(codes, domain)
            value = (model.precision.apply(role, name, cast, source, bn=field.bn)
                     if recode and model.precision.trace is not None else cast(expected_domain, source))
            if kind == "field":
                field.value = value
            elif optimizer is not None:
                if name not in model.parameters:
                    raise ValueError(f"Momentum is only supported for trainable parameters: {name}.")
                optimizer.velocity[name] = value
    return meta["progress"]


def score(model, samples, batch_size, include_confusion=False, inspect_predictions=False, predictions=None):
    loss = Fraction(0)
    correct = 0
    forward_time = 0.0
    confusion = np.zeros((10, 10), dtype=np.int64)
    all_equal = top_tied = 0
    correct_by_image = []
    latency_ms = []
    domain = model.precision.domain("A", "stem.input")
    for _, x, y, keys in batches(samples, domain, batch_size, with_keys=True):
        start = perf_counter()
        logits = model.forward(x)
        seconds = perf_counter() - start
        forward_time += seconds
        latency_ms.append(seconds * 1000)
        loss += measured_loss(batch_loss(model, logits, y))
        predicted = logits.codes.argmax(axis=1)
        matched = predicted == y
        correct += int(np.count_nonzero(matched))
        if include_confusion or inspect_predictions or predictions is not None:
            np.add.at(confusion, (y, predicted), 1)
        if predictions is not None:
            values = np.ldexp(logits.units.astype(np.float64), logits.power)
            predictions.extend(prediction_rows(keys, y, values))
        if inspect_predictions:
            correct_by_image.extend(matched.tolist())
            highest = logits.codes.max(axis=1, keepdims=True)
            ties = (logits.codes == highest).sum(axis=1)
            top_tied += int(np.count_nonzero(ties > 1))
            all_equal += int(np.count_nonzero(ties == logits.codes.shape[1]))
    result = {"samples": len(samples), "correct": correct, "top1_pct": 100 * correct / len(samples),
              "mean_loss": float(loss / len(samples)), "forward_seconds": forward_time}
    if inspect_predictions:
        actual = confusion.sum(axis=1)
        result.update(actual_counts=actual.tolist(), predicted_counts=confusion.sum(axis=0).tolist(),
                      majority_top1_pct=100 * int(actual.max()) / len(samples), all_equal_logits=all_equal,
                      top_tied_logits=top_tied, correct_by_image=correct_by_image)
    if include_confusion or predictions is not None:
        result.update(classifier_summary(confusion, latency_ms))
    return result, confusion


def batch_loss(model, logits, labels, gradient=False):
    if hasattr(model, "loss"):
        return model.loss(labels, gradient)
    return cross_entropy(model.precision, logits, labels, gradient=gradient)


def measured_loss(values):
    if isinstance(values, np.ndarray):
        return Fraction(float(values.sum(dtype=np.float64)))
    return summed_fraction(values)


def make_posit_objects(name, scales, options, engine=None):
    policy = Precision(name, scales, sigma=options.sigma)
    if engine == LAYER_ENGINE:
        from layer_posit import LayerPositModel, LayerPositSGD
        model = LayerPositModel(policy, options.seed, options.width)
        return model, LayerPositSGD(model, options)
    model = CifarResNet18(policy, options.seed, options.width, initialize=False)
    return model, PositSGD(model, options.momentum, options.decay)


def lr_for(options, epoch):
    drops = sum(epoch > milestone for milestone in options.milestones)
    return literal(Fraction(options.lr) / 10**drops)


def fit_stage(model, opt, data, options, base, previous, stage, signature, session,
              start_epoch, last_epoch, save_every, log_every, validate):
    stage_dir = base / stage
    last_rel, best_rel = Path(stage) / "last.npz", Path(stage) / "best.npz"
    progress = {"epoch": start_epoch, "next_batch": 0, "count": 0, "correct": 0, "loss": "0",
                "seconds": 0.0, "best_correct": -1, "history": []}
    if prior := find_output(base, previous, last_rel):
        progress = load_state(prior, model, opt, signature)
        carry_file(prior, base / last_rel)
        if progress["history"]:
            write_csv(stage_dir / "history.csv", progress["history"], list(progress["history"][0]))
        if validate and progress["best_correct"] >= 0:
            selected = find_output(base, previous, best_rel)
            if selected is None:
                raise FileNotFoundError(f"Missing best checkpoint for {stage}. Resume with both last.npz and best.npz.")
            with np.load(selected, allow_pickle=False) as archive:
                verify_signature(json.loads(archive["metadata"].item()), signature, selected)
            carry_file(selected, base / best_rel)
        print(f"{stage} | resume epoch {progress['epoch']}, batch {progress['next_batch']}", flush=True)
    domain = model.precision.domain("A", "stem.input")
    for epoch in range(progress["epoch"], last_epoch + 1):
        begin = progress["next_batch"]
        if session.stop():
            return None
        lr = lr_for(options, epoch)
        if lr.codes[()] == 0:
            raise ValueError("The scheduled learning rate underflows in Posit16. Increase LR or revise the milestones.")
        accumulated = Fraction(progress["loss"])
        started = perf_counter()
        batch_ready = started
        seconds_after_first = 0.0
        for batch, x, labels in batches(data.train, domain, options.batch_size, options.seed, epoch, begin):
            forward_start = perf_counter()
            logits = model.forward(x, training=True)
            losses, grad = batch_loss(model, logits, labels, gradient=True)
            backward_start = perf_counter()
            model.backward(grad)
            if hasattr(model, "synchronize"):
                model.synchronize()
            sgd_start = perf_counter()
            opt.step(lr)
            if hasattr(model, "synchronize"):
                model.synchronize()
            step_end = perf_counter()
            if batch > begin:
                seconds_after_first += step_end - batch_ready
            loss_sum = measured_loss(losses)
            accumulated += loss_sum
            progress["count"] += len(labels)
            progress["correct"] += int(np.count_nonzero(logits.codes.argmax(axis=1) == labels))
            progress["next_batch"] = batch + 1
            session.tick()
            if log_every and (batch == begin or (batch + 1) in (2, 5) or (batch + 1) % log_every == 0):
                elapsed = progress["seconds"] + perf_counter() - started
                rate = progress["count"] / elapsed
                remaining_minutes = (len(data.train) - progress["count"]) / rate / 60
                if hasattr(model, "synchronize"):
                    backend_timing = " | Posit layer boundaries, native FP32 kernels"
                else:
                    gemm = integer_dot_info()
                    backend_timing = (f" | GEMM calls {gemm['accelerated_calls']} | fallbacks {gemm['fallback_calls']}"
                                      f" | int8 kernels {gemm.get('int8_gemms', 0)}"
                                      f" | bounded FP64 kernels {gemm.get('exact_fp64_gemms', 0)}")
                steady_timing = (f" | {seconds_after_first / (batch - begin):.2f}s/batch excluding first"
                                 if batch > begin else "")
                print(f"{stage} | epoch {epoch} | batch {batch + 1} | loss {float(loss_sum / len(labels)):.5f}"
                      f" | {rate:.2f} images/s | estimated train time left this epoch {remaining_minutes:.1f} min"
                      f" | input {forward_start - batch_ready:.2f}s | forward+loss {backward_start - forward_start:.2f}s"
                      f" | backward {sgd_start - backward_start:.2f}s | SGD {step_end - sgd_start:.2f}s"
                      f"{backend_timing}{steady_timing}", flush=True)
            if session.stop() or (save_every and (batch == 0 or (batch + 1) % save_every == 0)):
                progress["loss"] = str(accumulated)
                progress["seconds"] += perf_counter() - started
                save_state(base / last_rel, model, opt, signature, progress)
                started = perf_counter()
            if session.stop():
                print(f"{stage} | paused after batch {batch + 1}. Resume from {base / last_rel}", flush=True)
                return None
            batch_ready = perf_counter()
        progress["seconds"] += perf_counter() - started
        summary = {"epoch": epoch, "lr_posit": str(as_fraction(lr)), "train_samples": progress["count"],
                   "train_loss": float(accumulated / progress["count"]),
                   "train_top1_pct": 100 * progress["correct"] / progress["count"],
                   "train_seconds": progress["seconds"]}
        summary.update(val_loss=None, val_top1_pct=None)
        if (validate and should_validate(epoch, options)) or (not validate and epoch == options.warm_epochs):
            if session.until is not None:
                progress["loss"] = str(accumulated)
                save_state(base / last_rel, model, opt, signature, progress)
                if session.stop():
                    print(f"{stage} | saved before validation at epoch {epoch} | {base / last_rel}", flush=True)
                    return None
            validation, _ = score(model, data.val, options.batch_size)
            summary.update(val_loss=validation["mean_loss"], val_top1_pct=validation["top1_pct"])
            if validate and validation["correct"] > progress["best_correct"]:
                progress["best_correct"] = validation["correct"]
                save_state(base / best_rel, model, None, signature, {"epoch": epoch, "validation": validation})
        progress["history"].append(summary)
        progress.update(epoch=epoch + 1, next_batch=0, count=0, correct=0, loss="0", seconds=0.0)
        save_state(base / last_rel, model, opt, signature, progress)
        columns = list(summary)
        write_csv(stage_dir / "history.csv", progress["history"], columns)
        print(f"{stage} | epoch {epoch}/{last_epoch} | {summary}", flush=True)
    return progress


def probe_sgd(model, optimizer, data, options, epoch, cap, trace):
    model.precision.trace = trace
    lr = lr_for(options, epoch)
    domain = model.precision.domain("A", "stem.input")
    iterator = batches(data.train, domain, options.batch_size, options.seed, epoch)
    count = 0
    try:
        for _, x, y in islice(iterator, cap):
            logits = model.forward(x, training=True)
            _, grad = batch_loss(model, logits, y, gradient=True)
            model.backward(grad)
            optimizer.step(lr)
            count += len(y)
    finally:
        model.precision.trace = None
    return {"images": count, "epoch_lr": epoch, "lr_posit": str(as_fraction(lr))}


def compare_sigma(name, options, samples, warm_file, warm_signature, calibration, transferred, offsets, engine=None):
    rows = [{"sigma": options.sigma, **transferred}]
    for offset in offsets:
        scales = {key: power + offset if calibration["counts"][key] else power
                  for key, power in calibration["scales"].items()}
        model, _ = make_posit_objects(name, scales, options, engine)
        load_warmup_into_posit(warm_file, model, None, warm_signature)
        result, _ = score(model, samples, options.batch_size, inspect_predictions=True)
        rows.append({"sigma": options.sigma + offset, **result})
    model, _ = make_posit_objects(name, {}, options, engine)
    load_warmup_into_posit(warm_file, model, None, warm_signature)
    result, _ = score(model, samples, options.batch_size, inspect_predictions=True)
    rows.append({"sigma": "scale 1", **result})
    return rows


ABLATION_COLUMNS = ["group", "samples", "top1_pct", "all_equal_logits", "lost", "gained", "delta_pp", "paired_p_value"]


def grouped_activation_probe(model, samples, options):
    reference, _ = score(model, samples, options.batch_size, inspect_predictions=True)
    groups = {"stem": ("stem.", "bn."), "stage1": ("blocks.0.", "blocks.1."),
              "stage2": ("blocks.2.", "blocks.3."), "stage3": ("blocks.4.", "blocks.5."),
              "stage4": ("blocks.6.", "blocks.7."), "head": ("head.",)}
    rows = [dict(group="original", samples=reference["samples"], top1_pct=reference["top1_pct"],
                 all_equal_logits=reference["all_equal_logits"], **paired_delta(reference, reference))]
    try:
        for name, prefixes in groups.items():
            model.precision.promote_activation = lambda key, tags=prefixes: key.startswith(tags)
            row, _ = score(model, samples, options.batch_size, inspect_predictions=True)
            rows.append(dict(group=name, samples=row["samples"], top1_pct=row["top1_pct"],
                             all_equal_logits=row["all_equal_logits"], **paired_delta(reference, row)))
    finally:
        model.precision.promote_activation = None
    return rows


def run_diagnostics(pair, options, data, output, previous, signature, warm_file, calibration, warmup_sha256,
                    val_cap, step_cap, sigma_offsets, ablation_images=16, engine=None):
    warm_signature = {**signature, "stage": "FP32"}
    scales = calibration["scales"]
    available = [(name, path) for name in pair
                 if (path := find_output(output, previous, Path(name) / "last.npz")) is not None]
    if not available:
        print("Diagnostics | Cần ít nhất một checkpoint last.npz của ca Posit sau warm-up.", flush=True)
        return

    samples = balanced_prefix(data.val, val_cap)
    warm_score = fp32_warmup_scores(samples, calibration["validation_by_image"])
    for name, last in available:
        case_signature = {**signature, "stage": name, "scales": scales, "warmup_sha256": warmup_sha256}
        if engine:
            case_signature["posit_engine"] = engine
        metrics_rel = Path(name) / "metrics.json"
        if (previous_metrics := find_output(output, previous, metrics_rel)) and previous_metrics != output / metrics_rel:
            verify_signature(json.loads(previous_metrics.read_text(encoding="utf-8")), case_signature, previous_metrics)
            for filename in ("metrics.json", "curve70.csv", "val_predictions.csv", "test_predictions.csv", "confusion.csv",
                             "model_packed.npz"):
                relative = Path(name) / filename
                carry_file(find_output(output, previous, relative), output / relative)
        model, opt = make_posit_objects(name, scales, options, engine)
        precision = model.precision
        transfer, first, current = map(DiagnosticTrace, ("transfer", "first_sgd", "current_sgd"))
        precision.trace = transfer
        try:
            load_warmup_into_posit(warm_file, model, opt, warm_signature)
            transferred, _ = score(model, samples, options.batch_size, inspect_predictions=True)
        finally:
            precision.trace = None
        probes = {"first_sgd": probe_sgd(model, opt, data, options, options.warm_epochs + 1, step_cap, first)}
        state = load_state(last, model, opt, case_signature)
        final, _ = score(model, samples, options.batch_size, inspect_predictions=True)
        snapshots = {"warmup": warm_score, "transferred": transferred, "current": final}
        current_epoch = min(max(state["epoch"], options.warm_epochs + 1), options.epochs)
        probes["current_sgd"] = probe_sgd(model, opt, data, options, current_epoch, step_cap, current)
        ablations = []
        if best := find_output(output, previous, Path(name) / "best.npz"):
            best_state = load_state(best, model, None, case_signature)
            if state["epoch"] == best_state["epoch"] + 1 and state["next_batch"] == 0:
                snapshots["best"] = final
            else:
                snapshots["best"], _ = score(model, samples, options.batch_size, inspect_predictions=True)
            if ablation_images:
                ablations = grouped_activation_probe(model, balanced_prefix(data.val, ablation_images), options)
        quant_rows = transfer.quantization_rows() + first.quantization_rows() + current.quantization_rows()
        updates = first.update_rows() + current.update_rows()
        train_counts = class_counts(data.train)
        interpretation = interpret_diagnostics(snapshots, train_counts, calibration["images"], state["history"], quant_rows, updates)
        sigma_sweep = []
        shift = interpretation["warmup_to_transferred"]
        transfer_collapsed = transferred["all_equal_logits"] == len(samples)
        if sigma_offsets and (transfer_collapsed or (shift["delta_pp"] < 0 and shift["paired_p_value"] <= 0.05)):
            sigma_sweep = compare_sigma(name, options, samples, warm_file, warm_signature, calibration,
                                        transferred, sigma_offsets, engine)
            if transfer_collapsed:
                improved = next((row for row in sigma_sweep[1:] if row["all_equal_logits"] < len(samples)), None)
                if improved is not None:
                    interpretation["findings"].append({"code": "scale_changes_collapse", "message":
                        f"Chỉ đổi sigma từ {options.sigma} sang {improved['sigma']} đã giảm số ảnh có logits bằng nhau "
                        f"từ {len(samples)}/{len(samples)} xuống {improved['all_equal_logits']}/{len(samples)} "
                        "ngay ở bước chuyển định dạng. Scale ảnh hưởng trực tiếp đến hiện tượng này trên mẫu đã đo."})
        report = {"format": name, "scope": "So sánh cùng mẫu validation. Các bước SGD thăm dò chạy trên bản sao checkpoint.",
                  "validation_probe": snapshots, "diagnostic_image_keys": [item.key for item in samples],
                  "train_counts_by_class": dict(zip(CLASSES, train_counts)),
                  "test_counts_by_class": dict(zip(CLASSES, class_counts(data.test))),
                  "target_epochs_completed": len(state["history"]), "train_progress":
                  {key: state[key] for key in ("epoch", "next_batch")},
                  "calibration_images": calibration["images"], "sgd_probes": probes,
                  "sigma_sweep": sigma_sweep, "group_ablation": ablations, **interpretation}
        folder = output / name
        if ablations:
            write_csv(folder / "group_ablation.csv", ablations, ABLATION_COLUMNS)
        write_csv(folder / "quantization.csv", quant_rows, TRACE_COLUMNS)
        write_csv(folder / "optimizer_updates.csv", updates, UPDATE_COLUMNS)
        write_json(folder / "diagnostics.json", report)
        atomic_file(folder / "diagnostics.md", lambda file: file.write_text(diagnostics_markdown(report), encoding="utf-8"))
        print(f"Diagnostics | {name} | {folder / 'diagnostics.md'}", flush=True)


def run_paper_posit(options, data, output, fp32_warmup, resume_from=None, save_every=100, log_every=25,
                    session_minutes=None, max_steps=None, diagnostic_images=100, diagnostic_batches=1,
                    diagnostics_only=False, diagnostic_sigma_offsets=(-1, -2, -3), ablation_images=16, engine=None):
    options.check()
    if engine not in (None, LAYER_ENGINE):
        raise ValueError(f"Unknown Posit training engine: {engine}")
    pair = (PAPER_POSIT,)
    if (session_minutes is not None and session_minutes <= 0) or (max_steps is not None and max_steps <= 0):
        raise ValueError("Session limits must be positive when set.")
    if diagnostic_images < 0 or diagnostic_batches < 1 or (diagnostics_only and not diagnostic_images):
        raise ValueError("Set positive DIAGNOSTIC_BATCHES and a nonnegative DIAGNOSTIC_VAL_IMAGES. Diagnostics-only requires images.")
    if any(type(offset) is not int or offset == 0 for offset in diagnostic_sigma_offsets):
        raise ValueError("DIAGNOSTIC_SIGMA_OFFSETS must contain nonzero integers.")
    output, previous = Path(output), Path(resume_from) if resume_from else None
    session = Session(session_minutes, max_steps)
    signature = run_signature(options, data)
    warm_signature = {**signature, "stage": "FP32"}
    warm_file = Path(fp32_warmup)
    with warm_file.open("rb") as source:
        warmup_sha256 = file_digest(source, "sha256").hexdigest()
    with np.load(warm_file, allow_pickle=False) as archive:
        calibration = json.loads(archive["metadata"].item())
    verify_signature(calibration, warm_signature, warm_file)
    warm_history = calibration["history"]
    if [row["epoch"] for row in warm_history] != list(range(1, options.warm_epochs + 1)):
        raise ValueError(f"Incomplete FP32 warm-up history in {warm_file}.")
    if diagnostics_only:
        run_diagnostics(pair, options, data, output, previous, signature, warm_file, calibration, warmup_sha256,
                        diagnostic_images, diagnostic_batches, diagnostic_sigma_offsets, ablation_images, engine)
        emit_slide_bundle(output)
        return []
    scales = calibration["scales"]
    write_csv(output / "scales.csv", [
        {"tensor": key, "log2_scale": scales[key], "observed_nonzero": calibration["counts"][key]}
        for key in sorted(scales)
    ], ["tensor", "log2_scale", "observed_nonzero"])
    print(f"FP32 warm-up | epoch {options.warm_epochs} | {calibration['images']} calibration train images | "
          f"{len(scales)} tensor scales | SHA-256 {warmup_sha256} | {warm_file}", flush=True)
    summaries = []
    for name in pair:
        case_signature = {**signature, "stage": name, "scales": scales, "warmup_sha256": warmup_sha256}
        if engine:
            case_signature["posit_engine"] = engine
        case_metrics = output / name / "metrics.json"
        found_metrics = find_output(output, previous, Path(name) / "metrics.json")
        if found_metrics:
            metrics = json.loads(found_metrics.read_text(encoding="utf-8"))
            verify_signature(metrics, case_signature, found_metrics)
            if found_metrics != case_metrics:
                for filename in ("history.csv", "last.npz", "best.npz", "confusion.csv", "metrics.json",
                                 "val_predictions.csv", "test_predictions.csv", "curve70.csv", "diagnostics.json",
                                 "diagnostics.md", "quantization.csv", "optimizer_updates.csv", "group_ablation.csv",
                                 "model_packed.npz"):
                    relative = Path(name) / filename
                    carry_file(find_output(output, previous, relative), output / relative)
        else:
            if session.stop():
                break
            model, opt = make_posit_objects(name, scales, options, engine)
            precision = model.precision
            if find_output(output, previous, Path(name) / "last.npz") is None:
                load_warmup_into_posit(warm_file, model, opt, warm_signature)
            before_integer = integer_dot_info()
            peak_cuda = model.cuda_peak if engine == LAYER_ENGINE else integer_cuda_peak
            peak_cuda(reset=True)
            with PeakRSS() as rss:
                result = fit_stage(model, opt, data, options, output, previous, name, case_signature, session,
                                   options.warm_epochs + 1, options.epochs, save_every, log_every, validate=True)
            if result is None:
                break
            inventory = inventory70(model, opt)
            training_cuda_peak = peak_cuda()
            best_file = find_output(output, previous, Path(name) / "best.npz")
            if best_file is None:
                raise FileNotFoundError("Missing best checkpoint for the resumed experiment.")
            best = load_state(best_file, model, None, case_signature)
            val_predictions, test_predictions = [], []
            validation, _ = score(model, data.val, options.batch_size, predictions=val_predictions)
            with PeakRSS() as eval_rss:
                test, confusion = score(model, data.test, options.batch_size, predictions=test_predictions)
            stage_dir = output / name
            packed = stage_dir / "model_packed.npz"
            atomic_file(packed, lambda file: write_packed_model(file, model))
            integer_backend = integer_dot_info()
            for counter in ("accelerated_calls", "fallback_calls"):
                integer_backend[counter + "_session"] = integer_backend[counter] - before_integer[counter]
            inventory.update(model_artifact_bytes=packed.stat().st_size, restart_checkpoint_bytes=(stage_dir / "last.npz").stat().st_size,
                             train_rss_session_bytes=rss.peak, inference_rss_session_bytes=eval_rss.peak,
                             cuda_train_peak_bytes=training_cuda_peak)
            if engine == LAYER_ENGINE:
                inventory.update(weight_container_bytes=sum(field.tensor.nbytes for field in model.parameters.values()),
                                 buffer_container_bytes=sum(b.tensor.nbytes for b in model.buffers.values()),
                                 momentum_container_bytes=sum(value.nbytes for value in opt.velocity.buffers.values()),
                                 weight_gradient_bytes_estimate=sum(field.tensor.nbytes for field in model.parameters.values()))
            metrics = {"signature": case_signature, "format_wa": name, "format_ge": precision.grad_fmt,
                       "batchnorm_wa": "P16a", "batchnorm_ge": "P16b", "best_epoch": best["epoch"],
                       "validation": validation, "test": test, "data": data.source,
                       "used_counts": [len(data.train), len(data.val), len(data.test)],
                       "full_counts": data.full_counts, "backend": engine or integer_backend["mode"], "rounding": "RTZ",
                       "integer_gemm": integer_backend,
                       "device": model.device_label if engine == LAYER_ENGINE else
                           (f"{cpu_device_label()} + {integer_backend['device']}" if integer_backend.get("device_type") == "cuda" else cpu_device_label()),
                       "epochs_completed": options.warm_epochs + len(result["history"]),
                       "train_seconds": sum(row["train_seconds"] for row in warm_history + result["history"]),
                       "inventory": inventory}
            write_csv(stage_dir / "confusion.csv", confusion_rows(confusion), ["actual", *CLASSES])
            write_csv(stage_dir / "val_predictions.csv", val_predictions, PREDICTION_COLUMNS)
            write_csv(stage_dir / "test_predictions.csv", test_predictions, PREDICTION_COLUMNS)
            write_csv(stage_dir / "curve70.csv", curve_rows(warm_history, "fp32_warmup") +
                      curve_rows(result["history"], "target_posit"), CURVE_COLUMNS)
            # Re-emit the selected checkpoint into the new run directory if it came from a mounted resume input.
            if best_file != output / name / "best.npz":
                save_state(output / name / "best.npz", model, None, case_signature, best)
            write_json(case_metrics, metrics)
            del model, opt
        row = {"format_wa": metrics["format_wa"], "format_ge": metrics["format_ge"],
               "best_epoch": metrics["best_epoch"], "val_top1_pct": metrics["validation"]["top1_pct"],
               "test_top1_pct": metrics["test"]["top1_pct"], "test_images": metrics["test"]["samples"],
               "test_loss": metrics["test"]["mean_loss"], "forward_seconds": metrics["test"]["forward_seconds"]}
        summaries.append(row)
        write_csv(output / "comparison.csv", summaries, list(row))
        print(f"{name} | test {metrics['test']['correct']}/{metrics['test']['samples']} | {case_metrics}", flush=True)
    if diagnostic_images and summaries and not session.stop():
        run_diagnostics(pair, options, data, output, previous, signature, warm_file, calibration, warmup_sha256,
                        diagnostic_images, diagnostic_batches, diagnostic_sigma_offsets, ablation_images, engine)
    emit_slide_bundle(output)
    return summaries
