"""Two-case runner with shared Posit16 warm-up, calibration and resumable training."""

from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
import csv
import json
import shutil

import numpy as np

from cifar_data import CLASSES, balanced_prefix, batches
from diagnostics import (
    TRACE_COLUMNS, UPDATE_COLUMNS, DiagnosticTrace, class_counts, diagnostics_markdown, interpret_diagnostics,
)
from paper_resnet import CifarResNet18, PositSGD
from scaled_posit import (
    Domain, Precision, Tensor, as_fraction, cast, codec, cross_entropy, literal, summed_fraction,
)


RECIPE = "lu2019-all-posit-rtz-v1"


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
    decay: str = "0"
    sigma: int = 2
    milestones: tuple = (60, 150, 250)

    def check(self):
        if not 0 < self.warm_epochs < self.epochs:
            raise ValueError("Set 0 < WARMUP_EPOCHS < EPOCHS.")
        if min(self.width, self.batch_size, self.calibration_batches) < 1 or self.seed < 0:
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
        temporary.replace(file)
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


def verify_signature(data, signature, path):
    if data.get("signature") != signature:
        raise ValueError(f"Run settings or CIFAR-10 split differ for {path}. Choose a different output directory.")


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


def score(model, samples, batch_size, include_confusion=False, inspect_predictions=False):
    loss = Fraction(0)
    correct = 0
    forward_time = 0.0
    confusion = np.zeros((10, 10), dtype=np.int64)
    all_equal = top_tied = 0
    correct_by_image = []
    domain = model.precision.domain("A", "stem.input")
    for _, x, y in batches(samples, domain, batch_size):
        start = perf_counter()
        logits = model.forward(x)
        forward_time += perf_counter() - start
        loss += summed_fraction(cross_entropy(model.precision, logits, y))
        predicted = logits.codes.argmax(axis=1)
        matched = predicted == y
        correct += int(np.count_nonzero(matched))
        if include_confusion or inspect_predictions:
            np.add.at(confusion, (y, predicted), 1)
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
    return result, confusion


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
        for batch, x, labels in batches(data.train, domain, options.batch_size, options.seed, epoch, begin):
            logits = model.forward(x, training=True)
            losses, grad = cross_entropy(model.precision, logits, labels, gradient=True)
            model.backward(grad)
            opt.step(lr)
            accumulated += summed_fraction(losses)
            progress["count"] += len(labels)
            progress["correct"] += int(np.count_nonzero(logits.codes.argmax(axis=1) == labels))
            progress["next_batch"] = batch + 1
            session.tick()
            if log_every and (batch + 1) % log_every == 0:
                print(f"{stage} | epoch {epoch} | batch {batch + 1} | loss {float(summed_fraction(losses) / len(labels)):.5f}", flush=True)
            if session.stop() or (save_every and (batch + 1) % save_every == 0):
                progress["loss"] = str(accumulated)
                progress["seconds"] += perf_counter() - started
                save_state(base / last_rel, model, opt, signature, progress)
                started = perf_counter()
            if session.stop():
                print(f"{stage} | paused after batch {batch + 1}. Resume from {base / last_rel}", flush=True)
                return None
        progress["seconds"] += perf_counter() - started
        summary = {"epoch": epoch, "lr_posit": str(as_fraction(lr)), "train_samples": progress["count"],
                   "train_loss": float(accumulated / progress["count"]),
                   "train_top1_pct": 100 * progress["correct"] / progress["count"],
                   "train_seconds": progress["seconds"]}
        if validate:
            validation, _ = score(model, data.val, options.batch_size)
            summary.update(val_loss=validation["mean_loss"], val_top1_pct=validation["top1_pct"])
            if validation["correct"] > progress["best_correct"]:
                progress["best_correct"] = validation["correct"]
                save_state(base / best_rel, model, None, signature, {"epoch": epoch, "validation": validation})
        progress["history"].append(summary)
        progress.update(epoch=epoch + 1, next_batch=0, count=0, correct=0, loss="0", seconds=0.0)
        save_state(base / last_rel, model, opt, signature, progress)
        columns = list(summary)
        write_csv(stage_dir / "history.csv", progress["history"], columns)
        print(f"{stage} | epoch {epoch}/{last_epoch} | {summary}", flush=True)
    return progress


def calibrate(model, opt, data, options):
    policy = model.precision
    saved_buffers = {name: field.value for name, field in model.buffers.items()}
    for name, field in model.fields().items():
        policy.observe(field.role, name, field.value)
    for name, tensor in opt.velocity.items():
        policy.observe("M", name, tensor)
    policy.collect = True
    seen = 0
    try:
        domain = policy.domain("A", "stem.input")
        for _, x, y in islice(batches(data.train, domain, options.batch_size), options.calibration_batches):
            logits = model.forward(x, training=True)
            _, grad = cross_entropy(policy, logits, y, gradient=True)
            model.backward(grad)
            seen += len(y)
    finally:
        policy.collect = False
        for name, value in saved_buffers.items():
            model.buffers[name].value = value
        for field in model.parameters.values():
            field.grad = None
    return {"scales": policy.calibration(), "counts": dict(policy.counts), "images": seen,
            "sigma": options.sigma}


def probe_sgd(model, optimizer, data, options, epoch, cap, trace):
    model.precision.trace = trace
    lr = lr_for(options, epoch)
    domain = model.precision.domain("A", "stem.input")
    iterator = batches(data.train, domain, options.batch_size, options.seed, epoch)
    count = 0
    try:
        for _, x, y in islice(iterator, cap):
            logits = model.forward(x, training=True)
            _, grad = cross_entropy(model.precision, logits, y, gradient=True)
            model.backward(grad)
            optimizer.step(lr)
            count += len(y)
    finally:
        model.precision.trace = None
    return {"images": count, "epoch_lr": epoch, "lr_posit": str(as_fraction(lr))}


def compare_sigma(name, options, samples, warm_file, warm_signature, calibration, transferred, offsets):
    rows = [{"sigma": options.sigma, **transferred}]
    for offset in offsets:
        scales = {key: power + offset if calibration["counts"][key] else power
                  for key, power in calibration["scales"].items()}
        policy = Precision(name, scales, sigma=options.sigma + offset)
        model = CifarResNet18(policy, options.seed, options.width, initialize=False)
        load_state(warm_file, model, None, warm_signature, recode=True)
        result, _ = score(model, samples, options.batch_size, inspect_predictions=True)
        rows.append({"sigma": options.sigma + offset, **result})
    return rows


def run_diagnostics(pair, options, data, output, previous, signature, warm_signature, val_cap, step_cap, sigma_offsets):
    warm_file = find_output(output, previous, Path("warmup/last.npz"))
    calibration_file = find_output(output, previous, Path("calibration.json"))
    if warm_file is None or calibration_file is None:
        print("Diagnostics | Hãy hoàn tất warm-up và calibration trước khi đo các ca Posit.", flush=True)
        return
    calibration = json.loads(calibration_file.read_text(encoding="utf-8"))
    verify_signature(calibration, warm_signature, calibration_file)
    scales = calibration["scales"]
    available = [(name, path) for name in pair
                 if (path := find_output(output, previous, Path(name) / "last.npz")) is not None]
    if not available:
        print("Diagnostics | Cần ít nhất một checkpoint last.npz của ca Posit sau warm-up.", flush=True)
        return

    samples = balanced_prefix(data.val, val_cap)
    warmup = CifarResNet18(Precision("P16a", warm=True, sigma=options.sigma), options.seed, options.width, initialize=False)
    warm_progress = load_state(warm_file, warmup, None, warm_signature)
    if warm_progress["epoch"] <= options.warm_epochs:
        print("Diagnostics | Warm-up chưa hoàn tất.", flush=True)
        return
    warm_score, _ = score(warmup, samples, options.batch_size, inspect_predictions=True)
    del warmup
    for name, last in available:
        case_signature = {**signature, "stage": name, "scales": scales}
        precision = Precision(name, scales, sigma=options.sigma)
        model = CifarResNet18(precision, options.seed, options.width, initialize=False)
        opt = PositSGD(model, options.momentum, options.decay)
        transfer, first, current = map(DiagnosticTrace, ("transfer", "first_sgd", "current_sgd"))
        precision.trace = transfer
        try:
            load_state(warm_file, model, opt, warm_signature, recode=True)
            transferred, _ = score(model, samples, options.batch_size, inspect_predictions=True)
        finally:
            precision.trace = None
        probes = {"first_sgd": probe_sgd(model, opt, data, options, options.warm_epochs + 1, step_cap, first)}
        state = load_state(last, model, opt, case_signature)
        final, _ = score(model, samples, options.batch_size, inspect_predictions=True)
        snapshots = {"warmup": warm_score, "transferred": transferred, "current": final}
        current_epoch = min(max(state["epoch"], options.warm_epochs + 1), options.epochs)
        probes["current_sgd"] = probe_sgd(model, opt, data, options, current_epoch, step_cap, current)
        if best := find_output(output, previous, Path(name) / "best.npz"):
            best_state = load_state(best, model, None, case_signature)
            if state["epoch"] == best_state["epoch"] + 1 and state["next_batch"] == 0:
                snapshots["best"] = final
            else:
                snapshots["best"], _ = score(model, samples, options.batch_size, inspect_predictions=True)
        quant_rows = transfer.quantization_rows() + first.quantization_rows() + current.quantization_rows()
        updates = first.update_rows() + current.update_rows()
        train_counts = class_counts(data.train)
        interpretation = interpret_diagnostics(snapshots, train_counts, calibration["images"], state["history"], quant_rows, updates)
        sigma_sweep = []
        shift = interpretation["warmup_to_transferred"]
        transfer_collapsed = transferred["all_equal_logits"] == len(samples)
        if sigma_offsets and (transfer_collapsed or (shift["delta_pp"] < 0 and shift["paired_p_value"] <= 0.05)):
            sigma_sweep = compare_sigma(name, options, samples, warm_file, warm_signature, calibration,
                                        transferred, sigma_offsets)
            if transfer_collapsed:
                improved = next((row for row in sigma_sweep[1:] if row["all_equal_logits"] < len(samples)), None)
                if improved is not None:
                    interpretation["findings"].append({"code": "scale_changes_collapse", "message":
                        f"Chỉ đổi sigma từ {options.sigma} sang {improved['sigma']} đã giảm số ảnh có logits bằng nhau "
                        f"từ {len(samples)}/{len(samples)} xuống {improved['all_equal_logits']}/{len(samples)} "
                        "ngay ở bước chuyển định dạng. Scale ảnh hưởng trực tiếp đến hiện tượng này trên mẫu đã đo."})
        report = {"format": name, "scope": "So sánh cùng mẫu validation. Các bước SGD thăm dò chạy trên bản sao checkpoint.",
                  "validation_probe": snapshots, "train_counts_by_class": dict(zip(CLASSES, train_counts)),
                  "test_counts_by_class": dict(zip(CLASSES, class_counts(data.test))),
                  "target_epochs_completed": len(state["history"]), "train_progress":
                  {key: state[key] for key in ("epoch", "next_batch")},
                  "calibration_images": calibration["images"], "sgd_probes": probes,
                  "sigma_sweep": sigma_sweep, **interpretation}
        folder = output / name
        write_csv(folder / "quantization.csv", quant_rows, TRACE_COLUMNS)
        write_csv(folder / "optimizer_updates.csv", updates, UPDATE_COLUMNS)
        write_json(folder / "diagnostics.json", report)
        atomic_file(folder / "diagnostics.md", lambda file: file.write_text(diagnostics_markdown(report), encoding="utf-8"))
        print(f"Diagnostics | {name} | {folder / 'diagnostics.md'}", flush=True)


def run_pair(pair, options, data, output, resume_from=None, save_every=100, log_every=25,
             session_minutes=None, max_steps=None, diagnostic_images=32, diagnostic_batches=1,
             diagnostics_only=False, diagnostic_sigma_offsets=(-1, -2, -3)):
    options.check()
    if len(pair) != 2 or len(set(pair)) != 2:
        raise ValueError("Assign two distinct Posit formats to a notebook.")
    if (session_minutes is not None and session_minutes <= 0) or (max_steps is not None and max_steps <= 0):
        raise ValueError("Session limits must be positive when set.")
    if diagnostic_images < 0 or diagnostic_batches < 1 or (diagnostics_only and not diagnostic_images):
        raise ValueError("Set positive DIAGNOSTIC_BATCHES and a nonnegative DIAGNOSTIC_VAL_IMAGES. Diagnostics-only requires images.")
    if any(type(offset) is not int or offset == 0 for offset in diagnostic_sigma_offsets):
        raise ValueError("DIAGNOSTIC_SIGMA_OFFSETS must contain nonzero integers.")
    output, previous = Path(output), Path(resume_from) if resume_from else None
    session = Session(session_minutes, max_steps)
    signature = {"recipe": RECIPE, "options": json.loads(json.dumps(asdict(options))),
                 "split": data.fingerprint}
    warm_signature = {**signature, "stage": "warmup"}
    if diagnostics_only:
        run_diagnostics(pair, options, data, output, previous, signature, warm_signature,
                        diagnostic_images, diagnostic_batches, diagnostic_sigma_offsets)
        return []
    warm_policy = Precision("P16a", warm=True, sigma=options.sigma)
    warmup = CifarResNet18(warm_policy, options.seed, options.width,
                          initialize=find_output(output, previous, Path("warmup/last.npz")) is None)
    warm_opt = PositSGD(warmup, options.momentum, options.decay)
    warm_result = fit_stage(warmup, warm_opt, data, options, output, previous, "warmup", warm_signature,
                            session, 1, options.warm_epochs, save_every, log_every, validate=False)
    if warm_result is None or session.stop():
        return []
    warm_file = find_output(output, previous, Path("warmup/last.npz"))
    calibration_file = find_output(output, previous, Path("calibration.json"))
    if calibration_file:
        calibration = json.loads(calibration_file.read_text(encoding="utf-8"))
        verify_signature(calibration, warm_signature, calibration_file)
        carry_file(calibration_file, output / "calibration.json")
    else:
        calibration = {"signature": warm_signature, **calibrate(warmup, warm_opt, data, options)}
        write_json(output / "calibration.json", calibration)
    del warmup, warm_opt
    scales = calibration["scales"]
    write_csv(output / "scales.csv", [
        {"tensor": key, "log2_scale": scales[key], "observed_nonzero": calibration["counts"][key]}
        for key in sorted(scales)
    ], ["tensor", "log2_scale", "observed_nonzero"])
    print(f"Calibration | {calibration['images']} train images | {len(scales)} tensor scales", flush=True)
    summaries = []
    for name in pair:
        case_signature = {**signature, "stage": name, "scales": scales}
        case_metrics = output / name / "metrics.json"
        found_metrics = find_output(output, previous, Path(name) / "metrics.json")
        if found_metrics:
            metrics = json.loads(found_metrics.read_text(encoding="utf-8"))
            verify_signature(metrics, case_signature, found_metrics)
            if found_metrics != case_metrics:
                for filename in ("history.csv", "last.npz", "best.npz", "confusion.csv", "metrics.json"):
                    relative = Path(name) / filename
                    carry_file(find_output(output, previous, relative), output / relative)
        else:
            if session.stop():
                break
            precision = Precision(name, scales, sigma=options.sigma)
            model = CifarResNet18(precision, options.seed, options.width, initialize=False)
            opt = PositSGD(model, options.momentum, options.decay)
            if find_output(output, previous, Path(name) / "last.npz") is None:
                load_state(warm_file, model, opt, warm_signature, recode=True)
            result = fit_stage(model, opt, data, options, output, previous, name, case_signature, session,
                               options.warm_epochs + 1, options.epochs, save_every, log_every, validate=True)
            if result is None:
                break
            best_file = find_output(output, previous, Path(name) / "best.npz")
            if best_file is None:
                raise FileNotFoundError("Missing best checkpoint for the resumed experiment.")
            best = load_state(best_file, model, None, case_signature)
            test, confusion = score(model, data.test, options.batch_size, include_confusion=True)
            metrics = {"signature": case_signature, "format_wa": name, "format_ge": precision.grad_fmt,
                       "batchnorm_wa": "P16a", "batchnorm_ge": "P16b", "best_epoch": best["epoch"],
                       "validation": best["validation"], "test": test, "data": data.source,
                       "used_counts": [len(data.train), len(data.val), len(data.test)],
                       "full_counts": data.full_counts, "backend": "integer_posit_cpu", "rounding": "RTZ"}
            write_csv(output / name / "confusion.csv", [
                {"actual": label, **dict(zip(CLASSES, confusion[i].tolist()))}
                for i, label in enumerate(CLASSES)
            ], ["actual", *CLASSES])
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
        run_diagnostics(pair, options, data, output, previous, signature, warm_signature,
                        diagnostic_images, diagnostic_batches, diagnostic_sigma_offsets)
    return summaries
