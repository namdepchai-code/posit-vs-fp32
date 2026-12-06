"""Native float32 control experiment for the same CIFAR-10 protocol."""

from fractions import Fraction
from hashlib import file_digest
from itertools import islice
from pathlib import Path
from time import perf_counter
import json
import os

import numpy as np

from cifar_data import CLASSES, MEAN, STD, raw_batches
from experiment import (
    CURVE_COLUMNS, Session, atomic_file, carry_file, curve_rows, emit_slide_bundle,
    find_output, run_signature, should_validate, verify_signature, write_csv, write_json,
)
from measurements70 import PREDICTION_COLUMNS, PeakRSS, classifier_summary, confusion_rows, cpu_device_label, prediction_rows
from paper_resnet import INIT_POWER, initialization_chunks


def fp32_model(torch, width, seed, initialize=True):
    nn, functional = torch.nn, torch.nn.functional
    rng = np.random.default_rng(seed)

    def populate(parameter, shape, fan, normal, convolution=False):
        if not initialize:
            return
        values = np.empty(shape, dtype=np.float32)
        for region, numerator in initialization_chunks(rng, shape, fan, normal):
            values.reshape(-1)[region] = np.ldexp(numerator.astype(np.float32), INIT_POWER)
        if convolution:
            values = np.ascontiguousarray(values.transpose(0, 3, 1, 2))
        with torch.no_grad():
            parameter.copy_(torch.from_numpy(values))

    def conv(inputs, outputs, kernel, stride=1):
        layer = nn.Conv2d(inputs, outputs, kernel, stride, kernel // 2, bias=False, dtype=torch.float32)
        populate(layer.weight, (outputs, kernel, kernel, inputs), outputs * kernel * kernel, True, True)
        return layer

    def batch_norm(channels):
        return nn.BatchNorm2d(channels, eps=1e-5, momentum=0.1, dtype=torch.float32)

    class FloatBlock(nn.Module):
        def __init__(self, inputs, outputs, stride):
            super().__init__()
            self.conv1, self.bn1 = conv(inputs, outputs, 3, stride), batch_norm(outputs)
            self.conv2, self.bn2 = conv(outputs, outputs, 3), batch_norm(outputs)
            self.proj = conv(inputs, outputs, 1, stride) if stride != 1 else None
            self.proj_bn = batch_norm(outputs) if self.proj is not None else None

        def forward(self, x):
            shortcut = self.proj_bn(self.proj(x)) if self.proj is not None else x
            hidden = functional.relu(self.bn1(self.conv1(x)))
            return functional.relu(self.bn2(self.conv2(hidden)) + shortcut)

    class FloatResNet18(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem, self.bn = conv(3, width, 3), batch_norm(width)
            self.blocks = nn.ModuleList()
            inputs = width
            for stage, outputs in enumerate((width, width * 2, width * 4, width * 8)):
                for block in range(2):
                    stride = 2 if stage and block == 0 else 1
                    self.blocks.append(FloatBlock(inputs, outputs, stride))
                    inputs = outputs
            self.head = nn.Linear(inputs, len(CLASSES), dtype=torch.float32)
            populate(self.head.weight, (len(CLASSES), inputs), inputs, False)
            populate(self.head.bias, (len(CLASSES),), inputs, False)

        def forward(self, x):
            value = functional.relu(self.bn(self.stem(x)))
            for block in self.blocks:
                value = block(value)
            return self.head(functional.adaptive_avg_pool2d(value, 1).flatten(1))

    return FloatResNet18()


def fp32_setup(requested, seed):
    import torch

    if requested not in {"auto", "cuda", "cpu"}:
        raise ValueError("FP32_DEVICE must be auto, cuda, or cpu.")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for the FP32 baseline.")
    device = torch.device("cuda" if requested != "cpu" and torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if device.type == "cpu":
        if os.name == "nt":
            # Some Windows oneDNN builds crash on narrow BatchNorm evaluation.
            torch.backends.mkldnn.enabled = False
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    label = torch.cuda.get_device_name(device) if device.type == "cuda" else cpu_device_label()
    return torch, device, label


def float_inputs(torch, device):
    mean = torch.tensor([float(v) for v in MEAN], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([float(v) for v in STD], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    def prepare(images, labels):
        x = torch.from_numpy(images).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
        return (x / 255.0 - mean) / std, torch.from_numpy(labels).to(device)
    return prepare


def float_score(torch, device, model, prepare, examples, batch_size, predictions=None, image_losses=None):
    model.eval()
    confusion = np.zeros((10, 10), dtype=np.int64)
    time_ms, loss_sum, correct = [], 0.0, 0
    with torch.inference_mode():
        for _, images, labels, keys in raw_batches(examples, batch_size):
            x, y = prepare(images, labels)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = perf_counter()
            logits = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            time_ms.append(1000 * (perf_counter() - started))
            losses = torch.nn.functional.cross_entropy(logits, y, reduction="none")
            loss_sum += losses.sum().item()
            if image_losses is not None:
                image_losses.extend(losses.cpu().tolist())
            output = logits.cpu().numpy()
            predicted = output.argmax(axis=1)
            correct += int(np.count_nonzero(labels == predicted))
            np.add.at(confusion, (labels, predicted), 1)
            if predictions is not None:
                predictions.extend(prediction_rows(keys, labels, output))
    count = len(examples)
    return (dict(samples=count, correct=correct, top1_pct=100 * correct / count, mean_loss=loss_sum / count,
                 forward_seconds=sum(time_ms) / 1000, **classifier_summary(confusion, time_ms)), confusion)


def save_fp32(torch, path, signature, model, optimizer, progress):
    state = {"signature": signature, "model": model.state_dict(), "progress": progress,
             "optimizer": optimizer.state_dict() if optimizer is not None else None}
    atomic_file(path, lambda file: torch.save(state, file))


def load_fp32(torch, path, signature, model, device, optimizer=None):
    state = torch.load(path, map_location=device, weights_only=True)
    verify_signature(state, signature, path)
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    return state["progress"]


def float_inventory(model, optimizer):
    def nbytes(tensor):
        return tensor.numel() * tensor.element_size()

    weight = sum(map(nbytes, model.parameters()))
    buffers = sum(map(nbytes, model.buffers()))
    momentum = sum(nbytes(state["momentum_buffer"]) for state in optimizer.state.values() if "momentum_buffer" in state)
    return dict(trainable_parameters=sum(p.numel() for p in model.parameters()), weight_container_bytes=weight,
                buffer_container_bytes=buffers, packed_payload_bytes=weight + buffers, momentum_container_bytes=momentum,
                weight_gradient_bytes_estimate=weight)


def capture_fp32_tensors(torch, model, prepare, samples, batch_size, file):
    arrays, hooks = {}, []
    saved_buffers = [(buffer, buffer.clone()) for buffer in model.buffers()]

    def capture(key, value):
        if value is not None:
            flat = value.detach().reshape(-1)
            stride = max(1, (flat.numel() + 4095) // 4096)
            arrays[key] = flat[::stride].cpu().numpy().copy()

    def forward_hook(prefix):
        def observe(_, inputs, output):
            inside, outside = ("head.pool", "head.logits") if prefix == "head" else (prefix + ".input", prefix + ".output")
            capture("A/" + inside, inputs[0])
            capture("A/" + outside, output)
        return observe

    def backward_hook(prefix):
        def observe(_, grad_inputs, grad_outputs):
            inside, outside = ("head.pool", "loss.logits") if prefix == "head" else (prefix + ".input", prefix + ".output")
            capture("E/" + inside, grad_inputs[0])
            capture("E/" + outside, grad_outputs[0])
        return observe

    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            hooks.append(module.register_forward_hook(forward_hook(name)))
            hooks.append(module.register_full_backward_hook(backward_hook(name)))
    try:
        model.zero_grad(set_to_none=True)
        model.train()
        _, images, labels, keys = next(raw_batches(samples, batch_size))
        x, y = prepare(images, labels)
        x.requires_grad_(True)
        torch.nn.functional.cross_entropy(model(x), y).backward()
        for name, parameter in model.named_parameters():
            if parameter.ndim >= 2 or name == "head.bias":
                capture("G/" + name, parameter.grad)
        arrays["metadata"] = np.array(json.dumps({"images": keys, "probe": "selected_fp32_checkpoint_train_batch"}))
    finally:
        for hook in hooks:
            hook.remove()
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            for buffer, value in saved_buffers:
                buffer.copy_(value)
        model.eval()

    def writer(path):
        with path.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
    atomic_file(file, writer)


def save_warmup_fp32(torch, model, opt, prepare, data, options, signature, history, predictions, losses, file):
    """Capture the FP32 epoch-1 state and calibrate using train data without updating it."""
    arrays, logs, counts, handles = {}, {}, {}, []
    buffers = [(buffer, buffer.clone()) for buffer in model.buffers()]

    def observe(role, name, value):
        if value is None:
            return
        flat = value.detach().reshape(-1)
        step = max(1, (flat.numel() + 4095) // 4096)
        sample = np.abs(flat[::step].cpu().numpy().astype(np.float64))
        finite = sample[sample != 0]
        if not np.isfinite(finite).all():
            raise FloatingPointError(f"Nonfinite calibration tensor {role}/{name}")
        key = f"{role}/{name}"
        counts[key] = counts.get(key, 0) + len(finite)
        logs[key] = logs.get(key, 0.0) + float(np.log2(finite).sum())

    def observe_io(name, input_name, output_name):
        def forward(module, inputs, output):
            observe("A", input_name, inputs[0])
            observe("A", output_name, output)
            if name == "head":
                observe("A", "head.dot", output.detach() - module.bias.detach())

        def backward(_, inputs, outputs):
            observe("E", input_name, inputs[0])
            observe("E", name + ".output" if name != "head" else "loss.logits", outputs[0])

        return forward, backward

    def archive_value(kind, name, tensor):
        value = tensor.detach().cpu().numpy()
        if value.ndim == 4:
            value = value.transpose(0, 2, 3, 1)
        arrays[f"{kind}/{name}"] = np.ascontiguousarray(value).copy()

    for name, value in model.named_parameters():
        archive_value("field", name, value)
        observe("W", name, value)
        if (momentum := opt.state[value].get("momentum_buffer")) is not None:
            archive_value("momentum", name, momentum)
            observe("M", name, momentum)
    for name, value in model.named_buffers():
        if name.endswith((".running_mean", ".running_var")):
            archive_value("field", name, value)
            observe("B", name, value)
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.BatchNorm2d, torch.nn.Linear)):
            inside = "head.pool" if name == "head" else name + ".input"
            outside = "head.logits" if name == "head" else name + ".output"
            forward, backward = observe_io(name, inside, outside)
            handles.extend((module.register_forward_hook(forward), module.register_full_backward_hook(backward)))

    seen = 0
    try:
        model.train()
        for _, images, labels, _ in islice(raw_batches(data.train, options.batch_size), options.calibration_batches):
            model.zero_grad(set_to_none=True)
            x, y = prepare(images, labels)
            x.requires_grad_(True)
            torch.nn.functional.cross_entropy(model(x), y).backward()
            for name, parameter in model.named_parameters():
                observe("G", name, parameter.grad)
            seen += len(labels)
    finally:
        for handle in handles:
            handle.remove()
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            for buffer, snapshot in buffers:
                buffer.copy_(snapshot)
        model.eval()
    scales = {key: round(logs[key] / count) + options.sigma if count else 0 for key, count in counts.items()}
    metadata = {"signature": signature, "history": history, "images": seen, "counts": counts, "scales": scales,
                "sigma": options.sigma, "validation_by_image":
                {row["image"]: [row["label"], row["predicted"], row["all_equal"], loss]
                 for row, loss in zip(predictions, losses, strict=True)}}
    arrays["metadata"] = np.array(json.dumps(metadata))

    def writer(path):
        with path.open("wb") as stream:
            np.savez(stream, **arrays)

    atomic_file(file, writer)
    print(f"FP32 branch checkpoint | epoch {history[-1]['epoch']} | {seen} train images calibrated | {file}", flush=True)


def run_fp32(options, data, output, resume_from=None, save_every=100, log_every=25,
             session_minutes=None, max_steps=None, fp32_device="auto"):
    options.check()
    if (session_minutes is not None and session_minutes <= 0) or (max_steps is not None and max_steps <= 0):
        raise ValueError("Session limits must be positive when set.")
    output, previous = Path(output), Path(resume_from) if resume_from else None
    folder = output / "FP32"
    signature = {**run_signature(options, data), "stage": "FP32"}
    report_file = folder / "metrics.json"
    export_names = ("metrics.json", "curve70.csv", "val_predictions.csv", "test_predictions.csv", "confusion.csv",
                    "epoch1_val_predictions.csv", "fp32_tensor_probe.npz", "fp32_warmup.npz")
    if prior_result := find_output(output, previous, Path("FP32/metrics.json")):
        report = json.loads(prior_result.read_text(encoding="utf-8"))
        verify_signature(report, signature, prior_result)
        for name in (*export_names, "last.pt", "best.pt", "model_fp32.npz"):
            relative = Path("FP32") / name
            carry_file(find_output(output, previous, relative), output / relative)
        emit_slide_bundle(output)
        return report

    torch, device, label = fp32_setup(fp32_device, options.seed)
    model = fp32_model(torch, options.width, options.seed).to(device=device, dtype=torch.float32)
    opt = torch.optim.SGD(model.parameters(), float(Fraction(options.lr)), momentum=float(Fraction(options.momentum)),
                          weight_decay=float(Fraction(options.decay)))
    prepare = float_inputs(torch, device)
    session = Session(session_minutes, max_steps)
    state = {"epoch": 1, "next_batch": 0, "count": 0, "correct": 0, "loss": 0.0, "seconds": 0.0,
             "best_correct": -1, "history": []}
    if prior := find_output(output, previous, Path("FP32/last.pt")):
        state = load_fp32(torch, prior, signature, model, device, opt)
        for name in ("last.pt", "best.pt", "epoch1_val_predictions.csv", "curve70.csv", "fp32_warmup.npz"):
            relative = Path("FP32") / name
            carry_file(find_output(output, previous, relative), output / relative)
        if state["best_correct"] >= 0 and not (folder / "best.pt").is_file():
            raise FileNotFoundError("FP32 resume needs the selected best.pt as well as last.pt.")
        if state["epoch"] > options.warm_epochs and not (folder / "fp32_warmup.npz").is_file():
            raise FileNotFoundError("FP32 resume after epoch 1 needs the fp32_warmup.npz file from that run.")
        print(f"FP32 | resume epoch {state['epoch']}, batch {state['next_batch']}", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with PeakRSS() as rss:
        for epoch in range(state["epoch"], options.epochs + 1):
            if session.stop():
                return None
            model.train()
            lr = Fraction(options.lr) / 10 ** sum(epoch > step for step in options.milestones)
            for group in opt.param_groups:
                group["lr"] = float(lr)
            started = perf_counter()
            iterator = raw_batches(data.train, options.batch_size, options.seed, epoch, state["next_batch"])
            first_batch = state["next_batch"]
            for batch, images, labels, _ in iterator:
                x, y = prepare(images, labels)
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(logits, y)
                value = loss.item()
                if not np.isfinite(value):
                    raise FloatingPointError(f"FP32 nonfinite loss at epoch {epoch}, batch {batch + 1}.")
                loss.backward()
                opt.step()
                state["loss"] += value * len(labels)
                state["count"] += len(labels)
                state["correct"] += int((logits.argmax(1) == y).sum().item())
                state["next_batch"] = batch + 1
                session.tick()
                if log_every and (batch == first_batch or (batch + 1) % log_every == 0):
                    print(f"FP32 | epoch {epoch} | batch {batch + 1} | loss {value:.5f}", flush=True)
                if session.stop() or (save_every and (batch + 1) % save_every == 0):
                    state["seconds"] += perf_counter() - started
                    save_fp32(torch, folder / "last.pt", signature, model, opt, state)
                    started = perf_counter()
                if session.stop():
                    print(f"FP32 | paused after batch {batch + 1} | {folder / 'last.pt'}", flush=True)
                    return None
            state["seconds"] += perf_counter() - started
            summary = {"epoch": epoch, "lr_fp32": str(lr), "train_samples": state["count"],
                       "train_loss": state["loss"] / state["count"], "train_top1_pct": 100 * state["correct"] / state["count"],
                       "train_seconds": state["seconds"], "val_loss": None, "val_top1_pct": None}
            if should_validate(epoch, options):
                if session.until is not None:
                    save_fp32(torch, folder / "last.pt", signature, model, opt, state)
                    if session.stop():
                        print(f"FP32 | saved before validation at epoch {epoch} | {folder / 'last.pt'}", flush=True)
                        return None
                first_predictions = [] if epoch == options.warm_epochs else None
                first_losses = [] if first_predictions is not None else None
                validation, _ = float_score(torch, device, model, prepare, data.val, options.batch_size,
                                            first_predictions, first_losses)
                if first_predictions is not None:
                    write_csv(folder / "epoch1_val_predictions.csv", first_predictions, PREDICTION_COLUMNS)
                summary.update(val_loss=validation["mean_loss"], val_top1_pct=validation["top1_pct"])
                if validation["correct"] > state["best_correct"]:
                    state["best_correct"] = validation["correct"]
                    save_fp32(torch, folder / "best.pt", signature, model, None, {"epoch": epoch, "validation": validation})
                if first_predictions is not None:
                    save_warmup_fp32(torch, model, opt, prepare, data, options, signature,
                                     state["history"] + [summary], first_predictions, first_losses, folder / "fp32_warmup.npz")
            state["history"].append(summary)
            state.update(epoch=epoch + 1, next_batch=0, count=0, correct=0, loss=0.0, seconds=0.0)
            save_fp32(torch, folder / "last.pt", signature, model, opt, state)
            write_csv(folder / "curve70.csv", curve_rows(state["history"], "fp32"), CURVE_COLUMNS)
            print(f"FP32 | epoch {epoch}/{options.epochs} | {summary}", flush=True)
    inventory = float_inventory(model, opt)
    cuda_peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    best = load_fp32(torch, folder / "best.pt", signature, model, device)
    vals, tests = [], []
    validation, _ = float_score(torch, device, model, prepare, data.val, options.batch_size, vals)
    with PeakRSS() as eval_rss:
        test, confusion = float_score(torch, device, model, prepare, data.test, options.batch_size, tests)
    artifact = folder / "model_fp32.npz"

    def write_float_export(file):
        with file.open("wb") as stream:
            np.savez(stream, **{name: tensor.detach().cpu().numpy() for name, tensor in model.state_dict().items()})
    atomic_file(artifact, write_float_export)
    capture_fp32_tensors(torch, model, prepare, data.train, options.batch_size, folder / "fp32_tensor_probe.npz")
    inventory.update(model_artifact_bytes=artifact.stat().st_size, restart_checkpoint_bytes=(folder / "last.pt").stat().st_size,
                     train_rss_session_bytes=rss.peak, inference_rss_session_bytes=eval_rss.peak, cuda_train_peak_bytes=cuda_peak)
    with (folder / "fp32_warmup.npz").open("rb") as stream:
        warmup_sha256 = file_digest(stream, "sha256").hexdigest()
    report = {"signature": signature, "warmup_sha256": warmup_sha256, "format_wa": "FP32", "format_ge": "FP32", "batchnorm_wa": "FP32",
              "batchnorm_ge": "FP32", "best_epoch": best["epoch"], "validation": validation, "test": test,
              "data": data.source, "used_counts": [len(data.train), len(data.val), len(data.test)],
              "full_counts": data.full_counts, "backend": "native_torch_fp32", "rounding": "ieee-fp32",
              "device": label, "epochs_completed": len(state["history"]),
              "train_seconds": sum(row["train_seconds"] for row in state["history"]), "inventory": inventory}
    write_csv(folder / "confusion.csv", confusion_rows(confusion), ["actual", *CLASSES])
    write_csv(folder / "val_predictions.csv", vals, PREDICTION_COLUMNS)
    write_csv(folder / "test_predictions.csv", tests, PREDICTION_COLUMNS)
    write_json(report_file, report)
    emit_slide_bundle(output)
    print(f"FP32 | test {test['correct']}/{test['samples']} | {report_file}", flush=True)
    return report
