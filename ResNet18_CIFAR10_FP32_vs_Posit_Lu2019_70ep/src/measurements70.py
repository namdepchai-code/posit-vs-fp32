"""Measurements shared by native FP32, Posit and the slide export."""

from importlib.util import find_spec
from platform import machine, system
from threading import Event, Thread
import json
import os

import numpy as np

from cifar_data import CLASSES
from scaled_posit import Domain, Tensor, codec


PREDICTION_COLUMNS = ["image", "label", "predicted", "correct", "margin", "all_equal"]


def prediction_rows(keys, labels, logits):
    predictions = logits.argmax(axis=1)
    highest = np.partition(logits, -2, axis=1)[:, -2:]
    return [{"image": key, "label": int(label), "predicted": int(predicted), "correct": int(predicted == label),
             "margin": float(top[1] - top[0]), "all_equal": int(np.min(row) == np.max(row))}
            for key, label, predicted, row, top in zip(keys, labels, predictions, logits, highest)]


def confusion_rows(confusion):
    return [{"actual": label, **dict(zip(CLASSES, confusion[i].tolist()))} for i, label in enumerate(CLASSES)]


def classifier_summary(confusion, latency_ms):
    tp = np.diag(confusion)
    actual, predicted = confusion.sum(axis=1), confusion.sum(axis=0)
    denom = actual + predicted
    f1 = np.divide(2 * tp, denom, where=denom != 0, out=np.zeros(len(CLASSES)))
    return {"macro_f1_pct": float(f1.mean() * 100), "classes_with_support": int(np.count_nonzero(actual)),
            "p50_batch_ms": float(np.median(latency_ms)), "p95_batch_ms": float(np.percentile(latency_ms, 95)),
            "timed_batches": len(latency_ms)}


def cpu_device_label():
    return f"CPU {system()} {machine()}"


class PeakRSS:
    def __enter__(self):
        self.peak, self.thread = None, None
        if find_spec("psutil"):
            import psutil
            self.process = psutil.Process(os.getpid())
            self.peak = self.process.memory_info().rss
            self.stop = Event()
            self.thread = Thread(target=self._watch, daemon=True)
            self.thread.start()
        return self

    def _watch(self):
        while not self.stop.wait(0.05):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __exit__(self, *args):
        if self.thread:
            self.stop.set()
            self.thread.join()
            self.peak = max(self.peak, self.process.memory_info().rss)


def pack_posit(codes, bits):
    flat = codes.reshape(-1)
    if bits in {8, 16}:
        return np.ascontiguousarray(flat, dtype="i1" if bits == 8 else "<i2").view(np.uint8)
    count = 2 if bits == 4 else 4
    values = np.pad(flat.astype(np.uint8) & ((1 << bits) - 1), (0, (-len(flat)) % count))
    if bits == 4:
        return values[::2] | (values[1::2] << 4)
    a, b, c, d = values.reshape(-1, 4).T
    return np.stack((a | (b << 6), (b >> 2) | (c << 4), (c >> 4) | (d << 2)), axis=1).ravel()


def unpack_posit(packed, count, bits):
    if bits in {8, 16}:
        return packed.view("i1" if bits == 8 else "<i2")[:count]
    if bits == 4:
        unsigned = np.stack((packed & 15, packed >> 4), axis=1).ravel()[:count]
    else:
        a, b, c = packed.reshape(-1, 3).T
        unsigned = np.stack((a & 63, (a >> 6) | ((b & 15) << 2),
                             (b >> 4) | ((c & 3) << 4), c >> 2), axis=1).ravel()[:count]
    sign = 1 << (bits - 1)
    return ((unsigned ^ sign).astype(np.int16) - sign).astype(np.int8)


def write_packed_model(path, model):
    packed, metadata = {}, {}
    for name, field in model.fields().items():
        tensor = field.value
        bits = codec(tensor.domain.name).bits
        payload = pack_posit(tensor.codes, bits)
        if not np.array_equal(unpack_posit(payload, tensor.codes.size, bits), tensor.codes.ravel()):
            raise AssertionError(f"Posit pack/unpack changed codes in {name}.")
        short = f"t{len(packed)}"
        packed[short] = payload
        metadata[short] = {"name": name, "shape": tensor.codes.shape, "format": tensor.domain.name,
                           "scale_exp": tensor.domain.scale, "bits": bits, "role": field.role}
    with path.open("wb") as stream:
        np.savez(stream, metadata=np.array(json.dumps(metadata)), **packed)


class PackedValue:
    """Keep model state packed and unpack a tensor only when the math requests it."""

    def __init__(self, raw, shape, domain):
        self.raw, self.shape, self.domain = raw, tuple(shape), domain

    @property
    def codes(self):
        count = 1
        for size in self.shape:
            count *= size
        return unpack_posit(self.raw, count, codec(self.domain.name).bits).reshape(self.shape)

    @property
    def units(self):
        return codec(self.domain.name).values(self.codes)

    @property
    def power(self):
        return self.domain.power

    def with_codes(self, codes):
        return Tensor(codes, self.domain)


def load_packed_model(path, model, keep_packed):
    fields = model.fields()
    stored = 0
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        if set(archive.files) != set(meta) | {"metadata"} or sorted(row["name"] for row in meta.values()) != sorted(fields):
            raise ValueError("Model bundle has a different tensor inventory.")
        for key, row in meta.items():
            raw = archive[key]
            field = fields[row["name"]]
            domain = Domain(row["format"], row["scale_exp"])
            if raw.dtype != np.uint8 or tuple(row["shape"]) != field.value.codes.shape or domain != field.value.domain:
                raise ValueError(f"Packed tensor metadata differs for {row['name']}.")
            packed = PackedValue(raw, row["shape"], domain)
            codes = packed.codes
            if codes.min() < -codec(domain.name).top or codes.max() > codec(domain.name).top:
                raise ValueError(f"Nonfinite Posit code in {row['name']}.")
            field.value = packed if keep_packed else Tensor(codes, domain)
            stored += raw.nbytes if keep_packed else codes.nbytes
    return stored


def inventory70(model, optimizer=None):
    fields = model.fields()
    return {"trainable_parameters": sum(p.value.codes.size for p in model.parameters.values()),
            "weight_container_bytes": sum(p.value.codes.nbytes for p in model.parameters.values()),
            "buffer_container_bytes": sum(p.value.codes.nbytes for p in model.buffers.values()),
            "packed_payload_bytes": sum((p.value.codes.size + (-p.value.codes.size) % (4 if b == 6 else 2 if b == 4 else 1))
                                        * b // 8 for p in fields.values() for b in (codec(p.value.domain.name).bits,)),
            "momentum_container_bytes": (sum(t.codes.nbytes for t in optimizer.velocity.values()) if optimizer else None),
            "weight_gradient_bytes_estimate": sum(p.value.codes.size * (2 if p.bn or codec(model.precision.grad_fmt).bits > 8 else 1)
                                                 for p in model.parameters.values())}
