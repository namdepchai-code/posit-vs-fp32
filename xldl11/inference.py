"""Load the exported weights and run inference on Fashion-MNIST images."""

import json
from pathlib import Path

import numpy as np
import torch

from fashion_data import normalize
from lenet import FloatLeNet, PositLeNet
from study_config import EXPERIMENTS, THREADS


def unpack_codes(payload, bits, count):
    if len(payload) != (bits * count + 7) // 8:
        raise ValueError("Packed weight byte count does not match its metadata")
    if bits == 8:
        return np.frombuffer(payload, dtype=np.uint8).astype(np.uint16)
    if bits == 16:
        return np.frombuffer(payload, dtype="<u2").copy()
    if bits not in {10, 12}:
        raise ValueError(f"Unsupported packed width {bits}")
    bit_array = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), bitorder="little")
    words = bit_array[:bits * count].reshape(count, bits).astype(np.uint16)
    return np.sum(words << np.arange(bits, dtype=np.uint16), axis=1, dtype=np.uint16)


def load_inference(folder, threads=THREADS):
    """Return a predictor accepting uint8 images with shape [N, 1, 28, 28]."""
    directory = Path(folder)
    final = json.loads((directory / "final.json").read_text(encoding="utf-8"))
    metadata = json.loads((directory / "weights.json").read_text(encoding="utf-8"))
    payload = (directory / metadata["payload"]).read_bytes()
    experiment = EXPERIMENTS[final["variant"]]
    if len(payload) != metadata["bytes"]:
        raise ValueError("Unexpected weight payload size")
    torch.set_num_threads(threads)
    initial = FloatLeNet().eval()
    if experiment.core is None:
        values = np.frombuffer(payload, dtype="<f4")
    else:
        values = unpack_codes(payload, metadata["bits"], final["parameters"])
    tensors = []
    for record in metadata["tensors"]:
        start = record["bit_offset"] // metadata["bits"]
        count = int(np.prod(record["shape"]))
        tensors.append(values[start:start + count].reshape(record["shape"]))
    if experiment.core is None:
        initial.load_state_dict({
            record["name"]: torch.from_numpy(tensor.copy())
            for record, tensor in zip(metadata["tensors"], tensors)
        })

        def predict(images):
            with torch.inference_mode():
                logits = initial(torch.from_numpy(normalize(images))).numpy()
            return logits.argmax(axis=1), logits
    else:
        if final.get("backend") == "upstream":
            from upstream_backend import UpstreamLeNet

            model = UpstreamLeNet(initial, experiment, threads)
            model.restore(values, inference=True)

            def predict(images):
                labels = np.zeros(len(images), dtype=np.uint8)
                return model.run_batch(images, labels, return_logits=True)
        else:
            model = PositLeNet(initial, experiment, threads)
            model.weights = tensors

            def predict(images):
                codes, _ = model.forward(images, training=False)
                return np.argmax(np.bitwise_xor(codes, model.sign_bit), axis=1), model.core.decode(codes)
    return predict
