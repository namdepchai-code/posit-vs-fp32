"""Read the verified Fashion-MNIST IDX data already mounted on Kaggle."""

import gzip
import hashlib
import struct
from pathlib import Path

import numpy as np


KAGGLE_DATASET = "https://www.kaggle.com/datasets/zalando-research/fashionmnist"
RAW_HASH = {
    "train-images-idx3-ubyte": "c59f468a2f672dc815687fe0f83887768d799fd8a3f3276145d20f83aa44d888",
    "train-labels-idx1-ubyte": "bad3541b69d912435c50bb6ba87bec294ff4f6a2e1246121d8633921760443d9",
    "t10k-images-idx3-ubyte": "5b4141f0afbad91edebe8549f8fcffe087ea10ca49f1dbef5c9a5cd8815ce37b",
    "t10k-labels-idx1-ubyte": "0402a96d92fd2663957122ceb108a494c5af83dab82d92729df917d7dec38c34",
}


def read_file(folder, filename):
    raw_path = folder / filename
    if raw_path.is_file():
        data = raw_path.read_bytes()
    else:
        with gzip.open(folder / f"{filename}.gz", "rb") as stream:
            data = stream.read()
    if hashlib.sha256(data).hexdigest() != RAW_HASH[filename]:
        raise ValueError(f"Fashion-MNIST checksum mismatch: {filename}")
    return data


def dataset_dir(input_root="/kaggle/input"):
    base = Path(input_root)
    if not base.is_dir():
        raise FileNotFoundError(f"Kaggle input directory not found: {base}")
    candidates = set(base.rglob("train-images-idx3-ubyte"))
    candidates.update(base.rglob("train-images-idx3-ubyte.gz"))
    for candidate in sorted(candidates, key=lambda p: ("zalando-research" not in p.parts, str(p))):
        parent = candidate.parent
        if all((parent / name).is_file() or (parent / f"{name}.gz").is_file() for name in RAW_HASH):
            return parent
    raise FileNotFoundError(f"Use Add Input to attach {KAGGLE_DATASET}")


def load_fashion(folder, split):
    folder = Path(folder)
    data = read_file(folder, f"{split}-images-idx3-ubyte")
    labels = read_file(folder, f"{split}-labels-idx1-ubyte")
    count = 60_000 if split == "train" else 10_000
    if struct.unpack_from(">IIII", data) != (2051, count, 28, 28):
        raise ValueError("Invalid Fashion-MNIST image header")
    if struct.unpack_from(">II", labels) != (2049, count):
        raise ValueError("Invalid Fashion-MNIST label header")
    return (np.frombuffer(data, dtype=np.uint8, offset=16).reshape(count, 1, 28, 28),
            np.frombuffer(labels, dtype=np.uint8, offset=8).astype(np.int64))
