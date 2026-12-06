import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent / "data"
MIRRORS = (
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "https://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
)
# Checksums are for the gzip files distributed by Zalando.
CHECKSUMS = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def checked_bytes(name):
    path = DATA / name
    expected = CHECKSUMS[name]
    if path.exists():
        raw = path.read_bytes()
        if hashlib.md5(raw).hexdigest() == expected:
            return raw
    DATA.mkdir(exist_ok=True)
    failures = []
    for base in MIRRORS:
        try:
            with urllib.request.urlopen(base + name, timeout=90) as response:
                raw = response.read()
            if hashlib.md5(raw).hexdigest() != expected:
                raise ValueError("MD5 mismatch")
            temp = path.with_suffix(".download")
            temp.write_bytes(raw)
            temp.replace(path)
            return raw
        except (OSError, ValueError) as error:
            failures.append(f"{base}: {error}")
    raise RuntimeError(f"Could not download {name}: {' | '.join(failures)}")


def load_split(prefix):
    images = gzip.decompress(checked_bytes(f"{prefix}-images-idx3-ubyte.gz"))
    targets = gzip.decompress(checked_bytes(f"{prefix}-labels-idx1-ubyte.gz"))
    header = struct.unpack_from(">IIII", images)
    if header != (2051, 60_000 if prefix == "train" else 10_000, 28, 28):
        raise ValueError(f"Unexpected Fashion-MNIST image header: {header}")
    count = header[1]
    if struct.unpack_from(">II", targets) != (2049, count):
        raise ValueError("Unexpected Fashion-MNIST label header")
    return (np.frombuffer(images, np.uint8, offset=16).reshape(count, 1, 28, 28),
            np.frombuffer(targets, np.uint8, offset=8).astype(np.int64))


def normalize(images):
    return (images.astype(np.float32) / np.float32(255) - np.float32(0.2860)) / np.float32(0.3300)
