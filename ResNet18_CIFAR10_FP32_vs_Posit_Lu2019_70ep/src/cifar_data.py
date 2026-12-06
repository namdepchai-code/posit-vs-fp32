"""CIFAR-10 PNG/binary loaders, reproducible splits and integer pixel preprocessing."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from hashlib import file_digest, sha256
from io import BytesIO
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen
import os
import shutil
import tarfile

import numpy as np
from PIL import Image

from scaled_posit import Tensor, codec, literal


CLASSES = tuple("airplane automobile bird cat deer dog frog horse ship truck".split())
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
KAGGLE_INPUT = Path("/kaggle/input")
PREFERRED_KAGGLE_DATASET = "cifar10-pngs-in-folders"
MEAN = ("0.4914", "0.4822", "0.4465")
STD = ("0.2470", "0.2435", "0.2616")
TRAIN_BIN = tuple(f"data_batch_{i}.bin" for i in range(1, 6))
BINARY_FILES = (*TRAIN_BIN, "test_batch.bin")
BINARY_BYTES = 10_000 * 3073
BINARY_URLS = (
    "https://storage.googleapis.com/mirror.tensorflow.org/www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
    "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
)
BINARY_ARCHIVE_BYTES = 170_052_171
BINARY_SHA256 = "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"


@dataclass(frozen=True)
class Sample:
    source: Path | np.ndarray
    label: int
    key: str


@dataclass(frozen=True)
class DataSplit:
    train: list
    val: list
    test: list
    source: str
    fingerprint: str
    full_counts: tuple


def valid_binary(root):
    return all((path := root / name).is_file() and path.stat().st_size == BINARY_BYTES
               for name in BINARY_FILES)


def valid_png(root):
    return all((root / part / name).is_dir() for part in ("train", "test") for name in CLASSES)


def extract_binary(archive, cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)
    root = cache_dir / "cifar-10-batches-bin"
    root.mkdir(exist_ok=True)
    with tarfile.open(archive, "r:gz") as bundle:
        for name in BINARY_FILES:
            if (root / name).is_file() and (root / name).stat().st_size == BINARY_BYTES:
                continue
            member = bundle.getmember(f"cifar-10-batches-bin/{name}")
            if not member.isfile() or member.size != BINARY_BYTES:
                raise ValueError(f"Unexpected binary CIFAR-10 member {member.name}.")
            with bundle.extractfile(member) as source, NamedTemporaryFile(dir=root, delete=False) as target:
                temporary = Path(target.name)
                try:
                    shutil.copyfileobj(source, target)
                except BaseException:
                    target.close()
                    temporary.unlink(missing_ok=True)
                    raise
            temporary.replace(root / name)
    return root


def download_binary(cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)
    root = cache_dir / "cifar-10-batches-bin"
    if valid_binary(root):
        return root
    archive = cache_dir / "cifar-10-binary.tar.gz"
    if not archive.is_file():
        print("Downloading official CIFAR-10 binary archive (about 162 MB).", flush=True)
        with NamedTemporaryFile(dir=cache_dir, delete=False) as file:
            temporary = Path(file.name)
        try:
            failures = []
            for url in BINARY_URLS:
                try:
                    with urlopen(url, timeout=60) as response, temporary.open("wb") as file:
                        remaining = BINARY_ARCHIVE_BYTES + 1
                        while remaining and (chunk := response.read(min(1 << 20, remaining))):
                            file.write(chunk)
                            remaining -= len(chunk)
                    verify_binary_archive(temporary)
                except (URLError, TimeoutError, ValueError) as error:
                    failures.append(f"{url}: {error}")
                    continue
                temporary.replace(archive)
                break
            else:
                raise RuntimeError("CIFAR-10 download failed. Set CIFAR_ROOT or use Add Input. " + " | ".join(failures))
        finally:
            temporary.unlink(missing_ok=True)
    else:
        verify_binary_archive(archive)
    return extract_binary(archive, cache_dir)


def verify_binary_archive(archive):
    if archive.stat().st_size != BINARY_ARCHIVE_BYTES:
        raise ValueError(f"Unexpected CIFAR-10 archive size for {archive}.")
    with archive.open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != BINARY_SHA256:
            raise ValueError(f"CIFAR-10 archive does not match the published SHA-256: {archive}")


def png_files(folder):
    for directory, _, names in os.walk(folder):
        for name in names:
            path = Path(directory, name)
            if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file():
                yield path


def binary_label_counts(root, names):
    counts = np.zeros(256, dtype=np.int64)
    for name in names:
        records = np.memmap(root / name, dtype=np.uint8, mode="r", shape=(10_000, 3073))
        counts += np.bincount(records[:, 0], minlength=256)
    return counts[:10].tolist() if not counts[10:].any() else []


def candidate_rank(root, require_full):
    binary = valid_binary(root)
    if binary:
        train = binary_label_counts(root, TRAIN_BIN)
        test = binary_label_counts(root, ("test_batch.bin",))
    else:
        train, test = ([sum(1 for _ in png_files(root / part / name)) for name in CLASSES]
                       for part in ("train", "test"))
    if not train or not test or min(train) < 2 or min(test) < 1:
        return None
    complete = train == [5000] * 10 and test == [1000] * 10
    if require_full and not complete:
        return None
    preferred_png = not binary and PREFERRED_KAGGLE_DATASET in root.parts
    return (not complete, not preferred_png, not binary, root.as_posix())


def locate_cifar(requested, cache_dir, auto_download, require_full=False, kaggle_dataset_only=False):
    specified = Path(requested).expanduser() if requested else None
    if specified is not None:
        if specified.is_file():
            with specified.open("rb") as file:
                digest = file_digest(file, "sha256").hexdigest()
            return extract_binary(specified, cache_dir / digest[:16])
        if valid_binary(specified) or valid_png(specified):
            return specified
    roots = [specified] if specified is not None else [KAGGLE_INPUT, Path.cwd() / "data"]
    candidates = set()
    for root in roots:
        if root.is_dir():
            candidates.update(p.parent for p in root.rglob("test") if valid_png(p.parent))
            candidates.update(p.parent for p in root.rglob("test_batch.bin") if valid_binary(p.parent))
    ranked = [(rank, candidate) for candidate in candidates
              if (not kaggle_dataset_only or specified is not None or PREFERRED_KAGGLE_DATASET in candidate.parts)
              and (rank := candidate_rank(candidate, require_full)) is not None]
    if ranked:
        chosen = min(ranked)[1]
        if len(candidates) > 1:
            print(f"CIFAR-10 discovery | selected {chosen} from {len(candidates)} candidate roots", flush=True)
        return chosen
    needed = "complete CIFAR-10" if require_full else "CIFAR-10 PNG or binary data"
    if requested:
        raise FileNotFoundError(f"CIFAR_ROOT does not identify {needed}: {requested}")
    if kaggle_dataset_only:
        raise FileNotFoundError("Attach swaroopkml/cifar10-pngs-in-folders with Add Input, or set CIFAR_ROOT to its mounted path.")
    if auto_download:
        return download_binary(cache_dir)
    raise FileNotFoundError(f"Could not find {needed}. Use Add Input, set CIFAR_ROOT, or enable AUTO_DOWNLOAD.")


def binary_samples(root, names):
    for name in names:
        records = np.memmap(root / name, dtype=np.uint8, mode="r", shape=(10_000, 3073))
        for index, record in enumerate(records):
            label = int(record[0])
            if label >= len(CLASSES):
                raise ValueError(f"Invalid label {label} in {name}, record {index}.")
            yield Sample(record[1:].reshape(3, 32, 32).transpose(1, 2, 0), label, f"{name}:{index}")


def png_samples(root, split):
    for label, name in enumerate(CLASSES):
        for path in sorted(png_files(root / split / name)):
            yield Sample(path, label, path.relative_to(root).as_posix())


def balanced_prefix(samples, cap):
    by_class = [[] for _ in CLASSES]
    for sample in samples:
        by_class[sample.label].append(sample)
    return list(islice((group[i] for i in range(max(map(len, by_class)))
                        for group in by_class if i < len(group)), cap))


def limited_samples(samples, order, limit, balanced):
    if balanced and limit is not None:
        return balanced_prefix((samples[i] for i in order), limit)
    return [samples[i] for i in order[:limit]]


def read_png_sample(sample):
    content = sample.source.read_bytes()
    with Image.open(BytesIO(content)) as file:
        image = np.asarray(file.convert("RGB"), dtype=np.uint8)
    if image.shape != (32, 32, 3):
        raise ValueError(f"Expected 32 x 32 RGB pixels: {sample.key}")
    return Sample(image, sample.label, sample.key), sha256(content).digest()


def make_split(root, train_limit=None, eval_limit=None, require_full=False, balanced_limits=False):
    binary = valid_binary(root)
    if binary:
        train = list(binary_samples(root, TRAIN_BIN))
        test = list(binary_samples(root, ("test_batch.bin",)))
        source = "CIFAR-10 binary"
    else:
        train, test = list(png_samples(root, "train")), list(png_samples(root, "test"))
        source = "CIFAR-10 PNG folders"
    labels = np.array([sample.label for sample in train], dtype=np.int64)
    test_labels = np.array([sample.label for sample in test], dtype=np.int64)
    label_count = np.bincount(labels, minlength=10)
    test_count = np.bincount(test_labels, minlength=10)
    if np.any(label_count < 2) or np.any(test_count == 0):
        raise ValueError("CIFAR-10 needs at least two train images and one test image per class.")
    if require_full and (np.any(label_count != 5000) or np.any(test_count != 1000)):
        raise ValueError("The full profile requires 5,000 train and 1,000 test images per class.")
    rng = np.random.default_rng(2026)
    train_idx, val_idx = [], []
    for label in range(10):
        indices = rng.permutation(np.flatnonzero(labels == label))
        val_count = max(1, round(Fraction(len(indices), 10)))
        val_idx.extend(indices[:val_count])
        train_idx.extend(indices[val_count:])
    full_counts = (len(train_idx), len(val_idx), len(test))
    train_view = limited_samples(train, rng.permutation(train_idx), train_limit, balanced_limits)
    val_view = limited_samples(train, rng.permutation(val_idx), eval_limit, balanced_limits)
    test_view = limited_samples(test, np.random.default_rng(29).permutation(len(test)), eval_limit, balanced_limits)
    digest = sha256()
    groups = (train_view, val_view, test_view)
    if binary:
        for group in groups:
            digest.update(f"{len(group)}\n".encode())
            for item in group:
                digest.update(f"{item.key}\t{item.label}\n".encode())
                digest.update(sha256(item.source.tobytes()).digest())
    else:
        print(f"CIFAR-10 | decoding {sum(map(len, groups)):,} PNGs into RAM once", flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for name, group in zip(("train", "validation", "test"), groups):
                digest.update(f"{len(group)}\n".encode())
                for start in range(0, len(group), 512):
                    for index, (item, checksum) in enumerate(pool.map(read_png_sample, group[start:start + 512]), start):
                        group[index] = item
                        digest.update(f"{item.key}\t{item.label}\n".encode())
                        digest.update(checksum)
                    processed = min(start + 512, len(group))
                    if processed == len(group) or processed % 4096 == 0:
                        print(f"CIFAR-10 | decoded {name} {processed:,}/{len(group):,}", flush=True)
    return DataSplit(train_view, val_view, test_view, f"{source} · {root}", digest.hexdigest(), full_counts)


def pixel_table(domain):
    mean, std = tuple(map(Fraction, MEAN)), tuple(map(Fraction, STD))
    rows = [[literal((Fraction(pixel, 255) - m) / s, domain).codes[()] for pixel in range(256)]
            for m, s in zip(mean, std)]
    return np.asarray(rows, dtype=codec(domain.name).dtype).T


def raw_batches(samples, batch_size, seed=None, epoch=0, start_batch=0):
    order = range(len(samples)) if seed is None else np.random.default_rng([seed, epoch]).permutation(len(samples))
    for batch, start in enumerate(range(0, len(samples), batch_size)):
        if batch < start_batch:
            continue
        rng = None if seed is None else np.random.default_rng([seed, epoch, batch, 19])
        pixels, labels, keys = [], [], []
        for index in order[start:start + batch_size]:
            example = samples[index]
            image = example.source
            if isinstance(image, Path):
                with Image.open(image) as file:
                    image = np.asarray(file.convert("RGB"), dtype=np.uint8)
            if image.shape != (32, 32, 3):
                raise ValueError(f"Expected 32 x 32 RGB pixels: {example.key}")
            if rng is not None:
                padded = np.pad(image, ((4, 4), (4, 4), (0, 0)))
                row, col = rng.integers(0, 9, size=2)
                image = padded[row:row + 32, col:col + 32]
                if rng.integers(0, 2):
                    image = image[:, ::-1]
            pixels.append(image)
            labels.append(example.label)
            keys.append(example.key)
        yield batch, np.stack(pixels), np.asarray(labels, dtype=np.int64), keys


def batches(samples, domain, batch_size, seed=None, epoch=0, start_batch=0, with_keys=False):
    table = pixel_table(domain)
    for batch, pixels, labels, keys in raw_batches(samples, batch_size, seed, epoch, start_batch):
        tensor = Tensor(table[pixels, np.arange(3)], domain)
        yield (batch, tensor, labels, keys) if with_keys else (batch, tensor, labels)
