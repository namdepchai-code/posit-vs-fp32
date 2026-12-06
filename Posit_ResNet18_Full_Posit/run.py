"""Run the full-Posit CIFAR-10 cases on CPU."""

import argparse
import json
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np

from posit import FORMATS, Posit
from resnet import SGD, ResNet18, cross_entropy


CLASSES = "airplane automobile bird cat deer dog frog horse ship truck".split()
MEAN = ("0.4914", "0.4822", "0.4465")
STD = ("0.2470", "0.2435", "0.2616")
DEFAULT_FORMATS = ("P4", "P6a", "P8a", "P16a")
RUNS = Path(__file__).resolve().parent / "runs"


def pixel_table(p):
    means, deviations = tuple(map(Fraction, MEAN)), tuple(map(Fraction, STD))
    return np.array([[p.literal((Fraction(v, 255) - m) / s) for v in range(256)]
                     for m, s in zip(means, deviations)], dtype=p.dtype).T


def images_in(root):
    images = []
    for label, name in enumerate(CLASSES):
        folder = root / name
        if not folder.is_dir():
            raise ValueError(f"Missing class folder {folder}")
        images.extend((path, label) for path in sorted(folder.rglob("*"))
                      if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"})
    if not images:
        raise ValueError(f"No CIFAR-10 images in {root}")
    return images


def split_dataset(args):
    if args.synthetic:
        seed = np.random.default_rng(args.seed)
        # A fixed small input for exercising the same 32 × 32 architecture locally.
        train_count = args.train_limit or 2
        eval_count = args.eval_limit or 1

        def generate(size):
            return [(seed.integers(0, 256, (32, 32, 3), dtype=np.uint8), i % 10) for i in range(size)]

        return generate(train_count), generate(eval_count), generate(eval_count)

    seed = np.random.default_rng(29)
    separate_test = images_in(args.data / "test")
    test = [separate_test[i] for i in seed.permutation(len(separate_test))[:args.eval_limit]]
    if args.command == "infer":
        return [], [], test

    source = images_in(args.data / "train")
    labels = np.array([label for _, label in source])
    rng = np.random.default_rng(2026)
    train_idx, val_idx = [], []
    for label in range(10):
        indices = rng.permutation(np.flatnonzero(labels == label))
        val_count = max(1, (len(indices) + 5) // 10)
        train_idx.extend(indices[val_count:])
        val_idx.extend(indices[:val_count])
    train = [source[i] for i in rng.permutation(train_idx)[:args.train_limit]]
    val = [source[i] for i in rng.permutation(val_idx)[:args.eval_limit]]
    if not train or not val:
        raise ValueError("The CIFAR-10 training split needs train and validation images.")
    return train, val, test


def batches(samples, table, batch_size, rng=None):
    if isinstance(samples[0][0], Path):
        from PIL import Image

    order = range(len(samples)) if rng is None else rng.permutation(len(samples))
    for start in range(0, len(order), batch_size):
        pixels, labels = [], []
        for i in order[start:start + batch_size]:
            source, label = samples[i]
            if isinstance(source, Path):
                with Image.open(source) as image:
                    source = np.asarray(image.convert("RGB"), dtype=np.uint8)
            if source.shape != (32, 32, 3):
                raise ValueError("CIFAR-10 requires a 32 × 32 RGB image.")
            if rng is not None:
                padded = np.pad(source, ((4, 4), (4, 4), (0, 0)))
                row, col = rng.integers(0, 9, 2)
                source = padded[row:row + 32, col:col + 32]
                if rng.integers(0, 2):
                    source = source[:, ::-1]
            pixels.append(table[source, np.arange(3)])
            labels.append(label)
        yield np.stack(pixels), np.array(labels, dtype=np.int64)


def save_model(model, file):
    temporary = file.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, posit_format=np.array(model.p.name), **model.arrays())
    temporary.replace(file)


def load_model(model, file):
    with np.load(file, allow_pickle=False) as archive:
        if archive["posit_format"].item() != model.p.name:
            raise ValueError(f"Checkpoint format differs from {model.p.name}: {file}")
        model.load_arrays({name: archive[name] for name in archive.files if name != "posit_format"})


def checkpoint_path(directory, name):
    imported = directory / f"{name}.npz"
    return imported if imported.is_file() else directory / name / "best.npz"


def import_t00(args):
    # The training and inference commands have no PyTorch dependency.
    import torch

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = checkpoint["model"]
    for name in args.formats:
        p = Posit(name)
        model = ResNet18(p, initialize=False)
        expected = model.arrays()
        source_names = {key for key in state if not key.endswith(".num_batches_tracked")}
        if source_names != set(expected):
            raise ValueError("Input checkpoint does not match the original CIFAR-10 ResNet-18.")
        for key, array in expected.items():
            tensor = state[key]
            if tensor.dtype != torch.float32:
                raise ValueError(f"Expected a float32 source tensor for {key}.")
            raw = tensor.detach().contiguous().numpy().view(np.uint32)
            if raw.ndim == 4:
                raw = raw.transpose(0, 2, 3, 1)
            array[:] = p.from_float32_bits(raw)
        file = args.output / f"{name}.npz"
        save_model(model, file)
        print(f"{name}: imported T00 epoch {checkpoint.get('epoch', '?')} -> {file}", flush=True)


def score(model, samples, table, batch_size):
    p = model.p
    correct, loss_sum, forward_seconds = 0, Fraction(), 0.0
    for x, y in batches(samples, table, batch_size):
        start = perf_counter()
        logits = model.forward(x)
        forward_seconds += perf_counter() - start
        losses = cross_entropy(p, logits, y)
        loss_sum += sum(map(p.as_fraction, losses))
        correct += int(np.count_nonzero(logits.argmax(axis=1) == y))
    return {"samples": len(samples), "correct": correct,
            "top1_pct": 100 * correct / len(samples), "mean_loss": str(loss_sum / len(samples)),
            "forward_seconds": forward_seconds}


def train_case(model, data, table, args, case):
    p = model.p
    rng = np.random.default_rng(args.seed)
    optimizer = SGD(model)
    checkpoint = case / "best.npz"
    best, history = -1, []
    for epoch in range(1, args.epochs + 1):
        drops = sum(epoch > end for end in (14, 35, 58))
        lr = p.literal(Fraction(args.lr) / 10**drops)
        start = perf_counter()
        for step, (x, y) in enumerate(batches(data[0], table, args.batch_size, rng), 1):
            logits = model.forward(x, training=True)
            loss, dy = cross_entropy(p, logits, y, gradient=True)
            model.backward(dy)
            optimizer.step(lr)
            if args.log_every and step % args.log_every == 0:
                print(f"{p.name} epoch {epoch} step {step} loss {p.as_fraction(loss)}", flush=True)
        validation = score(model, data[1], table, args.batch_size)
        if validation["correct"] > best:
            best = validation["correct"]
            save_model(model, checkpoint)
        history.append({"epoch": epoch, "lr_posit": str(p.as_fraction(lr)),
                        "epoch_seconds": perf_counter() - start, "validation": validation})
        print(f"{p.name} epoch {epoch}/{args.epochs} | LR {p.as_fraction(lr)} | "
              f"val {validation['correct']}/{validation['samples']}", flush=True)
    load_model(model, checkpoint)
    return {"history": history, "test": score(model, data[2], table, args.batch_size)}


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("import-t00", "infer", "train"):
        command = commands.add_parser(name)
        command.add_argument("--formats", nargs="+", choices=(*FORMATS, "all"), default=DEFAULT_FORMATS)
        command.add_argument("--output", type=Path, default=RUNS / name)
        if name == "import-t00":
            command.add_argument("--checkpoint", type=Path, required=True)
            continue
        inputs = command.add_mutually_exclusive_group(required=True)
        inputs.add_argument("--data", type=Path, help="CIFAR-10 root containing train/ and test/")
        inputs.add_argument("--synthetic", action="store_true", help="small deterministic smoke check")
        command.add_argument("--batch-size", type=positive, default=2)
        command.add_argument("--eval-limit", type=positive)
        command.add_argument("--seed", type=int, default=17)
        if name == "infer":
            command.add_argument("--checkpoints", type=Path, required=True)
        else:
            command.add_argument("--epochs", type=positive, default=1)
            command.add_argument("--train-limit", type=positive)
            command.add_argument("--lr", default="0.1", help="exact decimal turned into the selected Posit")
            command.add_argument("--log-every", type=positive)
    args = parser.parse_args()
    args.formats = tuple(FORMATS) if "all" in args.formats else tuple(dict.fromkeys(args.formats))
    if args.command == "infer":
        args.train_limit = None
        paths = [checkpoint_path(args.checkpoints, name) for name in args.formats]
        missing = [path for path in paths if not path.is_file()]
        if missing:
            parser.error(f"Missing Posit checkpoint(s): {', '.join(map(str, missing))}")
    if args.command == "train" and Fraction(args.lr) <= 0:
        parser.error("--lr must be positive")
    return args


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "import-t00":
        import_t00(args)
        return
    data = split_dataset(args)
    for name in args.formats:
        p = Posit(name)
        model = ResNet18(p, seed=args.seed, initialize=args.command == "train")
        table = pixel_table(p)
        case = args.output / name
        case.mkdir(exist_ok=True)
        result = {"format": name, "bits": p.bits, "es": p.es, "mode": args.command, "seed": args.seed,
                  "data": "synthetic" if args.synthetic else str(args.data), "batch_size": args.batch_size,
                  "backend": "cpu_integer_exact_dot_posit"}
        if args.command == "train":
            result.update(train_case(model, data, table, args, case))
        else:
            checkpoint = checkpoint_path(args.checkpoints, name)
            load_model(model, checkpoint)
            result.update(checkpoint=str(checkpoint), test=score(model, data[2], table, args.batch_size))
        path = case / "metrics.json"
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"{name} | test {result['test']['correct']}/{result['test']['samples']} | {path}", flush=True)


if __name__ == "__main__":
    main()
