from dataclasses import dataclass


@dataclass(frozen=True)
class Experiment:
    key: str
    group: str
    core: tuple[int, int] | None
    quire: bool
    optimizer: tuple[int, int] | None
    loss: tuple[int, int] | None
    paper_accuracy_pct: float


def uniform(key, group, bits, es, quire, accuracy):
    fmt = (bits, es)
    return Experiment(key, group, fmt, quire, fmt, fmt, accuracy)


def mixed(optimizer_bits, loss_bits, accuracy):
    return Experiment(f"O{optimizer_bits}L{loss_bits}", "mixed", (8, 2), True,
                      (optimizer_bits, 2), (loss_bits, 2), accuracy)


EXPERIMENTS = {
    experiment.key: experiment for experiment in (
        Experiment("FP32", "baseline", None, False, None, None, 90.42),
        uniform("P16E1", "uniform", 16, 1, False, 90.87),
        uniform("P12E1", "uniform", 12, 1, False, 90.15),
        uniform("P10E1", "uniform", 10, 1, False, 88.15),
        uniform("P8E0", "uniform", 8, 0, False, 10.00),
        uniform("Q-P10E1", "quire", 10, 1, True, 88.40),
        uniform("Q-P8E0", "quire", 8, 0, True, 13.84),
        uniform("Q-P8E1", "quire", 8, 1, True, 12.86),
        uniform("Q-P8E2", "quire", 8, 2, True, 19.39),
        mixed(12, 8, 88.40),
        mixed(12, 12, 90.07),
        mixed(12, 10, 90.25),
        mixed(10, 10, 88.08),
    )
}

GROUPS = {
    "uniform": ["FP32", *(e.key for e in EXPERIMENTS.values() if e.group == "uniform")],
    "quire_mixed": [e.key for e in EXPERIMENTS.values() if e.group in {"quire", "mixed"}],
    "all": list(EXPERIMENTS),
}

PAPER_EPOCHS = 10
TRAIN_BATCH = 64
TEST_BATCH = 1024
LEARNING_RATE = 1 / 16
MOMENTUM = 0.5
SEED = 2026
THREADS = 6
HOURS = 6.0
CLASSES = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal",
           "Shirt", "Sneaker", "Bag", "Ankle boot")
