"""Python adapter for the authors' PositNN C++ LeNet-5 and Universal."""

import ctypes as ct
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from fashion_data import normalize


ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor"
LIBRARIES = {}
DLL_DIRECTORIES = []
POSITNN_REV = "64718d7642b11cc6a255f0de68b6435f0f803145"
UNIVERSAL_REV = "47c4f9ba123c40d5a6cb52a067790e183847f31d"


def address(array):
    return array.ctypes.data if array is not None else None


def load_upstream(quire, threads):
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if not compiler:
        raise RuntimeError("PositNN cần g++ có sẵn trong môi trường notebook.")
    source = ROOT / "upstream_bridge.cpp"
    patch = "\n\tstd::vector<StdTensor<T>>& checkpoint_velocities() { return _velocities; }\n\nprivate:\n"
    identifier = hashlib.sha256(source.read_bytes() + patch.encode() +
                                f"{POSITNN_REV}:{UNIVERSAL_REV}:{compiler}".encode()).hexdigest()[:14]
    key = (identifier, int(quire), threads)
    if key in LIBRARIES:
        return LIBRARIES[key]
    original = VENDOR / "positnn"
    universal = VENDOR / "universal" / "include"
    if not (original / "include/positnn/positnn").is_file() or not universal.is_dir():
        raise FileNotFoundError("Thiếu mã nguồn vendor. Giải nén bộ Kaggle đầy đủ.")
    folder = ROOT / ".build" / f"upstream_{identifier}_{int(quire)}_{threads}"
    folder.mkdir(parents=True, exist_ok=True)
    windows = sys.platform == "win32"
    binary = folder / ("positnn.dll" if windows else "positnn.so")
    if not binary.is_file():
        headers = folder / "include"
        shutil.copytree(original / "include", headers, dirs_exist_ok=True)
        sgd = headers / "positnn/optimizer/SGD.hpp"
        text = sgd.read_text(encoding="utf-8")
        assert text.count("\nprivate:\n") == 1
        sgd.write_text(text.replace("\nprivate:\n", patch), encoding="utf-8")
        lenet = original / "examples/fashionmnist_lenet5/include"
        temporary = binary.with_name(f"{binary.stem}_{os.getpid()}{binary.suffix}")
        platform_flags = ["-static-libgcc", "-static-libstdc++"] if windows else ["-fPIC"]
        command = [
            compiler, "-std=c++17", "-O3", "-DNDEBUG", "-pthread", "-shared",
            "-Wno-missing-template-keyword", f"-DQUIRE_MODE={int(quire)}", "-DUNDERFLOW_MODE=0",
            f"-DLL_THREADS={threads}", "-DHL_THREADS=1", *platform_flags,
            "-I", str(headers), "-I", str(universal), "-I", str(lenet),
            str(source), "-o", str(temporary),
        ]
        result = subprocess.run(command, capture_output=True, text=True, errors="replace")
        if result.returncode:
            raise RuntimeError(f"Không biên dịch được PositNN gốc.\n{result.stderr}")
        temporary.replace(binary)
    if windows:
        DLL_DIRECTORIES.append(os.add_dll_directory(str(Path(compiler).parent)))
    lib = ct.CDLL(str(binary))
    integer, pointer = ct.c_int, ct.c_void_p
    options = [
        ("upstream_create", pointer, (integer,) * 4 + (pointer,)),
        ("upstream_destroy", None, (pointer,)),
        ("upstream_batch", integer, (pointer,) * 3 + (integer, integer, ct.c_float) + (pointer,) * 3),
        ("upstream_state", integer, (pointer,) * 5),
        ("upstream_restore", integer, (pointer,) * 4 + (integer,)),
        ("upstream_error", ct.c_char_p, ()),
    ]
    for name, returns, types in options:
        function = getattr(lib, name)
        function.restype = returns
        function.argtypes = types
    LIBRARIES[key] = lib
    return lib


class UpstreamLeNet:
    def __init__(self, initial, experiment, threads):
        self.lib = load_upstream(experiment.quire, threads)
        tensors = list(initial.state_dict().values())
        self.sizes = [tuple(tensor.shape) for tensor in tensors]
        weights = np.concatenate([tensor.numpy().ravel() for tensor in tensors])
        self.count = weights.size
        self.handle = self.lib.upstream_create(
            *experiment.core, experiment.optimizer[0], experiment.loss[0], address(weights),
        )
        if not self.handle:
            raise self.error()

    def error(self):
        return RuntimeError(self.lib.upstream_error().decode("utf-8", errors="replace"))

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.upstream_destroy(self.handle)

    def state(self):
        master = np.empty(self.count, dtype=np.uint16)
        velocity = np.empty_like(master)
        has_velocity = np.empty(len(self.sizes), dtype=np.uint8)
        inference = np.empty_like(master)
        arrays = (master, velocity, has_velocity, inference)
        if self.lib.upstream_state(self.handle, *(address(array) for array in arrays)):
            raise self.error()
        return arrays

    def restore(self, master, velocity=None, has_velocity=None, *, inference=False):
        if self.lib.upstream_restore(self.handle, address(master), address(velocity),
                                     address(has_velocity), int(inference)):
            raise self.error()

    def run_batch(self, images, labels, lr=None, momentum=0.5, *, return_logits=False):
        if momentum != 0.5:
            raise ValueError("The reference optimizer uses momentum 0.5")
        normalized = np.ascontiguousarray(normalize(images))
        labels = np.ascontiguousarray(labels, dtype=np.uint8)
        prediction = np.empty(len(images), dtype=np.int64)
        logits = np.empty((len(images), 10), dtype=np.float32) if return_logits else None
        loss = ct.c_double()
        if self.lib.upstream_batch(self.handle, address(normalized), address(labels), len(images),
                                   int(lr is not None), lr or 0, address(prediction),
                                   address(logits), ct.byref(loss)):
            raise self.error()
        return (prediction, logits) if return_logits else (loss.value, prediction)
