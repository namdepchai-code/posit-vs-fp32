"""Legacy posit arithmetic for the PositNN Fashion-MNIST experiment."""

import ctypes as ct
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
_LIBRARIES = {}
_DLL_DIRECTORIES = []


def load_kernels():
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if not compiler:
        raise RuntimeError("Install GCC with OpenMP and add g++ to PATH, or set CXX.")
    source = ROOT / "posit_kernels.cpp"
    signature = hashlib.sha256(source.read_bytes() + compiler.encode()).hexdigest()[:12]
    if signature in _LIBRARIES:
        return _LIBRARIES[signature]
    build = ROOT / ".build"
    build.mkdir(exist_ok=True)
    windows = sys.platform == "win32"
    target = build / f"posit_{signature}{'.dll' if windows else '.so'}"
    if not target.exists():
        temporary = build / f"{target.stem}.{os.getpid()}{target.suffix}"
        flags = ["-static-libgcc", "-static-libstdc++"] if windows else ["-fPIC"]
        subprocess.run([compiler, "-std=c++17", "-O3", "-march=native", "-fopenmp",
                        "-shared", *flags, str(source), "-o", str(temporary)], check=True)
        temporary.replace(target)
    if windows:
        _DLL_DIRECTORIES.append(os.add_dll_directory(str(Path(compiler).parent)))
    lib = ct.CDLL(str(target))
    pointer, integer, size = ct.c_void_p, ct.c_int, ct.c_int64
    signatures = {
        "posit_create": (pointer, (integer, integer, integer)),
        "posit_destroy": (None, (pointer,)),
        "posit_values": (None, (pointer, pointer)),
        "posit_decode_dot": (None, (pointer, pointer, pointer, size, integer, pointer)),
        "posit_encode": (None, (pointer, pointer, pointer, size, integer)),
        "posit_dot": (None, (pointer,) * 5 + (integer,) * 4),
        "posit_certify": (size, (pointer,) * 6 + (integer,) * 3 + (ct.c_double, integer)),
        "posit_sum": (None, (pointer, pointer, pointer, integer, integer, integer, integer)),
        "posit_affine": (None, (pointer,) * 4 + (integer,) * 4),
    }
    for name, (returns, args) in signatures.items():
        function = getattr(lib, name)
        function.restype = returns
        function.argtypes = args
    _LIBRARIES[signature] = lib
    return lib


def address(array):
    return array.ctypes.data if array is not None else None


class Posit:
    def __init__(self, spec, threads, lookup=False):
        self.bits, self.es = spec
        self.threads = threads
        self.scale = (self.bits - 2) * (1 << self.es)
        self.lib = load_kernels()
        self.handle = self.lib.posit_create(*spec, threads if lookup else 0)
        self.values = np.empty(1 << self.bits, dtype=np.float64)
        self.lib.posit_values(self.handle, address(self.values))
        self.quire_dots = 0
        self.fixed_point_dots = 0

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.posit_destroy(self.handle)

    def encode(self, values):
        values = np.asarray(values, dtype=np.float64, order="C")
        result = np.empty(values.shape, dtype=np.uint16)
        self.lib.posit_encode(self.handle, address(values), address(result), result.size, self.threads)
        return result

    def decode(self, codes):
        return self.values[codes]

    def quantize(self, values):
        return self.decode(self.encode(values))

    def decode_dot_operand(self, codes):
        values = np.empty(codes.shape, dtype=np.float64)
        stats = np.empty(2, dtype=np.uint64)
        self.lib.posit_decode_dot(self.handle, address(codes), address(values), codes.size,
                                  self.threads, address(stats))
        return values, int(stats[0]), int(stats[1])

    def dot(self, left, right, bias=None, *, quire):
        """Each row of left against each row of right, bias inside the sum."""
        left = np.ascontiguousarray(left)
        right = np.ascontiguousarray(right)
        rows, length = left.shape
        cols, right_length = right.shape
        if length != right_length:
            raise ValueError("Dot products require equal row lengths")
        result = np.empty((rows, cols), dtype=np.uint16)
        if not quire:
            self.lib.posit_dot(self.handle, address(left), address(right), address(bias),
                               address(result), rows, cols, length, self.threads)
            return result
        if self.scale > 24:
            raise ValueError("The quire dot kernel requires a core scale of at most 24")
        a, a_max, a_unit = self.decode_dot_operand(left)
        b, b_max, b_unit = self.decode_dot_operand(right)
        estimates = (torch.from_numpy(a) @ torch.from_numpy(b).T).numpy()
        bias_bound = 0
        unit = a_unit * b_unit
        if bias is not None:
            c, c_max, c_unit = self.decode_dot_operand(bias)
            estimates += c
            bias_bound = c_max << self.scale
            bias_unit = c_unit << self.scale
            unit = min(unit, bias_unit) if unit and bias_unit else unit or bias_unit
        max_scaled = length * a_max * b_max + bias_bound
        # Every partial sum is a multiple of unit and bounded in magnitude by
        # max_scaled. If its integer coefficient fits FP64, BLAS is exact.
        if unit == 0 or max_scaled // unit <= (1 << 53):
            radius = 0.0
        else:
            # Conservative dot/bias error bound, including partial reductions.
            radius = (2 * length + 4) * np.finfo(np.float64).eps * (
                max_scaled / (1 << (2 * self.scale))
            )
        self.fixed_point_dots += self.lib.posit_certify(
            self.handle, address(left), address(right), address(bias), address(estimates),
            address(result), rows, cols, length, radius, self.threads,
        )
        self.quire_dots += result.size
        return result

    def sum_rows(self, rows, *, quire):
        rows = np.ascontiguousarray(rows)
        result = np.empty(len(rows), dtype=np.uint16)
        self.lib.posit_sum(self.handle, address(rows), address(result), *rows.shape,
                           int(quire), self.threads)
        return result

    def affine(self, first, second, multiplier):
        """One rounding for first × multiplier + second. The scalar is dyadic."""
        significand, exponent = np.frexp(float(self.quantize(multiplier)))
        if abs(significand) != 0.5:
            raise ValueError("SGD multipliers must be signed powers of two")
        first, second = np.ascontiguousarray(first), np.ascontiguousarray(second)
        result = np.empty(first.shape, dtype=np.uint16)
        self.lib.posit_affine(self.handle, address(first), address(second), address(result),
                              result.size, int(exponent) - 1, int(significand < 0), self.threads)
        return result


def pack_codes(codes, width):
    """Little-endian bit stream, padded once at the end of the payload."""
    codes = np.asarray(codes, dtype=np.uint16).ravel()
    if width == 8:
        return codes.astype(np.uint8).tobytes()
    if width == 16:
        return codes.astype("<u2").tobytes()
    words = codes.astype("<u2").view(np.uint8).reshape(-1, 2)
    bits = np.unpackbits(words, axis=1, bitorder="little")[:, :width]
    return np.packbits(bits.ravel(), bitorder="little").tobytes()
