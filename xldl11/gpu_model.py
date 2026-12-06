"""CUDA LeNet-5 with the PositNN formats, optimizer, and convolution layout."""

from functools import lru_cache
from pathlib import Path

import numpy as np


def magnitude(code, bits, es):
    pos = bits - 2
    regime = (code >> pos) & 1
    count = 0
    while pos >= 0 and ((code >> pos) & 1) == regime:
        pos -= 1
        count += 1
    k = count - 1 if regime else -count
    pos -= 1
    exponent = 0
    for _ in range(es):
        exponent = (exponent << 1) | (((code >> pos) & 1) if pos >= 0 else 0)
        pos -= 1
    fraction = max(pos + 1, 0)
    return np.ldexp(1 + (code & ((1 << fraction) - 1)) / (1 << fraction), k * (1 << es) + exponent)


@lru_cache(maxsize=None)
def encoding_tables(bits, es):
    half = 1 << (bits - 1)
    values = np.zeros(2 * half, dtype=np.float64)
    values[1:half] = [magnitude(i, bits, es) for i in range(1, half)]
    values[half] = np.nan
    values[half + 1:] = -values[half - 1:0:-1]
    # The fork used by the paper rounds at the discarded bit of the legacy
    # encoding. In a truncated exponent the transition can be geometric.
    boundaries = np.array([magnitude(2 * i + 1, bits + 1, es) for i in range(1, half - 1)])
    lower, upper = map(int, values[[1, half - 1]].view(np.uint64))
    shift = 52 - (bits - 2 - es)
    raw = np.arange(lower, upper, 1 << shift, dtype=np.uint64)
    points = raw.view(np.float64)
    left = np.searchsorted(boundaries, points, side="left")
    right = np.searchsorted(boundaries, points, side="right")
    at = left + 1 + ((right != left) & ((left + 1) % 2 == 1))
    after = right + 1
    lut = at.astype(np.uint32) | (after.astype(np.uint32) << 16)
    fmt = np.array([lower, upper, shift, (1 << shift) - 1, 2 * half - 1, half], dtype=np.uint64)
    return values, lut, fmt


class CudaPosit:
    def __init__(self, spec, cp, kernels):
        self.cp, self.kernels = cp, kernels
        self.bits, self.es = spec
        self.half = 1 << (self.bits - 1)
        self.scale = (self.bits - 2) * (1 << self.es)
        values, lut, fmt = encoding_tables(*spec)
        self.values, self.lut, self.fmt = map(cp.asarray, (values, lut, fmt))
        self.fixed = None
        if self.scale <= 24:
            fixed = values.copy()
            fixed[self.half] = 0
            self.fixed = cp.asarray(np.ldexp(fixed, self.scale).astype(np.int64))
        self.zero = cp.zeros(1, dtype=cp.int32)
        self.one = self.half >> 1

    def encode(self, values):
        cp = self.cp
        values = cp.ascontiguousarray(cp.asarray(values, dtype=cp.float64))
        out = cp.empty(values.shape, dtype=cp.int32)
        self.kernels["encode_array"](
            ((out.size + 255) // 256,), (256,),
            (values, out, self.lut, self.fmt, np.int32(out.size)),
        )
        return out

    def decode(self, codes):
        return self.values[codes]

    def quantize(self, data):
        return self.decode(self.encode(data))

    def dot(self, a, b, bias=None, *, quire):
        cp = self.cp
        a, b = cp.ascontiguousarray(a), cp.ascontiguousarray(b)
        rows, length = a.shape
        cols = b.shape[0]
        dims = tuple(map(np.int32, (rows, cols, length, bias is not None)))
        bound_bias = self.zero if bias is None else bias
        out = cp.empty((rows, cols), dtype=cp.int32)
        if not quire:
            self.kernels["rounded_dot"](
                ((cols + 15) // 16, (rows + 15) // 16), (16, 16),
                (a, b, bound_bias, out, self.values, self.lut, self.fmt, *dims),
            )
            return out

        if self.fixed is None:
            raise ValueError("Unsupported core format for exact quire dot")
        left, right = self.decode(a), self.decode(b)
        estimate = left @ right.T
        bound = cp.max(cp.abs(left)) * cp.max(cp.abs(right)) * length
        if bias is not None:
            float_bias = self.decode(bias)
            estimate += float_bias
            bound += cp.max(cp.abs(float_bias))
        # Each term is a multiple of 2**(-2*scale). If all possible
        # partial sums fit 53 bits on that lattice, FP64 is exact.
        exact = bound < 2.0 ** (53 - 2 * self.scale)
        radius = cp.where(exact, 0.0, bound * ((2 * length + 4) * 2.0**-52))
        self.kernels["certify_dot"](
            ((out.size + 255) // 256,), (256,),
            (a, b, bound_bias, estimate, radius, out, self.fixed, self.lut, self.fmt,
             *dims, np.int32(self.scale)),
        )
        return out

    def sum_rows(self, rows, *, quire):
        cp = self.cp
        rows = cp.ascontiguousarray(rows)
        count, length = rows.shape
        if quire:
            return self.dot(rows, cp.full((1, length), self.one, dtype=cp.int32), quire=True)[:, 0]
        result = cp.empty(count, dtype=cp.int32)
        self.kernels["rounded_reduce"](
            ((count + 127) // 128,), (128,),
            (rows, result, self.values, self.lut, self.fmt, np.int32(count), np.int32(length)),
        )
        return result


class GpuLeNet:
    """The same architecture and global batch layout on each GPU rank."""

    def __init__(self, initial, experiment, cp):
        self.cp, self.experiment = cp, experiment
        self.quire = experiment.quire
        self.core = self.optimizer = self.loss = None
        palette = (np.arange(256, dtype=np.float32) / np.float32(255) - np.float32(0.2860)) / np.float32(0.3300)
        self.pixels = cp.asarray(palette)
        parameters = [p.numpy() for p in initial.state_dict().values()]
        self.shapes = [p.shape for p in parameters]
        self.offsets = np.concatenate(([0], np.cumsum([p.size for p in parameters])))
        parameters = cp.asarray(np.concatenate([p.ravel() for p in parameters]))
        if experiment.core:
            source = Path(__file__).with_name("posit_gpu.cu").read_text(encoding="utf-8")
            module = cp.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
            kernels = {name: module.get_function(name) for name in
                       ("encode_array", "rounded_dot", "rounded_reduce", "certify_dot")}
            formats = {key: CudaPosit(key, cp, kernels) for key in
                       dict.fromkeys((experiment.core, experiment.optimizer, experiment.loss))}
            self.core, self.optimizer, self.loss = [formats[key] for key in
                                                    (experiment.core, experiment.optimizer, experiment.loss)]
            self.pixels = self.core.encode(self.pixels)
            parameters = self.optimizer.encode(parameters)
        self.master = parameters
        self.velocity = cp.zeros_like(parameters)
        self.refresh()

    def refresh(self):
        self.inference = self.master if self.core is self.optimizer else self.core.encode(
            self.optimizer.decode(self.master),
        )
        self.weights = [self.inference[a:b].reshape(shape) for a, b, shape in
                        zip(self.offsets, self.offsets[1:], self.shapes)]

    def dot(self, a, b, bias=None):
        if self.core:
            return self.core.dot(a, b, bias, quire=self.quire)
        result = a @ b.T
        return result if bias is None else result + bias

    def sum_rows(self, rows):
        return self.core.sum_rows(rows, quire=self.quire) if self.core else rows.sum(axis=1)

    def ordered(self, array):
        return array ^ self.core.half if self.core else array

    def relu(self, array):
        return self.cp.where(array < self.core.half, array, 0) if self.core else self.cp.maximum(array, 0)

    def columns(self, x, padding):
        cp = self.cp
        if padding:
            x = cp.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
        window = cp.lib.stride_tricks.sliding_window_view(x, (5, 5), axis=(2, 3))
        batch, channels, height, width, _, _ = window.shape
        return cp.ascontiguousarray(window.transpose(0, 2, 3, 1, 4, 5)).reshape(
            batch * height * width, channels * 25,
        ), height, width

    @staticmethod
    def nchw(matrix, count, height, width):
        return matrix.reshape(count, height, width, -1).transpose(0, 3, 1, 2)

    def pool(self, x):
        cp = self.cp
        n, c, h, w = x.shape
        windows = x.reshape(n, c, h // 2, 2, w // 2, 2).transpose(0, 1, 2, 4, 3, 5)
        windows = windows.reshape(n, c, h // 2, w // 2, 4)
        choices = cp.argmax(self.ordered(windows), axis=-1)[..., None]
        return cp.take_along_axis(windows, choices, axis=-1)[..., 0], choices

    def unpool(self, delta, choices):
        n, c, h, w = delta.shape
        windows = self.cp.zeros((n, c, h, w, 4), dtype=delta.dtype)
        flat = windows.reshape(-1, 4)
        flat[self.cp.arange(len(flat)), choices.ravel()] = delta.ravel()
        return windows.reshape(n, c, h, w, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, 2 * h, 2 * w)

    def forward(self, images, training):
        x = self.pixels[images]
        tape = []
        for layer in range(5):
            weight, bias = self.weights[2 * layer:2 * layer + 2]
            if layer < 3:
                columns, height, width = self.columns(x, padding=2 if layer == 0 else 0)
                result = self.dot(columns, weight.reshape(len(weight), -1), bias)
                result = self.nchw(result, len(images), height, width)
            else:
                columns = x.reshape(len(images), -1)
                result = self.dot(columns, weight, bias)
            choices = None
            if layer < 2:
                result, choices = self.pool(result)
            x = self.relu(result) if layer < 4 else result
            if training:
                tape.append((columns, x, choices))
        return x, tape

    def loss_step(self, logits, labels, training):
        cp = self.cp
        rows = cp.arange(len(labels))
        if self.core is None:
            centered = logits - logits.max(axis=1, keepdims=True)
            numerators = cp.exp(centered)
            denominator = numerators.sum(axis=1, keepdims=True)
            loss = cp.log(denominator[:, 0]) - centered[rows, labels]
            if not training:
                return loss.sum(dtype=cp.float64), None
            delta = numerators / denominator
            delta[rows, labels] -= 1
            return loss.sum(dtype=cp.float64), delta

        fmt = self.loss
        x = self.core.decode(logits)
        if fmt is not self.core:
            x = fmt.quantize(x)
        centered = fmt.quantize(x - x.max(axis=1, keepdims=True))
        exp_codes = fmt.encode(cp.maximum(cp.exp(centered), fmt.values[1]))
        numerators = fmt.decode(exp_codes)
        if self.quire:
            # Each exp code is at most 1 and on a 2**(-scale) lattice.
            denominator = fmt.quantize(numerators.sum(axis=1, keepdims=True))
        else:
            denominator = fmt.decode(fmt.sum_rows(exp_codes, quire=False))[:, None]
        loss = -fmt.quantize(centered[rows, labels] - fmt.quantize(cp.log(denominator[:, 0])))
        if not training:
            return loss.sum(), None
        delta = fmt.quantize(numerators / denominator)
        target = (numerators[rows, labels] - denominator[:, 0]) * fmt.quantize(1 / denominator[:, 0])
        delta[rows, labels] = fmt.quantize(target)
        return loss.sum(), self.core.encode(delta)

    def backward(self, delta, tape):
        cp = self.cp
        gradients = []
        for layer in reversed(range(5)):
            columns, activation, choices = tape[layer]
            if layer != 4:
                delta = cp.where(activation != 0, delta.reshape(activation.shape), 0)
            if choices is not None:
                delta = self.unpool(delta, choices)
            w = self.weights[2 * layer]
            if layer < 3:
                dy = delta.transpose(0, 2, 3, 1).reshape(-1, w.shape[0])
                sample_bias = self.sum_rows(delta.reshape(len(delta) * w.shape[0], -1)).reshape(len(delta), -1)
            else:
                dy, sample_bias = delta, delta
            dw = self.dot(dy.T, columns.T).reshape(w.shape)
            db = self.sum_rows(sample_bias.T)
            gradients[0:0] = [self.core.decode(dw), self.core.decode(db)] if self.core else [dw, db]
            if layer > 2:
                delta = self.dot(dy, w.T)
            elif layer == 2:
                delta = self.dot(dy, w.reshape(len(w), -1).T).reshape(len(delta), 16, 5, 5)
            elif layer == 1:
                padded, height, width = self.columns(delta, padding=4)
                rotated = w.transpose(1, 0, 2, 3)[:, :, ::-1, ::-1]
                delta = self.nchw(self.dot(padded, rotated.reshape(len(rotated), -1)), len(delta), height, width)
        return gradients

    def update(self, gradients, reducer, batch, lr):
        cp = self.cp
        packet = cp.concatenate([g.ravel() for g in gradients])
        reducer(packet)
        if self.optimizer is None:
            self.velocity *= 0.5
            self.velocity += packet / batch
            self.master -= lr * self.velocity
        else:
            core = self.core
            summed = core.quantize(packet)
            average = core.quantize(summed / core.quantize(batch))
            fmt = self.optimizer
            self.velocity = fmt.encode(fmt.decode(self.velocity) * 0.5 + fmt.quantize(average))
            self.master = fmt.encode(fmt.decode(self.master) - fmt.quantize(lr) * fmt.decode(self.velocity))
        self.refresh()
