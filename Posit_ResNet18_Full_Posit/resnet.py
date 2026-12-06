"""CIFAR-10 ResNet-18 with explicit forward and backward on Posit codes."""

from dataclasses import dataclass
from math import isqrt

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from posit import multiply_integer


@dataclass
class Parameter:
    value: np.ndarray
    grad: np.ndarray | None = None


def patches(x, kernel, stride):
    pad = kernel // 2
    if pad:
        x = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
    windows = sliding_window_view(x, (kernel, kernel), axis=(1, 2))[:, ::stride, ::stride]
    return windows.transpose(0, 1, 2, 4, 5, 3)


def convolution(p, x, weight, stride):
    view = patches(x, weight.shape[1], stride)
    flat_weight = weight.reshape(weight.shape[0], -1)
    return p.matmul(view.reshape(-1, flat_weight.shape[1]), flat_weight.T).reshape(
        *view.shape[:3], weight.shape[0]
    )


class Conv:
    def __init__(self, model, name, inputs, outputs, kernel, stride):
        self.p, self.stride = model.p, stride
        self.weight = model.weight(name + ".weight", (outputs, kernel, kernel, inputs),
                                   kernel * kernel * outputs, normal=True)

    def forward(self, x, training):
        if training:
            self.input = x
        return convolution(self.p, x, self.weight.value, self.stride)

    def backward(self, dy, need_input=True):
        p, x, w = self.p, self.input, self.weight.value
        del self.input
        flat_dy = dy.reshape(-1, dy.shape[-1])
        columns = patches(x, w.shape[1], self.stride).reshape(len(flat_dy), -1)
        self.weight.grad = p.matmul(flat_dy.T, columns).reshape(w.shape)
        if need_input:
            if self.stride != 1:
                expanded = np.zeros((*x.shape[:3], dy.shape[-1]), dtype=p.dtype)
                expanded[:, ::self.stride, ::self.stride] = dy
                dy = expanded
            kernel = w[:, ::-1, ::-1, :].transpose(3, 1, 2, 0)
            return convolution(p, dy, kernel, stride=1)


class BatchNorm:
    axes = (0, 1, 2)

    def __init__(self, model, name, width):
        p = self.p = model.p
        self.weight = model.constant(name + ".weight", width, p.one)
        self.bias = model.constant(name + ".bias", width, 0)
        self.mean = model.buffer(name + ".running_mean", width, 0)
        self.variance = model.buffer(name + ".running_var", width, p.one)
        self.eps = max(1, p.literal("0.00001"))
        self.momentum = p.literal("0.1")
        self.retain = p.sub(p.one, self.momentum)

    def forward(self, x, training):
        p = self.p
        if training:
            mean = p.reduce(x, self.axes, mean=True)
            centered = p.sub(x, mean)
            variance = p.reduce_product(centered, centered, self.axes, mean=True)
            count = x.size // x.shape[-1]
            unbiased = p.round_units(multiply_integer(p.values(variance), count), max(1, count - 1))
            self.mean[:] = p.add(p.mul(self.retain, self.mean), p.mul(self.momentum, mean))
            self.variance[:] = p.add(p.mul(self.retain, self.variance), p.mul(self.momentum, unbiased))
        else:
            centered = p.sub(x, self.mean)
            variance = self.variance
        inverse = p.div(p.one, p.sqrt(p.add(variance, self.eps)))
        normalized = p.mul(centered, inverse)
        if training:
            self.normalized, self.inverse = normalized, inverse
        return p.add(p.mul(normalized, self.weight.value), self.bias.value)

    def backward(self, dy):
        p, norm = self.p, self.normalized
        self.bias.grad = p.reduce(dy, self.axes)
        self.weight.grad = p.reduce_product(dy, norm, self.axes)
        centered = p.sub(dy, p.reduce(dy, self.axes, mean=True))
        projected = p.mul(norm, p.reduce_product(dy, norm, self.axes, mean=True))
        return p.mul(p.mul(p.sub(centered, projected), self.weight.value), self.inverse)


class Block:
    def __init__(self, model, key, inputs, outputs, stride):
        self.p = model.p
        self.conv1 = Conv(model, key + ".conv1", inputs, outputs, 3, stride)
        self.bn1 = BatchNorm(model, key + ".bn1", outputs)
        self.conv2 = Conv(model, key + ".conv2", outputs, outputs, 3, 1)
        self.bn2 = BatchNorm(model, key + ".bn2", outputs)
        self.proj = Conv(model, key + ".proj", inputs, outputs, 1, stride) if stride != 1 else None
        self.proj_bn = BatchNorm(model, key + ".proj_bn", outputs) if self.proj else None

    def forward(self, x, training):
        skip = self.proj_bn.forward(self.proj.forward(x, training), training) if self.proj else x
        hidden = self.bn1.forward(self.conv1.forward(x, training), training)
        residual = self.bn2.forward(self.conv2.forward(np.maximum(hidden, 0), training), training)
        output = self.p.add(residual, skip)
        if training:
            self.first_mask, self.output_mask = hidden > 0, output > 0
        return np.maximum(output, 0)

    def backward(self, dy):
        dy = np.where(self.output_mask, dy, 0)
        residual = self.conv2.backward(self.bn2.backward(dy))
        residual = self.conv1.backward(self.bn1.backward(np.where(self.first_mask, residual, 0)))
        skip = self.proj.backward(self.proj_bn.backward(dy)) if self.proj else dy
        return self.p.add(residual, skip)


class ResNet18:
    def __init__(self, p, seed=17, initialize=True):
        self.p, self.rng, self.initialize = p, np.random.default_rng(seed), initialize
        self.parameters, self.buffers = {}, {}
        self.stem = Conv(self, "stem", 3, 64, 3, 1)
        self.bn = BatchNorm(self, "bn", 64)
        self.blocks = []
        inputs = 64
        for stage, outputs in enumerate((64, 128, 256, 512)):
            for block in range(2):
                stride = 2 if stage > 0 and block == 0 else 1
                self.blocks.append(Block(self, f"blocks.{len(self.blocks)}", inputs, outputs, stride))
                inputs = outputs
        self.head = self.weight("head.weight", (10, inputs), inputs)
        self.bias = self.weight("head.bias", (10,), inputs)

    def weight(self, name, shape, fan, normal=False):
        p = self.p
        value = np.zeros(shape, dtype=p.dtype)
        if self.initialize:
            # Integer approximation to normal / uniform initialization in the original architecture.
            bits = 15
            factor = isqrt(((2 if normal else 1) << (2 * bits)) // fan)
            for start in range(0, value.size, 262_144):
                chunk = value.reshape(-1)[start:start + 262_144]
                if normal:
                    samples = self.rng.integers(0, 1 << bits, size=(12, len(chunk)), dtype=np.int32)
                    random = samples.sum(axis=0) - 6 * ((1 << bits) - 1)
                else:
                    random = self.rng.integers(-(1 << bits), 1 << bits, size=len(chunk), dtype=np.int64)
                chunk[:] = p.quantize(random * factor, 1 << (2 * bits))
        parameter = self.parameters[name] = Parameter(value)
        return parameter

    def constant(self, name, size, code):
        parameter = self.parameters[name] = Parameter(np.full(size, code, dtype=self.p.dtype))
        return parameter

    def buffer(self, name, size, code):
        self.buffers[name] = np.full(size, code, dtype=self.p.dtype)
        return self.buffers[name]

    def arrays(self):
        return {**{name: param.value for name, param in self.parameters.items()}, **self.buffers}

    def load_arrays(self, arrays):
        expected = self.arrays()
        if set(arrays) != set(expected):
            raise ValueError("Checkpoint parameter names do not match CIFAR-10 ResNet-18.")
        for name, value in expected.items():
            source = arrays[name]
            if (source.shape != value.shape or source.dtype != self.p.dtype
                    or source.min() < -self.p.top or source.max() > self.p.top):
                raise ValueError(f"Invalid Posit weights: {name}")
            value[:] = source

    def forward(self, x, training=False):
        if x.dtype != self.p.dtype or x.ndim != 4 or x.shape[-1] != 3:
            raise ValueError("Expected NHWC RGB inputs containing codes of the selected Posit format.")
        value = self.bn.forward(self.stem.forward(x, training), training)
        if training:
            self.stem_mask = value > 0
        value = np.maximum(value, 0)
        for block in self.blocks:
            value = block.forward(value, training)
        pooled = self.p.reduce(value, (1, 2), mean=True)
        if training:
            self.pooled, self.pool_shape = pooled, value.shape
        return self.p.add(self.p.matmul(pooled, self.head.value.T), self.bias.value)

    def backward(self, dy):
        p = self.p
        self.head.grad = p.matmul(dy.T, self.pooled)
        self.bias.grad = p.reduce(dy, (0,))
        value = p.matmul(dy, self.head.value)
        value = p.divide_by_count(value, self.pool_shape[1] * self.pool_shape[2])
        value = np.broadcast_to(value[:, None, None, :], self.pool_shape)
        for block in reversed(self.blocks):
            value = block.backward(value)
        self.stem.backward(self.bn.backward(np.where(self.stem_mask, value, 0)), need_input=False)


def cross_entropy(p, logits, labels, gradient=False):
    # Stable softmax and cross-entropy with rounded Posit at each stage.
    shifted = p.sub(logits, logits.max(axis=1, keepdims=True))
    exp = p.special(shifted, "exp")
    exp_units = p.values(exp)
    total, _ = p.sum_units(exp_units, (1,))
    rows = np.arange(len(labels))
    losses = p.sub(p.special_units(total, "log"), shifted[rows, labels])
    if gradient:
        dy = p.round_units(multiply_integer(exp_units, p.one_unit), total[:, None])
        dy[rows, labels] = p.sub(dy[rows, labels], p.one)
        return p.reduce(losses, (0,), mean=True), p.divide_by_count(dy, len(labels))
    return losses


class SGD:
    def __init__(self, model, momentum="0.9", decay="0.0005"):
        self.model = model
        self.momentum, self.decay = model.p.literal(momentum), model.p.literal(decay)
        self.velocity = {}

    def step(self, learning_rate):
        p = self.model.p
        for name, param in self.model.parameters.items():
            grad = p.add(param.grad, p.mul(self.decay, param.value)) if self.decay else param.grad
            if name in self.velocity:
                grad = p.add(p.mul(self.momentum, self.velocity[name]), grad)
            self.velocity[name] = grad
            param.value[:] = p.sub(param.value, p.mul(learning_rate, grad))
            param.grad = None
