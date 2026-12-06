"""CIFAR ResNet-18 with explicit scaled-Posit forward, backward and momentum SGD."""

from dataclasses import dataclass
from math import isqrt, prod

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from posit_codec import multiply_integer
from scaled_posit import (
    Domain, Tensor, add, axpy, cast, codec, div, dot, linear_combination, literal,
    mul, ratio, reduce_sum, reduce_times, scaled_encode, sqrt, sub,
)


@dataclass
class Field:
    value: Tensor
    bn: bool
    role: str
    grad: Tensor | None = None


INIT_POWER = -30


def initialization_chunks(rng, shape, fan, normal):
    """Shared dyadic source for the FP32 and Posit initialization."""
    bits = -INIT_POWER // 2
    factor = isqrt(((2 if normal else 1) << (2 * bits)) // fan)
    total = prod(shape)
    for start in range(0, total, 262_144):
        stop = min(total, start + 262_144)
        size = stop - start
        if normal:
            uniform = rng.integers(0, 1 << bits, (12, size), dtype=np.int32)
            sample = uniform.sum(axis=0) - 6 * ((1 << bits) - 1)
        else:
            sample = rng.integers(-(1 << bits), 1 << bits, size, dtype=np.int64)
        yield slice(start, stop), sample * factor


def patches(codes, kernel, stride):
    pad = kernel // 2
    if pad:
        codes = np.pad(codes, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
    windows = sliding_window_view(codes, (kernel, kernel), axis=(1, 2))[:, ::stride, ::stride]
    return windows.transpose(0, 1, 2, 4, 5, 3)


def conv_dot(domain, x, weight, stride):
    codes = weight.codes
    kernels = codes.reshape(codes.shape[0], -1)
    windows = patches(x.codes, codes.shape[1], stride)
    columns = x.with_codes(windows.reshape(-1, kernels.shape[1]))
    result = dot(domain, columns, weight.with_codes(kernels.T))
    return result.with_codes(result.codes.reshape(*windows.shape[:3], kernels.shape[0]))


def strided_input_gradient(domain, dy, kernel, shape, stride):
    """Compute transposed convolution by selecting only nonzero spatial phases."""
    expanded = np.zeros((*shape[:3], dy.codes.shape[-1]), dtype=dy.codes.dtype)
    expanded[:, ::stride, ::stride] = dy.codes
    size = kernel.codes.shape[1]
    windows = patches(expanded, size, 1)
    result = np.zeros(shape, dtype=codec(domain.name).dtype)
    for row in range(stride):
        ry = (size // 2 - row) % stride
        for col in range(stride):
            rx = (size // 2 - col) % stride
            if ry >= size or rx >= size:
                continue
            phase = windows[:, row::stride, col::stride, ry::stride, rx::stride, :]
            kernels = kernel.codes[:, ry::stride, rx::stride, :].reshape(shape[-1], -1)
            columns = dy.with_codes(phase.reshape(-1, kernels.shape[1]))
            encoded = dot(domain, columns, kernel.with_codes(kernels.T))
            result[:, row::stride, col::stride] = encoded.codes.reshape(*phase.shape[:3], shape[-1])
    return Tensor(result, domain)


def relu(x):
    return x.with_codes(np.maximum(x.codes, 0))


def mask_grad(x, mask):
    return x.with_codes(np.where(mask, x.codes, 0))


class Conv:
    def __init__(self, model, name, inputs, outputs, kernel, stride):
        self.model, self.name, self.stride = model, name, stride
        self.weight = model.weight(name + ".weight", (outputs, kernel, kernel, inputs),
                                   kernel * kernel * outputs, normal=True)

    def forward(self, x, training):
        op, name = self.model.precision.apply, self.name
        x = op("A", name + ".input", cast, x)
        if training:
            self.input = x
        return op("A", name + ".output", conv_dot, x, self.weight.value, self.stride)

    def backward(self, dy, need_input=True):
        op, name, x, weight = self.model.precision.apply, self.name, self.input, self.weight.value
        del self.input
        dy = op("E", name + ".output", cast, dy)
        flat = dy.codes.reshape(-1, dy.codes.shape[-1])
        columns = patches(x.codes, weight.codes.shape[1], self.stride).reshape(len(flat), -1)
        grad = op("G", name + ".weight", dot, dy.with_codes(flat.T), x.with_codes(columns))
        self.weight.grad = grad.with_codes(grad.codes.reshape(weight.codes.shape))
        if not need_input:
            return None
        kernel = weight.with_codes(weight.codes[:, ::-1, ::-1, :].transpose(3, 1, 2, 0))
        if self.stride != 1 and self.model.precision.trace is None:
            return op("E", name + ".input", strided_input_gradient, dy, kernel, x.codes.shape, self.stride)
        if self.stride != 1:
            expanded = np.zeros((*x.codes.shape[:3], dy.codes.shape[-1]), dtype=dy.codes.dtype)
            expanded[:, ::self.stride, ::self.stride] = dy.codes
            dy = dy.with_codes(expanded)
        return op("E", name + ".input", conv_dot, dy, kernel, 1)


class BatchNorm:
    axes = (0, 1, 2)

    def __init__(self, model, name, width):
        self.model, self.name = model, name
        self.weight = model.field(name + ".weight", "W", width, 1, bn=True)
        self.bias = model.field(name + ".bias", "W", width, 0, bn=True)
        self.mean = model.field(name + ".running_mean", "B", width, 0, bn=True)
        self.variance = model.field(name + ".running_var", "B", width, 1, bn=True)
        self.eps, self.one = literal("0.00001"), literal(1)
        self.momentum, self.retain = literal("0.1"), literal("0.9")

    def op(self, role, suffix, operation, *args, **kwargs):
        return self.model.precision.apply(role, self.name + "." + suffix, operation, *args, bn=True, **kwargs)

    def forward(self, x, training):
        op = self.op
        x = op("A", "input", cast, x)
        if training:
            mean = op("A", "batch_mean", reduce_sum, x, self.axes, mean=True)
            centered = op("A", "centered", sub, x, mean)
            variance = op("A", "batch_var", reduce_times, centered, centered, self.axes, mean=True)
            count = x.codes.size // x.codes.shape[-1]
            unbiased = op("A", "unbiased", scaled_encode, multiply_integer(variance.units, count),
                          variance.power, max(1, count - 1))
            self.mean.value = op("B", "running_mean", linear_combination, self.mean.value,
                                 self.retain, mean, self.momentum)
            self.variance.value = op("B", "running_var", linear_combination, self.variance.value,
                                     self.retain, unbiased, self.momentum)
        else:
            centered = op("A", "centered", sub, x, self.mean.value)
            variance = self.variance.value
        stable = add(Domain("P16a"), variance, self.eps)
        deviation = sqrt(Domain("P16a"), stable)
        inverse = op("A", "inverse_std", div, self.one, deviation)
        norm = op("A", "normalized", mul, centered, inverse)
        if training:
            self.normalized, self.inverse = norm, inverse
        return op("A", "output", axpy, self.bias.value, self.weight.value, norm)

    def backward(self, dy):
        op, norm = self.op, self.normalized
        dy = op("E", "output", cast, dy)
        self.bias.grad = op("G", "bias", reduce_sum, dy, self.axes)
        self.weight.grad = op("G", "weight", reduce_times, dy, norm, self.axes)
        mean = op("E", "mean", reduce_sum, dy, self.axes, mean=True)
        product = op("E", "projected_mean", reduce_times, dy, norm, self.axes, mean=True)
        centered = op("E", "centered", sub, dy, mean)
        projected = op("E", "projected", axpy, centered, norm, product, subtract=True)
        weighted = op("E", "weighted", mul, projected, self.weight.value)
        return op("E", "input", mul, weighted, self.inverse)


class Block:
    def __init__(self, model, name, inputs, outputs, stride):
        self.model, self.name = model, name
        self.conv1 = Conv(model, name + ".conv1", inputs, outputs, 3, stride)
        self.bn1 = BatchNorm(model, name + ".bn1", outputs)
        self.conv2 = Conv(model, name + ".conv2", outputs, outputs, 3, 1)
        self.bn2 = BatchNorm(model, name + ".bn2", outputs)
        self.proj = Conv(model, name + ".proj", inputs, outputs, 1, stride) if stride != 1 else None
        self.proj_bn = BatchNorm(model, name + ".proj_bn", outputs) if self.proj else None

    def forward(self, x, training):
        skip = self.proj_bn.forward(self.proj.forward(x, training), training) if self.proj else x
        hidden = self.bn1.forward(self.conv1.forward(x, training), training)
        value = self.bn2.forward(self.conv2.forward(relu(hidden), training), training)
        out = self.model.precision.apply("A", self.name + ".add", add, value, skip)
        if training:
            self.first_mask, self.out_mask = hidden.codes > 0, out.codes > 0
        return relu(out)

    def backward(self, dy):
        dy = mask_grad(dy, self.out_mask)
        residual = self.conv2.backward(self.bn2.backward(dy))
        residual = self.conv1.backward(self.bn1.backward(mask_grad(residual, self.first_mask)))
        skip = self.proj.backward(self.proj_bn.backward(dy)) if self.proj else dy
        return self.model.precision.apply("E", self.name + ".add", add, residual, skip)


class CifarResNet18:
    def __init__(self, precision, seed=17, width=64, initialize=True):
        self.precision, self.rng, self.initialize = precision, np.random.default_rng(seed), initialize
        self.parameters, self.buffers = {}, {}
        self.stem = Conv(self, "stem", 3, width, 3, 1)
        self.bn = BatchNorm(self, "bn", width)
        self.blocks = []
        inputs = width
        for stage, outputs in enumerate((width, width * 2, width * 4, width * 8)):
            for block in range(2):
                stride = 2 if stage and block == 0 else 1
                self.blocks.append(Block(self, f"blocks.{len(self.blocks)}", inputs, outputs, stride))
                inputs = outputs
        self.head = self.weight("head.weight", (10, inputs), inputs)
        self.bias = self.weight("head.bias", (10,), inputs)

    def weight(self, name, shape, fan, normal=False):
        domain = self.precision.domain("W", name)
        value = np.zeros(shape, dtype=codec(domain.name).dtype)
        if self.initialize:
            for region, numerator in initialization_chunks(self.rng, shape, fan, normal):
                value.reshape(-1)[region] = scaled_encode(domain, numerator, INIT_POWER).codes
        parameter = self.parameters[name] = Field(Tensor(value, domain), False, "W")
        return parameter

    def field(self, name, role, size, value, bn):
        domain = self.precision.domain(role, name, bn)
        code = literal(value, domain).codes[()]
        field = Field(Tensor(np.full(size, code, dtype=codec(domain.name).dtype), domain), bn, role)
        fields = self.parameters if role == "W" else self.buffers
        fields[name] = field
        return field

    def fields(self):
        return self.parameters | self.buffers

    def forward(self, x, training=False):
        if x.codes.ndim != 4 or x.codes.shape[-1] != 3:
            raise ValueError("ResNet-18 expects NHWC RGB inputs.")
        value = self.bn.forward(self.stem.forward(x, training), training)
        if training:
            self.stem_mask = value.codes > 0
        value = relu(value)
        for block in self.blocks:
            value = block.forward(value, training)
        op = self.precision.apply
        pooled = op("A", "head.pool", reduce_sum, value, (1, 2), mean=True)
        if training:
            self.pooled, self.pool_shape = pooled, value.codes.shape
        head = op("A", "head.dot", dot, pooled, self.head.value.with_codes(self.head.value.codes.T))
        return op("A", "head.logits", add, head, self.bias.value)

    def backward(self, dy):
        op = self.precision.apply
        self.head.grad = op("G", "head.weight", dot, dy.with_codes(dy.codes.T), self.pooled)
        self.bias.grad = op("G", "head.bias", reduce_sum, dy, (0,))
        value = op("E", "head.pool", dot, dy, self.head.value)
        value = op("E", "pool.backward", ratio, value, self.pool_shape[1] * self.pool_shape[2])
        value = value.with_codes(np.broadcast_to(value.codes[:, None, None, :], self.pool_shape))
        for block in reversed(self.blocks):
            value = block.backward(value)
        self.stem.backward(self.bn.backward(mask_grad(value, self.stem_mask)), need_input=False)


class PositSGD:
    def __init__(self, model, momentum="0.9", decay="0"):
        self.model = model
        self.momentum, self.decay = literal(momentum), literal(decay)
        self.velocity = {}

    def step(self, learning_rate):
        precision = self.model.precision
        op = precision.apply
        for name, field in self.model.parameters.items():
            grad = field.grad
            if self.decay.codes[()] != 0:
                grad = op("G", name, axpy, grad, self.decay, field.value, bn=field.bn)
            if name in self.velocity:
                velocity = op("M", name, axpy, grad, self.momentum, self.velocity[name], bn=field.bn)
            else:
                velocity = op("M", name, cast, grad, bn=field.bn)
            self.velocity[name] = velocity
            updated = op("W", name, axpy, field.value, learning_rate, velocity, subtract=True, bn=field.bn)
            if precision.trace is not None:
                precision.trace.update(name, field.value, updated, velocity)
            field.value = updated
            field.grad = None
