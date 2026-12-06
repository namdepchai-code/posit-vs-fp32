import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn
from torch.nn import functional as F

from fashion_data import normalize


class FloatLeNet(nn.Module):
    """LeNet-5 variant in the authors' Fashion-MNIST example."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.conv3 = nn.Conv2d(16, 120, 5)
        self.fc1 = nn.Linear(120, 84)
        self.fc2 = nn.Linear(84, 10)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2(x), 2))
        x = F.relu(self.conv3(x)).flatten(1)
        return self.fc2(F.relu(self.fc1(x)))


def conv_columns(x, padding):
    if padding:
        x = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    windows = sliding_window_view(x, (5, 5), axis=(2, 3))
    batch, channels, height, width, _, _ = windows.shape
    return windows.transpose(0, 2, 3, 1, 4, 5).copy().reshape(
        batch * height * width, channels * 25,
    ), height, width


def nchw(matrix, batch, height, width):
    return matrix.reshape(batch, height, width, -1).transpose(0, 3, 1, 2)


def pool(x, sign_bit):
    batch, channels, height, width = x.shape
    windows = x.reshape(batch, channels, height // 2, 2, width // 2, 2)
    windows = windows.transpose(0, 1, 2, 4, 3, 5).reshape(
        batch, channels, height // 2, width // 2, 4,
    )
    choices = np.argmax(np.bitwise_xor(windows, sign_bit), axis=-1, keepdims=True)
    return np.take_along_axis(windows, choices, axis=-1)[..., 0], choices.astype(np.uint8)


def unpool(delta, choices):
    batch, channels, height, width = delta.shape
    windows = np.zeros((batch, channels, height, width, 4), dtype=np.uint16)
    np.put_along_axis(windows, choices, delta[..., None], axis=-1)
    return windows.reshape(batch, channels, height, width, 2, 2).transpose(
        0, 1, 2, 4, 3, 5,
    ).reshape(batch, channels, height * 2, width * 2)


class PositLeNet:
    def __init__(self, initial, experiment, threads):
        from posit_backend import Posit

        self.core = Posit(experiment.core, threads, lookup=not experiment.quire)
        self.optimizer = self.core if experiment.optimizer == experiment.core else Posit(
            experiment.optimizer, threads,
        )
        if experiment.loss == experiment.optimizer:
            self.loss = self.optimizer
        else:
            self.loss = self.core if experiment.loss == experiment.core else Posit(
                experiment.loss, threads,
            )
        self.quire = experiment.quire
        self.sign_bit = 1 << (self.core.bits - 1)
        self.pixels = self.core.encode(normalize(np.arange(256, dtype=np.uint8)))
        parameters = [tensor.numpy() for tensor in initial.state_dict().values()]
        self.master = [self.optimizer.encode(parameter) for parameter in parameters]
        self.velocity = [np.zeros_like(code) for code in self.master]
        self.refresh_weights()

    def refresh_weights(self):
        self.weights = self.master if self.optimizer is self.core else [
            self.core.encode(self.optimizer.decode(parameter)) for parameter in self.master
        ]

    def dot(self, left, right, bias=None):
        return self.core.dot(left, right, bias, quire=self.quire)

    def relu(self, x):
        return np.where(x < self.sign_bit, x, np.uint16(0))

    def forward(self, images, training):
        x = self.pixels[images]
        tape = []
        for layer in range(5):
            w, bias = self.weights[2 * layer:2 * layer + 2]
            if layer < 3:
                columns, height, width = conv_columns(x, padding=2 if layer == 0 else 0)
                result = self.dot(columns, w.reshape(len(w), -1), bias)
                result = nchw(result, len(images), height, width)
            else:
                columns = x.reshape(len(images), -1)
                result = self.dot(columns, w, bias)
            choices = None
            if layer < 2:
                result, choices = pool(result, self.sign_bit)
            x = self.relu(result) if layer < 4 else result
            if training:
                tape.append((columns, x, choices))
        return x, tape

    def loss_step(self, logits, labels, training):
        fmt = self.loss
        x = self.core.decode(logits)
        if fmt is not self.core:
            x = fmt.quantize(x)
        centered = fmt.quantize(x - x.max(axis=1, keepdims=True))
        exp_codes = fmt.encode(np.exp(centered))
        numerators = fmt.decode(exp_codes)
        denominator = fmt.decode(fmt.sum_rows(exp_codes, quire=self.quire))[:, None]
        row = np.arange(len(labels))
        per_sample = -fmt.quantize(centered[row, labels] - fmt.quantize(np.log(denominator[:, 0])))
        if not training:
            return per_sample, None
        delta = fmt.quantize(numerators / denominator)
        inverse = fmt.quantize(1.0 / denominator[:, 0])
        delta[row, labels] = fmt.quantize((numerators[row, labels] - denominator[:, 0]) * inverse)
        return per_sample, self.core.encode(delta)

    def backward(self, delta, tape):
        gradients = []
        for layer in reversed(range(5)):
            columns, activation, choices = tape[layer]
            if layer != 4:
                delta = np.where(activation != 0, delta.reshape(activation.shape), np.uint16(0))
            if choices is not None:
                delta = unpool(delta, choices)
            w = self.weights[2 * layer]
            if layer < 3:
                dy = delta.transpose(0, 2, 3, 1).reshape(-1, w.shape[0])
                spatial = delta.reshape(len(delta) * w.shape[0], -1)
                sample_bias = self.core.sum_rows(spatial, quire=self.quire).reshape(len(delta), -1)
            else:
                dy = delta
                sample_bias = dy
            dw = self.dot(dy.T, columns.T).reshape(w.shape)
            db = self.core.sum_rows(sample_bias.T, quire=self.quire)
            batch = float(self.core.quantize(len(delta)))
            gradients[0:0] = [self.core.quantize(self.core.decode(dw) / batch),
                              self.core.quantize(self.core.decode(db) / batch)]
            if layer > 2:
                delta = self.dot(dy, w.T)
            elif layer == 2:
                # A 1×1 output leaves one nonzero spatial term per channel.
                delta = self.dot(dy, w.reshape(len(w), -1).T).reshape(len(delta), 16, 5, 5)
            elif layer == 1:
                padded, height, width = conv_columns(delta, padding=4)
                rotated = w.transpose(1, 0, 2, 3)[:, :, ::-1, ::-1].copy()
                delta = nchw(self.dot(padded, rotated.reshape(len(rotated), -1)),
                             len(delta), height, width)
        return gradients

    def step(self, gradients, lr, momentum):
        for i, gradient in enumerate(gradients):
            code = self.optimizer.encode(gradient)
            self.velocity[i] = self.optimizer.affine(self.velocity[i], code, momentum)
            self.master[i] = self.optimizer.affine(self.velocity[i], self.master[i], -lr)
        self.refresh_weights()

    def run_batch(self, images, labels, lr=None, momentum=0.5):
        training = lr is not None
        logits, tape = self.forward(images, training)
        per_sample, delta = self.loss_step(logits, labels, training)
        prediction = np.argmax(np.bitwise_xor(logits, self.sign_bit), axis=1)
        if training:
            self.step(self.backward(delta, tape), lr, momentum)
        return float(per_sample.sum()), prediction
