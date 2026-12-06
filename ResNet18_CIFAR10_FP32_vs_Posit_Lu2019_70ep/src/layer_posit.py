"""Layer-boundary Posit simulation with FP32 arithmetic inside PyTorch operators."""

from collections.abc import MutableMapping
from functools import lru_cache

import numpy as np

from experiment import encode_fp32_state
from fp32_baseline import fp32_model, fp32_setup
from scaled_posit import as_fraction, codec


@lru_cache(maxsize=128)
def rounding_tables(domain):
    fmt = codec(domain.name)
    levels = np.ldexp(fmt.levels.astype(np.float64), domain.power).astype(np.float32)
    if not np.isfinite(levels).all() or levels[1] < np.finfo(np.float32).tiny:
        raise ValueError(f"Posit scale cannot be simulated with normal FP32 values: {domain}")
    thresholds = np.arange(255, dtype=np.int32) << 23
    start = np.searchsorted(levels, thresholds.view(np.float32), side="right") - 1
    end = np.searchsorted(levels, (thresholds + (1 << 23) - 1).view(np.float32), side="right") - 1
    bits = levels.view(np.int32)[start]
    widths = np.where(bits == thresholds, end - start + 1, 1)
    if np.any(widths & (widths - 1)):
        raise ArithmeticError(f"Posit exponent has an irregular fraction field: {domain}")
    masks = (widths.astype(np.int32) - 1) * ((1 << 23) // widths.astype(np.int32))
    return np.append(bits, bits[-1]), np.append(masks, 0).astype(np.int32)


class TorchRounding:
    def __init__(self, torch, device, policy):
        self.torch, self.device, self.policy = torch, device, policy
        self.tables = {}

    def quantize(self, value, role, key, bn=False):
        domain = self.policy.domain(role, key, bn)
        if domain not in self.tables:
            self.tables[domain] = tuple(self.torch.as_tensor(table, device=self.device) for table in rounding_tables(domain))
        base, mask = self.tables[domain]
        torch = self.torch
        raw = value.detach().view(torch.int32)
        exponent = (raw >> 23) & 255
        rounded = ((base[exponent] | (raw & mask[exponent])) | (raw & -(1 << 31))).view(torch.float32)
        rounded = torch.where(value.isfinite(), rounded, value)
        if self.policy.trace is not None:
            stride = max(1, (value.numel() + 4095) // 4096)
            sample = value.detach().reshape(-1)[::stride].cpu().numpy()
            self.policy.apply(role, key, encode_fp32_state, sample, bn=bn)
        return rounded


class TorchField:
    def __init__(self, tensor, domain, bn, role):
        self.tensor, self.domain, self.bn, self.role = tensor, domain, bn, role

    @property
    def value(self):
        array = self.tensor.detach().cpu().numpy()
        if array.ndim == 4:
            array = array.transpose(0, 2, 3, 1)
        return encode_fp32_state(self.domain, array)

    @value.setter
    def value(self, tensor):
        array = np.ldexp(tensor.units.astype(np.float32), tensor.power)
        if array.ndim == 4:
            array = array.transpose(0, 3, 1, 2)
        self.tensor.detach().copy_(self.tensor.new_tensor(array))


class LayerPositModel:
    def __init__(self, policy, seed, width, device="auto"):
        self.torch, self.device, self.device_label = fp32_setup(device, seed)
        torch = self.torch
        self.precision = policy
        self.rounding = rounding = TorchRounding(torch, self.device, policy)
        self.network = fp32_model(torch, width, seed, initialize=False).to(self.device)
        self.parameters = {}
        self.buffers = {}

        class Boundary(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value, activations, errors, bn):
                ctx.errors, ctx.bn = errors, bn
                return rounding.quantize(value, "A", activations, bn)

            @staticmethod
            def backward(ctx, gradient):
                return rounding.quantize(gradient, "E", ctx.errors, ctx.bn), None, None, None

        def add_boundaries(module, name, bn):
            input_key = "head.pool" if name == "head" else name + ".input"
            output_key = "head.logits" if name == "head" else name + ".output"
            error_key = "loss.logits" if name == "head" else output_key
            module.register_forward_pre_hook(lambda _, args: (Boundary.apply(args[0], input_key, input_key, bn),))
            module.register_forward_hook(lambda _, args, value: Boundary.apply(value, output_key, error_key, bn))

        for name, layer in self.network.named_modules():
            bn = isinstance(layer, torch.nn.BatchNorm2d)
            if isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear)) or bn:
                add_boundaries(layer, name, bn)
                for key, value in layer.named_parameters(recurse=False):
                    key = name + "." + key
                    self.parameters[key] = TorchField(value, policy.domain("W", key, bn), bn, "W")
            if bn:
                for state in ("running_mean", "running_var"):
                    key = name + "." + state
                    self.buffers[key] = TorchField(getattr(layer, state), policy.domain("B", key, True), True, "B")

    def fields(self):
        return self.parameters | self.buffers

    def synchronize(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def cuda_peak(self, reset=False):
        if self.device.type != "cuda":
            return None
        if reset:
            self.torch.cuda.reset_peak_memory_stats(self.device)
        return self.torch.cuda.max_memory_allocated(self.device)

    def forward_torch(self, value, training=False):
        self.network.train(training)
        with self.torch.set_grad_enabled(training):
            return self.network(value)

    def forward(self, value, training=False):
        array = np.ldexp(value.units.astype(np.float32), value.power).transpose(0, 3, 1, 2)
        self.logits = self.forward_torch(self.torch.from_numpy(array).to(self.device), training)
        return encode_fp32_state(self.precision.domain("A", "head.logits"), self.logits.detach().cpu().numpy())

    def loss(self, labels, gradient=False):
        torch = self.torch
        y = torch.as_tensor(labels, device=self.device)
        native = self.logits.detach()
        losses = torch.nn.functional.cross_entropy(native, y, reduction="none")
        measured = losses.cpu().numpy()
        if not gradient:
            return measured
        errors = native.softmax(dim=1)
        errors[torch.arange(len(y), device=self.device), y] -= 1
        return measured, errors / len(y)

    def backward(self, gradient):
        self.logits.backward(gradient)
        self.logits = None


class MomentumState(MutableMapping):
    def __init__(self, model):
        self.model = model
        self.buffers = {}

    def __getitem__(self, key):
        field = self.model.parameters[key]
        domain = self.model.precision.domain("M", key, field.bn)
        return TorchField(self.buffers[key], domain, field.bn, "M").value

    def __setitem__(self, key, value):
        field = self.model.parameters[key]
        target = self.model.torch.empty_like(field.tensor)
        TorchField(target, value.domain, field.bn, "M").value = value
        self.buffers[key] = target

    def __delitem__(self, key):
        del self.buffers[key]

    def __iter__(self):
        return iter(self.buffers)

    def __len__(self):
        return len(self.buffers)

    def clear(self):
        self.buffers.clear()


class LayerPositSGD:
    def __init__(self, model, options):
        self.model = model
        self.momentum, self.decay = float(options.momentum), float(options.decay)
        self.velocity = MomentumState(model)

    def step(self, rate):
        lr = float(as_fraction(rate))
        quantize = self.model.rounding.quantize
        trace = self.model.precision.trace
        for key, field in self.model.parameters.items():
            parameter, bn = field.tensor, field.bn
            gradient = quantize(parameter.grad, "G", key, bn)
            direction = gradient.add(parameter.detach(), alpha=self.decay)
            previous = self.velocity.buffers.get(key)
            if previous is not None:
                direction = direction.add(previous, alpha=self.momentum)
            direction = quantize(direction, "M", key, bn)
            self.velocity.buffers[key] = direction
            before = field.value if trace is not None else None
            parameter.detach().copy_(quantize(parameter.detach().add(direction, alpha=-lr), "W", key, bn))
            parameter.grad = None
            if trace is not None:
                trace.update(key, before, field.value, self.velocity[key])
        for key, field in self.model.buffers.items():
            field.tensor.copy_(quantize(field.tensor, "B", key, True))
