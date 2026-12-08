"""Trace upstream Causilo 1.5's core forward: submodule calls in order with shapes.

Run from `thirdparty_dev/causilo/code/` with the upstream venv:
    HF_HUB_OFFLINE=1 .venv/bin/python ../scripts/core_trace.py {classifier,regressor}
"""

import sys
from collections import Counter
from pathlib import Path

import torch

from causilo.model_selection import read_local_checkpoint
from causilo.v1_5.checkpoints import load_checkpoint
from causilo.v1_5.execution.runner import ModelRunner

TASKS = {"classifier": "classification", "regressor": "regression"}
folder = sys.argv[1]
weights = Path(__file__).resolve().parents[1] / "weights" / folder
model = load_checkpoint(read_local_checkpoint(weights), TASKS[folder]).eval()

# E members, C context rows, Q query rows, F features: all distinct.
E, C, Q, F = 2, 7, 3, 5
x = (torch.arange(E * (C + Q) * F) * 0.37).sin().reshape(E, C + Q, F)
x[0, 1, 2] = float("nan")
y = (torch.arange(E * C) % 3).float().reshape(E, C) if model.config.max_classes else (torch.arange(E * C) * 0.5).cos().reshape(E, C)


def shape(value):
    if isinstance(value, torch.Tensor):
        return tuple(value.shape)
    if isinstance(value, (tuple, list)):
        return [shape(item) for item in value]
    if hasattr(value, "key") and hasattr(value, "value"):
        return f"KV{tuple(value.key.shape)}"
    return type(value).__name__


def canonical(name):
    """Collapse repeated layer indices so each distinct submodule is listed once."""
    parts = name.split(".")
    return ".".join(
        "N" if part.isdigit() and index and parts[index - 1] == "layers" else part
        for index, part in enumerate(parts)
    )


calls, seen = [], Counter()
names = {module: name for name, module in model.named_modules()}


def hook(module, args, kwargs, output):
    name = names[module]
    key = canonical(name)
    seen[key] += 1
    if seen[key] == 1:
        kwargs = {k: shape(v) for k, v in kwargs.items() if isinstance(v, torch.Tensor) or v is None or isinstance(v, int)}
        calls.append((key, type(module).__name__, [shape(a) for a in args], kwargs, shape(output)))


for module in model.modules():
    if module is not model:
        module.register_forward_hook(hook, with_kwargs=True)

with torch.inference_mode():
    out = ModelRunner(model, torch.device("cpu")).predict(x, y, num_classes=3 if model.config.max_classes else 0)

print(f"# {folder}: config {model.config}, input x {tuple(x.shape)}, y {tuple(y.shape)}, output {tuple(out.shape)}")
print("\n## Calls in execution order (first call of each submodule; N = any layer index; count = calls)")
for key, kind, args, kwargs, output in calls:
    print(f"{key} [{kind}] x{seen[key]}: in {args} {kwargs or ''} -> {output}")

print("\n## Parameters (N = any layer index; count = repeats)")
params = Counter()
first = {}
for name, value in model.state_dict().items():
    key = canonical(name)
    params[key] += 1
    first.setdefault(key, (tuple(value.shape), value.dtype))
for key, (size, dtype) in first.items():
    print(f"{key}: {size} {str(dtype).removeprefix('torch.')} x{params[key]}")
print(f"\ntotal parameters: {sum(v.numel() for v in model.state_dict().values()):,}")
