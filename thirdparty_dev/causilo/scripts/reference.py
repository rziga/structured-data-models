"""Helpers for the per-module parity references (plan step 5).

Weights and inputs follow one formula, repeated in the SDM tests:
`(arange(n) * 0.37 + offset).sin().reshape(shape) * scale`.
"""

import math

import torch


def distinct_values(*shape: int, offset: float, scale: float = 1.0) -> torch.Tensor:
    values = torch.arange(math.prod(shape), dtype=torch.float32) * 0.37 + offset
    return values.sin().reshape(shape) * scale


def fill_parameters(module: torch.nn.Module, spec: dict[str, tuple[float, float]]) -> None:
    """Set every parameter from `{name: (offset, scale)}`; all must be listed."""
    params = dict(module.named_parameters())
    assert params.keys() == spec.keys(), sorted(params.keys() ^ spec.keys())
    with torch.no_grad():
        for name, (offset, scale) in spec.items():
            params[name].copy_(distinct_values(*params[name].shape, offset=offset, scale=scale))


def check(out: torch.Tensor) -> None:
    """Reject degenerate references: NaN, all zero, constant, or constant along an axis."""
    assert out.isfinite().all(), "non-finite reference"
    assert out.std() > 1e-3, "near-constant reference"
    for dim in range(out.dim()):
        if out.size(dim) > 1:
            assert out.std(dim=dim).max() > 1e-4, f"reference constant along dim {dim}"


def show(name: str, out: torch.Tensor) -> None:
    """Print a nested literal to paste into a test; ruff wraps it per innermost row."""

    def literal(values) -> str:
        if isinstance(values, list):
            return "[" + ", ".join(literal(value) for value in values) + "]"
        return "torch.nan" if math.isnan(values) else f"{values:.8g}"

    print(f"{name} = torch.tensor({literal(out.tolist())})")
