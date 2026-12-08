"""Core parity of `_CausiloV1_5` with the real weights (plan step 7).

Run `core_parity_ref.py` first, then from the repository root in the SDM venv:
    python thirdparty_dev/causilo/scripts/core_parity.py
"""

from pathlib import Path

import torch
from safetensors.torch import load_file

from sdm.cache import Cache
from sdm.models.causilov1_5.ckpt import remap_ckpt
from sdm.models.causilov1_5.model import _CausiloV1_5

torch.set_grad_enabled(False)
ROOT = Path(__file__).resolve().parents[1]
# CPU, float32, as upstream's reference. Upstream alone differs by up to 1.4e-5
# (classifier) and 2.1e-4 (regressor) between batched and per-member calls.
TOLERANCE = {"rtol": 1e-4, "atol": 5e-4}

for folder, num_classes, num_quantiles in (("classifier", 10, 0), ("regressor", 0, 999)):
    ref = torch.load(ROOT / "refs" / f"core_parity_{folder}.pt")
    x, y, expected = ref["x"], ref["y"], ref["out"]
    if num_classes:
        y = y.long()

    model = _CausiloV1_5(num_classes, num_quantiles, device="meta")
    ckpt = load_file(ROOT / "weights" / folder / "model.safetensors")
    model.load_state_dict(remap_ckpt(ckpt, is_classifier=num_classes > 0), assign=True)
    model.eval()

    R_train = y.size(-1)
    cache = Cache()
    model(x[..., :R_train, :], y, cache=cache)
    outputs = {
        "uncached": model(x, y),
        "cached": model(x[..., R_train:, :], y[..., :0], cache=cache.freeze()),
    }
    for mode, out in outputs.items():
        diff = (out - expected).abs()
        print(
            f"{folder} {mode}: out {tuple(out.shape)}, max abs diff {diff.max():.2e}, "
            f"max rel diff {(diff / expected.abs().clamp_min(1e-6)).max():.2e}, "
            f"max |expected| {expected.abs().max():.2e}"
        )
        torch.testing.assert_close(out, expected, **TOLERANCE)

print(f"OK: CPU float32, {TOLERANCE}")
