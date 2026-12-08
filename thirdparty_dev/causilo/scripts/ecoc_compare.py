"""Compare upstream Causilo ECOCCodec with SDM's ECOC.

Run from the SDM repository root with the SDM venv:
    .venv/bin/python thirdparty_dev/causilo/scripts/ecoc_compare.py thirdparty_dev/causilo/code/src/causilo/v1_0/ecoc.py
"""

import importlib.util
import sys

import numpy as np
import torch

from sdm.models import ECOC

spec = importlib.util.spec_from_file_location("upstream_ecoc", sys.argv[1])
upstream = importlib.util.module_from_spec(spec)
spec.loader.exec_module(upstream)

SYMBOLS = 10
ecoc = ECOC(max_classes=SYMBOLS)


def hamming(codebook):
    codes = np.asarray(codebook)
    distance = (codes[:, :, None] != codes[:, None, :]).sum(0)
    pairs = distance[np.triu_indices(codes.shape[1], k=1)]
    return pairs.min(), pairs.mean()


print("1. code rows and distance (upstream seeds 0-19 vs SDM generator seeds 0-19)")
print(f"{'K':>5} {'rows up':>8} {'rows sdm':>9} {'min dist up':>12} {'min dist sdm':>13} {'mean dist up':>13} {'mean dist sdm':>14} {'repeat-symbol up/sdm':>21}")
for classes in (11, 12, 20, 50, 100, 200, 201, 300, 1000):
    up, sdm = [], []
    for seed in range(20):
        up.append(upstream.ECOCCodec(classes, SYMBOLS, seed).codebook)
        sdm.append(ecoc._draw_codebook(classes, torch.device("cpu"), torch.Generator().manual_seed(seed)).numpy())
    rows = {len(c) for c in up}, {len(c) for c in sdm}
    up_d, sdm_d = np.array([hamming(c) for c in up]), np.array([hamming(c) for c in sdm])

    def repeated_symbol(codebook):
        # A class active twice with the same symbol.
        active = codebook != SYMBOLS - 1
        return sum(
            len(set(codebook[active[:, k], k])) < active[:, k].sum() for k in range(codebook.shape[1])
        )

    repeats = np.mean([repeated_symbol(c) for c in up]), np.mean([repeated_symbol(c) for c in sdm])
    print(f"{classes:>5} {str(rows[0]):>8} {str(rows[1]):>9} {up_d[:, 0].mean():>12.2f} {sdm_d[:, 0].mean():>13.2f} "
          f"{up_d[:, 1].mean():>13.3f} {sdm_d[:, 1].mean():>14.3f} {repeats[0]:>10.2f}/{repeats[1]:.2f}")

print("\n2. decoding with the same codebook and the same logits")
for classes in (12, 50, 300):
    codec = upstream.ECOCCodec(classes, SYMBOLS, 42)
    rows, queries = len(codec.codebook), 7
    logits = torch.from_numpy(
        np.sin(np.arange(rows * queries * SYMBOLS) * 0.37 + 0.5).reshape(rows, queries, SYMBOLS) * 4
    ).float()

    def softmax(values):
        values = values - values.max(-1, keepdims=True)
        return np.exp(values) / np.exp(values).sum(-1, keepdims=True)

    expected = codec.decode_rows(softmax(logits.double().numpy()))
    ecoc._draw_codebook = lambda *args, codebook=codec.codebook: torch.from_numpy(codebook.copy())
    scores = ecoc(lambda x, y: logits, torch.zeros(queries, 1), torch.zeros(3, dtype=torch.long), num_classes=classes)
    actual = scores.double().softmax(-1).numpy()
    print(f"K={classes}: rows={rows} max |proba diff| = {np.abs(actual - expected).max():.2e}")
