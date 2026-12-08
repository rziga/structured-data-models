# Causilo 1.5: pinned reference

Upstream reference for the SDM port in `sdm/models/causilov1_5/`. `code/` and `weights/` are git-ignored and rebuilt with [Rebuild from scratch](#rebuild-from-scratch); these notes, `refs/` and `scripts/` are tracked.

## Code

- Repository: https://github.com/nums-ai/causilo.git
- Commit: `9507adc1a700b8f39a80355f7e18be3eb232b85c` (`main`, 2026-11-26, tag `v1.5.1`, package version `1.5.1`)
- Location: `code/`
- License: Apache-2.0, "Copyright 2026 Nums AI Inc." (`code/LICENSE`). No `NOTICE` file.

## Weights

- Repository: https://huggingface.co/nums-ai/causilo-1.5
- Downloaded revision: `c2109e225b6cad0e827acf2e454c82fc550f5e7e` (2026-11-26, "Refresh MulTaBench results for Causilo 1.5.1")
- Upstream's pinned revision: `4ca2275bae85014a19422e8c18fcf8f24c5c14e1` (2026-11-25, "Release Causilo 1.5"; `RUNTIME15_REVISION` in `code/src/causilo/model_selection.py`). `config.json`, `model.safetensors` and `LICENSE` are byte-identical at both revisions; the commits in between change only the README and benchmarks. SDM's load path pins `4ca2275` (`sdm/models/causilov1_5/model.py`); the local `weights/` comes from `c2109e2`, which serves the same files.
- Location: `weights/`, holding `classifier/`, `regressor/`, `LICENSE` and `README.md`. `benchmarks/` and `assets/` are not downloaded.

| File                           | Bytes         | sha256                                                             |
| ------------------------------ | ------------- | ------------------------------------------------------------------ |
| `classifier/model.safetensors` | 1,100,272,392 | `b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2` |
| `regressor/model.safetensors`  | 1,108,332,156 | `0f4e40f1ca671dd5d85cbb159e7e638606274f02bc73cdf861265a10fedbf3be` |
| `classifier/config.json`       | 220           | `900b2bbbab73ae8e681bab2e418ce8a38143785706e092505b691544cea68764` |
| `regressor/config.json`        | 215           | `489670f1c479fa4aa49e77cf1080ae9f8899cad1ecf9dac3215dca77f243da97` |
| `LICENSE`                      | 7,691         | `5abb44096c6346cade129a435a22a7455b03ef2c019dced4e87b4ac398bab44f` |

Model config (`config.json`; both checkpoints have `architecture: causilo-v1.5`, `format_version: 1`, `config_version: 1`):

| Checkpoint   | `task`           | `width` | `column_depth` | `prediction_depth` | `max_classes` |
| ------------ | ---------------- | ------- | -------------- | ------------------ | ------------- |
| `classifier` | `classification` | 256     | 8              | 24                 | 10            |
| `regressor`  | `regression`     | 256     | 8              | 24                 | 0             |

License: "Nums AI Model License" (custom; HF tag `other` / `nums-ai-model-license`), covering Causilo 1.5 Classifier and Regressor.

- §2a-b: non-commercial use only; commercial or production use of the model, derivatives or outputs needs a separate license.
- §2e: no hosted, managed, API or SaaS service, paid or free, without a separate license.
- §3: redistribution of copies and derivatives is allowed for non-commercial research, with the license, notices and a description of modifications.
- Accessing or using the model counts as accepting the license.
- For SDM: an `accept_license` flag and prompt like TabFM's. SDM downloads the weights at runtime and does not redistribute them.

## Upstream venv

Separate from the SDM `.venv`. Upstream requires Python `>=3.10,<3.15` and `torch>=2.13`; the venv matches the SDM `.venv` versions so parity runs use the same torch. From `code/`:

```sh
uv venv --python 3.11.15 .venv
uv pip install --python .venv/bin/python "torch==2.14.0" -e ".[dev]"
```

Resolved: Python 3.11.15, torch 2.14.0, numpy 2.4.6, pandas 3.1.2, scipy 1.17.1, scikit-learn 1.9.1, safetensors 0.8.0, huggingface-hub 2.5.0. Upstream has no lock file, so other dependencies can resolve to newer versions on a rebuild.

On Linux, `torch==2.14.0` from PyPI is the CUDA build and pulls in Triton. Upstream then switches by itself to fp16 autocast, bf16 feed-forward outputs and Triton kernels on a CUDA device (see `CORE_TRACE.md`). The scripts pass `device="cpu"`, so `refs/` stays comparable; new CUDA comparisons exercise a different upstream path.

Upstream tests (`.venv/bin/python -m pytest`, `pretrained` tests deselected by its config): 618 passed, 43 skipped, 1 failed. The failure, `tests/preprocessing/test_ensemble_views.py::test_query_columns_follow_the_positive_weight_context`, compares raw bits and gets the NaN bit pattern `0x7FFFFFFF` instead of `0x7FC00000` on Apple Silicon. It is not a numerical difference; parity checks compare NaN by value. It may pass on x86.

`refs/` was generated on an Apple Silicon CPU. Other CPUs can differ in the last bits; `core_parity.py` uses `rtol=1e-4, atol=5e-4`.

## Smoke test

From `code/`, offline so only the local files are used:

```sh
HF_HUB_OFFLINE=1 .venv/bin/python ../scripts/smoke.py
```

Public `CausiloClassifier` and `CausiloRegressor` with `checkpoint_path` set to `weights/classifier` and `weights/regressor`, `device="cpu"`, default settings, 70/30 splits:

- Breast cancer: probabilities `(171, 2)`, rows sum to 1, accuracy 0.9649.
- Diabetes: predictions `(133,)`, R² 0.3902.

About 17 s wall time on an Apple Silicon CPU.

## Rebuild from scratch

From the SDM repository root. `uv sync` sets up the SDM `.venv`, which provides the `hf` CLI:

```sh
uv sync
git clone https://github.com/nums-ai/causilo.git thirdparty_dev/causilo/code
git -C thirdparty_dev/causilo/code checkout 9507adc1a700b8f39a80355f7e18be3eb232b85c
.venv/bin/hf download nums-ai/causilo-1.5 \
    classifier/config.json classifier/model.safetensors \
    regressor/config.json regressor/model.safetensors \
    LICENSE README.md \
    --revision c2109e225b6cad0e827acf2e454c82fc550f5e7e \
    --local-dir thirdparty_dev/causilo/weights
(cd thirdparty_dev/causilo/weights && sha256sum -c - <<'EOF'
b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2  classifier/model.safetensors
0f4e40f1ca671dd5d85cbb159e7e638606274f02bc73cdf861265a10fedbf3be  regressor/model.safetensors
900b2bbbab73ae8e681bab2e418ce8a38143785706e092505b691544cea68764  classifier/config.json
489670f1c479fa4aa49e77cf1080ae9f8899cad1ecf9dac3215dca77f243da97  regressor/config.json
5abb44096c6346cade129a435a22a7455b03ef2c019dced4e87b4ac398bab44f  LICENSE
EOF
)
cd thirdparty_dev/causilo/code
uv venv --python 3.11.15 .venv
uv pip install --python .venv/bin/python "torch==2.14.0" -e ".[dev]"
HF_HUB_OFFLINE=1 .venv/bin/python ../scripts/smoke.py
```

List files by name: `hf download` ignores `--include` when explicit filenames are also given. The smoke test should reproduce the numbers in [Smoke test](#smoke-test) up to CPU rounding.
