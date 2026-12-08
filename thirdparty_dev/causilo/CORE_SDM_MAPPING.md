# Causilo 1.5: mapping the core to SDM

Plan step 3. Builds on `CORE_TRACE.md` (upstream's core forward) and the "Port scope" section of `CONTRACT.md`. Follows `_TabFM` (`sdm/models/tabfm/model.py`) and `_KumoTabular` (`sdm/models/kumo/tabular/model.py`), whose structure Causilo shares: a row embedding (cell embedding, then column and row layers, then readout tokens) followed by an ICL block and head.

## Core boundary

### `_CausiloV1_5`

```python
class _CausiloV1_5(torch.nn.Module):
    def __init__(
        self,
        num_classes: int,  # 10 for classification, 0 for regression
        num_quantiles: int,  # 999 for regression, 0 for classification
        channels: int = 256,
        num_embedding_layers: int = 8,
        num_embedding_col_heads: int = 4,
        num_embedding_row_heads: int = 8,
        num_inducing_points: int = 256,
        num_frequencies: int = 16,
        num_rank_frequencies: int = 4,
        num_readout_tokens: int = 4,
        num_icl_layers: int = 24,
        num_icl_heads: int = 8,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None: ...

    def forward(
        self,
        x: Tensor,  # [..., R, C]
        y: Tensor,  # [..., R_train]
        *,
        cache: Cache | None = None,
    ) -> Tensor:  # [..., R_test, num_classes or num_quantiles]
        x = self.row_embedding(x, y, cache=cache)  # [..., R, K * D]
        return self.icl_block(x, y, cache=cache)
```

- `x`: float32 features, context rows first (`R = R_train + R_test`), NaN for missing. Arbitrary leading axes `...` (estimators, ECOC code rows).
- `y`: context targets. Classification: int64 class codes in `[0, num_classes)`; regression: float standardized values. `R_train` is taken from `y`.
- Output: the 10 native logits or 999 quantiles for every query row. Slicing logits to the fitted class count is left to `ECOC`, as in `KumoTabular`.
- Hyperparameters use the SDM names from `CORE_TRACE.md`; the defaults are the checkpoint's config. As in `_TabFM`, the ICL block has `num_readout_tokens * channels` channels, so there is no projection between the row embedding and the ICL block (Kumo has `row_project` because its `icl_channels` is free). `num_rank_frequencies` is a new name for upstream's 4 rank frequencies. Small values give a tiny model for tests.

### Call modes

The same `forward` serves the three ways `ICLModel` calls a core, as in `_KumoTabular`:

| Mode | `x` | `y` | `cache` | Output |
|---|---|---|---|---|
| Uncached (one-shot `forward`) | context then query rows | `[..., R_train]` | `None` | `[..., R_test, out]` |
| Record (`fit`) | context rows only | `[..., R_train]` | recording | `[..., 0, out]` |
| Replay (`predict`) | query rows only | empty `[..., 0]` | replaying | `[..., R_test, out]` |

Caching is exact, because query rows only ever read context state (`CONTRACT.md`, "Query rows never attend to other query rows"). The recorded state is what upstream's `use_kv_cache` keeps: the sorted context values per column for the ECDF ranks, each column layer's keys and values for the broadcast step (from the gathered inducing points), and each ICL layer's context keys and values. Its exact layout is settled with the modules in step 4.

### Differences from `_TabFM` and `_KumoTabular`

- No `categorical_mask` argument. Causilo embeds every column the same way; categorical columns reach the core as ordinal numbers from the recipe. The wrapper receives `categorical_mask` from `ICLModel` and does not pass it on.
- No `group_size`: each cell embeds alone (no column grouping), and no `forward_train` (training is out of scope).
- The target embeddings are one-hot over `num_classes` (classification) or linear in the scalar target (regression), in both the cell embedding and the ICL block.

## Submodule mapping

**Reuse**: an SDM piece used unchanged. **Inherit**: an SDM class subclassed with an override. **New**: a local module in `sdm/models/causilov1_5/`. Upstream names are those of `CORE_TRACE.md` and `refs/core_trace_*.txt`.

| Upstream | SDM | Decision | File |
|---|---|---|---|
| `Model` | `_CausiloV1_5` | New, following `_TabFM` | `model.py` |
| `FeatureEmbedding` (value and rank Fourier features, raw value, missing vector) | `CellEmbedding` | New | `cell_embedding.py` |
| `fit_ecdf_context`, `ecdf_ranks` | ECDF rank helper in `CellEmbedding`; sorted context recorded in the cache | New | `cell_embedding.py` |
| `TargetEmbedding`, classification (cell and ICL) | `torch.nn.Embedding(num_classes, channels)`, as Kumo | Reuse; the remap folds upstream's bias into the rows | `row_embedding.py`, `icl.py` |
| `TargetEmbedding`, regression (cell and ICL) | `torch.nn.Linear(1, channels)` with bias | Reuse (Kumo's has no bias) | `row_embedding.py`, `icl.py` |
| `AttentionLayer`, `ColumnAttention` | `CausiloV1_5TransformerBlock(TransformerBlock)` | Inherit, as `TabFMTransformerBlock` and `KumoTabularTransformerBlock` do | `block.py` |
| `Attention` (packed `[q; k; v]` projection, output projection) | `sdm.nn.Attention` inside `TransformerBlock` (`qkv_lin`, `out_lin`) | Reuse; same packing | — |
| `unit_rms` on Q/K heads | `sdm.nn.RMSNorm(head_channels, eps=float32 eps, elementwise_affine=False)` as `query_transform` / `key_transform` | Reuse | `block.py` |
| `QueryScale` | Subclass of `sdm.nn.QASSMax` with Causilo's gains | Inherit, override `forward` | `block.py` |
| `FeedForward` | `sdm.nn.SwiGLU(channels, 2 * channels)` behind an `RMSNorm` as the block's `mlp` | Reuse | `block.py` |
| `create_norm` | `sdm.nn.RMSNorm(channels, eps=1e-5)` | Reuse | — |
| `ColumnLayer` | `sdm.nn.InducedTransformerBlock` with a scaled inducing block and an unscaled output block | Reuse | `row_embedding.py` |
| `RowLayer` | `RowLayer`: gather and broadcast blocks without `mlp`, then a feed-forward on the readout tokens only | New, built from `CausiloV1_5TransformerBlock` | `row_embedding.py` |
| `ColumnBlock`, `RowBlock` (readout tokens, pooling norm) | `RowEmbedding` | New, following Kumo's `RowEmbedding` | `row_embedding.py` |
| `PredictionBlock`, `Head` | `ICLBlock` | New, following Kumo's `ICLBlock` | `icl.py` |

### Notes

- **`CausiloV1_5TransformerBlock`** sets: one `RMSNorm(channels, eps=1e-5)` used as both `query_norm` and `key_value_norm` (as TabFM shares its norm), the unit-RMS Q/K transforms, an optional query scaling, `mlp = Sequential(RMSNorm(channels, eps=1e-5), SwiGLU(channels, 2 * channels))` or `None`, no `post_attn_norm` and the default `1/sqrt(head channels)` scale. `TransformerBlock` computes `query + attn(norm(query), norm(key_value))` then `x + mlp(x)`, which is upstream's `AttentionLayer`. Neither existing block fits: TabFM's adds a post-attention norm, a trailing MLP norm, `SoftplusScale` and a 4× MLP; Kumo's has separate query and key/value norms and a GELU MLP.
- **Unit-RMS Q/K:** upstream divides by `sqrt(max(mean(x²), eps))`; `RMSNorm` multiplies by `rsqrt(mean(x²) + eps)`. With `eps` the float32 epsilon the relative difference is at most about `eps / (2 · mean(x²))`, within float32 tolerance unless a head is all but zero. The parity tests in step 5 check this; if they do not pass, a local exact module replaces it.
- **Query scaling:** `QASSMax` already has upstream's parameters, as `scale = Linear(1, 64), GELU, Linear(64, H · C)` (upstream `length`) and `gate = Linear(C, 64), GELU, Linear(64, C)` (upstream `content`), and receives the key count from `SDPA`. Only the gains differ: `scale · (1 + tanh(gate))` in `QASSMax` against `exp(ln 8 · tanh(scale / ln 8)) · exp(ln 2 · tanh(gate / ln 2))` upstream.
- **Column layer:** `InducedTransformerBlock` matches upstream's gather and broadcast steps exactly: the learned inducing points (upstream `latents`) attend to the context rows, then all rows attend to the gathered points. With `return_key_value` it returns the output block's keys and values, which is what upstream caches per column layer.
- **Row layer:** upstream's row step is not one transformer block: the readout tokens gather from `concat(tokens, cells)`, then all of `concat(tokens, cells)` attend to the updated tokens, and only the tokens get a feed-forward. The final layer gathers twice and updates only the tokens. TabFM and Kumo instead run full self-attention over `concat(tokens, cells)` with a feed-forward on every position, so their row blocks do not fit.
- **Cell embedding:** TabFM's `CellEmbedding` (which Kumo subclasses) groups columns, keeps separate numerical and categorical frequencies and projections, and has no raw-value or rank input; Kumo's also imputes means. Inheriting it would leave unused categorical parameters. Causilo's embeds each cell from `[sin(2π·v·f), cos(2π·v·f), v, sin(2π·r·g), cos(2π·r·g)]` with one `Linear(2 · num_frequencies + 1 + 2 · num_rank_frequencies → channels)`, zeroes the value waves of missing cells and adds a learned missing vector.
- **Target embeddings:** a one-hot `Linear` equals an `Embedding` whose rows are the weight columns plus the bias, exactly, since multiplying by one and adding zeros does not round. TabFM's remap folds a class bias the same way.
- **ICL block:** Kumo's `ICLBlock.forward` (targets added to the context rows, keys and values from the context rows, the last layer on query rows only, `head(norm(x))` with `Linear → GELU → Linear`) is the computation Causilo needs, including its cache handling. Its constructor hard-codes `KumoTabularTransformerBlock` and a bias-free regression target embedding, so `ICLBlock` is written locally following it.

### Candidates for shared code later

ECDF ranks (`sdm.nn`), Causilo's query scaling (`sdm.nn.scaling`), and an `ICLBlock` that takes its transformer block as an argument (shared with Kumo).

## How the wrapper feeds it (step 9)

`CausiloV1_5._forward`, following `KumoTabular._forward`:

1. `x`: `x_context.numerical` and `x_query.numerical` concatenated along the rows (only one of them on record or replay). After the recipe every feature is numerical.
2. `y` and classes: classification `y_context.categorical.code.squeeze(-1)` with `classes = y_context.categorical.categories[0]`; regression `y_context.numerical.squeeze(-1)`. On replay, `classes` comes from `cache["classes"]` and `y` is an empty `[..., 0]` tensor.
3. Regression: `self.models[Task.regression](x=x, y=y, cache=cache)`, wrapped as a `TableTensor` with the 999 columns `"q001"` to `"q999"` (Kumo's `_QUANTILE_COLUMNS`).
4. Classification: through SDM's `ECOC` (`CONTRACT.md`, "More than 10 classes"), as `self.ecoc(model=self.models[Task.classification], x=x, y=y, num_classes=len(classes), num_members=..., cache=cache, generator=generator)`, wrapped as a `TableTensor` with one column per class, named by class value, and recording `cache["class_columns"]` as Kumo does.

The `TableTensor` stays in the wrapper; the core sees only `Tensor`s.
