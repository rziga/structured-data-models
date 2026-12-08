# Causilo 1.5: core forward

Upstream reference for step 3 of the port: the numerical core that `_CausiloV1_5` reproduces. Source: `code/` at `9507adc`; paths relative to `code/src/causilo/v1_5/`. Shapes and call counts come from `scripts/core_trace.py` (forward hooks on a CPU fp32 run with the real weights; raw output in `refs/core_trace_{classifier,regressor}.txt`, which keeps upstream's module names).

## Naming

Shapes and hyperparameters use SDM's conventions, as in `_TabFM` and `_KumoTabular`. Upstream's names are listed for reading its code.

| SDM | Value | Upstream | Meaning |
|---|---|---|---|
| `...` | | `E` (leading axis) | Leading batch axes, ensemble members included |
| `R` | | rows | Context and query rows together |
| `R_train` | | context rows | Rows with targets |
| `R_test` | | query rows | Rows to predict |
| `C` | | features | Columns |
| `D` | 256 | `width` | Channels of the cell, column and row stages (`cell_channels`) |
| `K` | 4 | `ROW_LATENTS` | Readout tokens per row (`num_readout_tokens`) |
| `K * D` | 1024 | `prediction_width` | Channels of the prediction stage (`icl_channels`) |
| `H` | | heads | Attention heads |
| `out_channels` | 10 or 999 | `max_classes` or `NUM_QUANTILES` | Head outputs (`num_classes` or `num_quantiles`) |
| `num_inducing_points` | 256 | `COLUMN_LATENTS` | Learned latents per column layer |
| `num_embedding_layers` | 8 | `column_depth` | Column/row layer pairs |
| `num_embedding_col_heads` | 4 | `COLUMN_HEADS` | Heads in column layers |
| `num_embedding_row_heads` | 8 | `ROW_HEADS` | Heads in row layers |
| `num_icl_layers` | 24 | `prediction_depth` | Prediction layers |
| `num_icl_heads` | 8 | `PREDICTION_HEADS` | Heads in prediction layers |
| `num_frequencies` | 16 | `FOURIER_FREQUENCIES` | Fourier frequencies of the cell value |
| (no SDM name yet) | 4 | `ECDF_FREQUENCIES` | Fourier frequencies of the cell rank |
| `hidden_channels` | `2 * channels` | `EXPANSION = 2` | Feed-forward hidden width |

Upstream's stages correspond to TabFM's file split: `feature_embedding` ↔ cell embedding, `columns` + `row` ↔ row embedding, `prediction` ↔ ICL transformer and head.

## Core forward trace

Entry: `execution/runner.ModelRunner._predict_direct(table, targets, num_classes)`, run on CPU in fp32. `nn/model.Model` holds the submodules but has no `forward`; the runner calls them in the order below.

Inputs: `x: [..., R, C]` float32, context rows first, NaN for missing; `y: [..., R_train]` float32, class indices in `[0, 10)` or standardized values. Output: `[..., R_test, out_channels]`; classifier logits are then sliced to the fitted class count.

The checkpoints differ only in `out_channels` and in the input width of the two target embeddings (10 one-hot or 1 scalar). Parameters: classifier 275,037,982, regressor 277,052,923.

### 1. Cell layout (no parameters)

`execution/column.column_features`: `[..., R, C]` → `[..., C, R, 1]`, so each column is a batch item.

### 2. Cell embedding, `feature_embedding` (`nn/embeddings.FeatureEmbedding`)

Input `[..., C, R, 1]`, output `[..., C, R, D]`. Called once.

1. ECDF context (`nn/ecdf.fit_ecdf_context`, no parameters): context values per column sorted ascending, NaN and ±inf replaced by +inf → `[..., C, R_train, 1]`.
2. Ranks (`nn/ecdf.ecdf_ranks`, no parameters): mid-rank `(#less + #less-or-equal) / 2 / #finite context values` per cell, computed in float32 with `searchsorted` → `[..., C, R, 1]`. NaN for non-finite cells or columns with no finite context value.
3. `encoded = [sin(2π·v·f), cos(2π·v·f), v, sin(2π·r·g), cos(2π·r·g)]` with `v` the value (NaN → 0), `f = frequencies [1, 16]`, `r` the rank, `g = rank_frequencies [1, 4]`. The value waves are zeroed for NaN cells and the rank waves for non-finite ranks → `[..., C, R, 1, 41]`.
4. `projection`: `Linear(41 → D)` → `[..., C, R, 1, D]`, summed over the singleton axis → `[..., C, R, D]`.
5. `+ isnan(cell) · missing`, with `missing [1, D]`.
6. `target`: `TargetEmbedding`, `Linear(10 → D)` on `one_hot(y, 10)` or `Linear(1 → D)` on the scalar target, `y` expanded per column `[..., C, R_train]` → `[..., C, R_train, D]`, added to the context cells.

### 3. Column and row layers, `num_embedding_layers = 8` pairs

The runner transposes between `[..., C, R, D]` for column layers and `[..., R, C, D]` for row layers. Readout tokens start as `row.latents [K, D]` expanded to `[..., R, K, D]` and carry across the pairs.

**Column layer `columns.layers.N` (`nn/column.ColumnLayer`)**, per column across rows. Input and output `[..., C, R, D]`.

1. `gather` (`ColumnAttention`, an `AttentionLayer` with query scaling): queries are the learned `latents [num_inducing_points, D]` expanded to `[..., C, 256, D]`; keys and values come from the context rows `[..., C, R_train, D]` only. Pre-norm `attention_norm` (RMSNorm) on latents and on context, attention with `H = 4` heads of 64 channels, residual, then pre-norm SwiGLU feed-forward with residual → `[..., C, 256, D]`.
2. `broadcast` (`ColumnAttention` without query scaling): queries are all `R` rows, keys and values the 256 gathered latents; same residual attention and feed-forward → `[..., C, R, D]`.

**Row layer `row.layers.N` (`nn/row.RowLayer`)**, per row across columns, `H = 8` heads of 32 channels. Input: readout tokens `[..., R, K, D]` and cells `[..., R, C, D]`.

- Layers 0–6:
  1. Gather: `q = gather_norm(tokens)`, keys and values from `concat(q, gather_norm(cells))` `[..., R, K + C, D]`; `tokens' = tokens + gather(q, ·)`.
  2. Broadcast: `combined = concat(tokens', cells)` `[..., R, K + C, D]`; `n = broadcast_norm(combined)`; queries all of `n`, keys and values `n[..., :K, :]`; `combined += broadcast(n, n[..., :K, :])`.
  3. Feed-forward on the tokens only: `tokens'' = combined[..., :K, :] + feedforward(feedforward_norm(combined[..., :K, :]))`. Cells continue as `combined[..., K:, :]`, with no feed-forward.
- Layer 7 (`final`): the tokens gather twice, first through `broadcast` and `broadcast_norm`, then through `gather` and `gather_norm` (same gather step as above), then the token feed-forward. Cells are not updated.

Output of the stage: the final readout tokens `[..., R, K, D]`.

### 4. Row pooling, `row.output_norm`

`RMSNorm` on the readout tokens, flattened → `[..., R, K * D]`.

### 5. Prediction block, `prediction` (`nn/prediction.PredictionBlock`)

Channels `K * D = 1024`.

1. `target`: `TargetEmbedding`, `Linear(10 → K * D)` one-hot or `Linear(1 → K * D)`, added to the context rows of a copy → `[..., R, K * D]`.
2. `layers.0–22` (`AttentionLayer`, `H = 8` heads of 128 channels, query scaling): pre-norm attention in which all `R` rows are queries and keys and values come from the context rows only, residual, then pre-norm SwiGLU feed-forward with residual → `[..., R, K * D]`.
3. `layers.23`: the same layer applied to the query rows only, with the context rows as keys and values → `[..., R_test, K * D]`. Equal to running it on all rows and keeping the query rows.
4. `head` (`Head`): `normalize` (RMSNorm) → `hidden` `Linear(K * D → 2 * K * D)` → exact GELU → `output` `Linear(2 * K * D → out_channels)` → `[..., R_test, out_channels]`.

### Shared building blocks (`nn/layers/`)

- `normalization.create_norm`: `nn.RMSNorm(channels, eps=1e-5)` with a learned weight and no bias.
- `attention.Attention`: `projection` `Linear(D → 3D)` packed as `[q; k; v]`, split into `H` heads. Q and K are normalized per head to unit RMS with no weight (`functional.unit_rms`: divide by `sqrt(max(mean(x²), float32 eps))`, computed in float32). Optional `QueryScale` on Q, then `F.scaled_dot_product_attention` with the default `1/sqrt(head channels)` scale and no mask, then `output` `Linear(D → D)`.
- `scaling.QueryScale(heads, head_channels)`: `q · exp(ln 8 · tanh(length(ln n) / ln 8)) · exp(ln 2 · tanh(content(q) / ln 2))`, where `n` is the number of keys, `length = Linear(1 → 64), GELU, Linear(64 → H * head_channels)` (one gain per head and channel) and `content = Linear(head_channels → 64), GELU, Linear(64 → head_channels)`. Key counts: column gather `R_train`; row gather `K + C`; row broadcast `K` (layers 0–6) and `K + C` (final layer); prediction `R_train`. Column broadcast has no `QueryScale`.
- `attention.AttentionLayer`: `x + attention(attention_norm(x), attention_norm(context))`, then `y + feedforward(feedforward_norm(y))`.
- `feedforward.FeedForward`: SwiGLU, `output(silu(gate(x)) · value(x))` with `value, gate: Linear(D → 2D)` (`hidden_channels = 2D`), `output: Linear(2D → D)`.

### Weight layout (for step 6)

Parameter names and shapes for both checkpoints, in state-dict order, are in `refs/core_trace_*.txt`. Points that matter for the remap: attention projections pack Q/K/V in one `[3D, D]` weight and `[3D]` bias; `QueryScale` uses `nn.Sequential` indices `0` and `2`; every RMSNorm has a weight and no bias; all weights are float32.

### CUDA differences (not reproduced on CPU)

On CUDA, upstream runs every stage except the cell embedding under fp16 autocast, keeps the `Head` in fp32, computes the feed-forward product in fp32 and its output projection in bf16 when supported, and switches to Triton kernels for some shapes. Step 13 compares against these.
