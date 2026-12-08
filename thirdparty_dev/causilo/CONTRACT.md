# Causilo 1.5: public contract

Upstream reference for steps 2 and 3 of the port. Source: `code/` at `9507adc` (see `PINNED.md`). Paths are relative to `code/src/causilo/`.

Names follow SDM's `ICLModel`: `E` estimators, `R_context` context rows, `R_query` query rows, `D` feature columns. The core forward, with its own shape names, is in `CORE_TRACE.md`. Upstream identifiers appear only in backticks, where they point at upstream's code or API.

## Public inference trace

Entry points are `CausiloClassifier` and `CausiloRegressor` in `estimators.py`. Construction stores parameters only; no weights are loaded.

### `fit(X, y, sample_count=None)`

1. **Options and engine.** `fit_adapter` → `fit_options` resolves the estimator count `n_estimators`: classifier 4, regressor 8, `mode="light"` 1. `engine_for_fit` → `model_selection.select_checkpoint` → `v1_5/runtime.make_engine` → `v1_5/engine.Engine`, which resolves the device but loads no weights yet.
2. **Input checks.** `Engine.prepare_state` validates arguments → `v1_5/execution/fit.prepare_state` → `v1_5/data/dataset.prepare_inputs`: `y` is 1-D with one value per row, rows with `sample_count == 0` are dropped, NaN targets are rejected, and classifier targets must pass sklearn's classification-target check.
3. **Context sampling.** Only when `max_context` is set and `R_context > max_context`: `v1_5/data/context_sampling.sample_context_rows` draws seeded context rows per estimator (keeping every class present), and each estimator gets its own `PreparedDataset` (`SampledFitState`). Otherwise one `PreparedDataset` is shared by all estimators (`FitState`).
4. **Preprocessing**, `PreparedDataset.from_inputs` in `v1_5/data/dataset.py`. Every statistic is fitted on the context rows only.
   1. Target, `v1_5/data/target.TargetPreprocessor`: classifier uses `LabelEncoder` (sorted labels become `classes_`); regressor uses `StandardScaler` (weighted by `sample_count`) and casts to float32.
   2. Encoding, `v1_5/data/encoding.FeatureEncoder.fit`: `InputLayout.from_table` treats bool, non-numeric dtypes, non-numeric object columns and string arrays as categorical. `v1_5/data/categorical.CategoricalEncoder` gives ordinal codes (unseen and missing become NaN; unseen numeric levels are interpolated between known ones) and adds a `log1p(count)` column for categorical columns with more than 50 categories. Numerical columns become float64. Column order: categorical codes, count columns, numerical. `check_array(ensure_all_finite="allow-nan")` rejects ±inf.
   3. Column canonicalization, `v1_5/data/columns.CanonicalColumns`: drops columns that are constant in the context, orders the remaining columns by their values, and groups exact duplicate columns (values within a group are sorted per row at transform). Predictions therefore do not depend on input column order.
   4. ECOC: with more than 10 classes, `v1_0/ecoc.ECOCCodec(classes, 10, seed)` is built and `n_estimators` is forced to 1, with one model call per code row.
   5. Ensemble plan, `v1_5/data/ensemble.make_ensemble_plan`: `E = min(n_estimators, 2^groups · shifts)`. Each estimator has a ±1 sign per column group; estimator 0 is all +1 and each column is negative in `⌊E/2⌋` estimators. Classifier estimators cyclically shift the class labels (`class_permutations`). Regressor estimators alternate a ±1 target sign, with `trim_count = E // 4`. `feature_view_order` assigns a view per estimator: `E = 4` → `(0, 0, 1, 1)`, `E = 8` → `(0, 0, 0, 0, 1, 1, 2, 2)`.
   6. Feature views, `v1_5/data/feature_views.FeatureViews`: float32, NaN stays NaN in every view.
      - View 0, identity: standardize (`v1_5/data/normalization._fit_standardization`, std + 1e-6), then arcsinh-compress values outside 4σ bounds (`outlier_bounds`, `_compress`).
      - View 1, robust: standardized, then `(x − median) / IQR`, soft-clipped as `x / √(1 + (x/3)²)`, then arcsinh-compressed (`_fit_robust`, `_robust`).
      - View 2, rank-Gaussian: `v1_0/data/normalization.Normalizer("rank2gaussian")` mean-fills missing values, maps mid-ranks through Φ⁻¹, standardizes, compresses tails and restores NaN.
   7. With `retain_preprocessing=True` (default), the context views are kept; otherwise they are recomputed at predict time.
5. **Weights.** `fit.make_runner` → `Engine.initialize_model` → `v1_5/checkpoints.load_model` → `v1_5/nn/checkpoint.build_model`, then `v1_5/execution/precision.place_model` (on CUDA with bf16 support, the feed-forward output projections get bf16 copies) → `v1_5/execution/direct.EnsembleRunner`.
6. **Optional cache.** With `use_kv_cache=True`, `EnsembleRunner.build_cache` → `ModelRunner.build_cache` precomputes the column ECDF context and the column and prediction keys and values. By default (`False`) fit runs no forward pass.

### `predict(X)` / `predict_proba(X)` / `predict_logits(X)`

1. **Query layout.** `Engine.predict` → `v1_5/execution/prediction.predict_context`. `FeatureEncoder.query_layout` checks the width and matches DataFrame columns by name, so reordered columns are accepted.
2. **Query preprocessing.** Query rows are processed in memory-bounded chunks (`query_batch_size`, `query_chunks`). Each chunk goes through `PreparedDataset.query_table` (encode, canonical columns, views with the fitted context statistics), and `join_context` stacks context and query rows into `[R_context + R_query, D]` per view.
3. **Estimators.** `EnsembleRunner.predict_table` → `predict` runs estimators in batches of at most 8. `signed_views` builds `x: [E, R_context + R_query, D]` float32 as each estimator's view times its column signs. `targets_for` builds `y: [E, R_context]`: shifted class labels, or sign × standardized target.
4. **Core forward.** `v1_5/execution/runner.ModelRunner.predict` → `_predict_direct`: cell embedding, 8 pairs of column and row layers, readout pooling, 24 prediction layers and the head, giving 10 logits or 999 quantiles per query row and estimator (details and shapes in `CORE_TRACE.md`). Classifier logits are sliced to the fitted class count.
   - On CUDA, a shape that does not fit in memory goes through `RecomputeRunner`, which tiles the same computation. Every stage runs through `execution/chunks.ChunkRunner` → `precision.run_inference`: fp32 on CPU, fp16 autocast on CUDA for every stage except the cell embedding.
   - With `sample_count`, `v1_5/nn/frequency.FrequencyWeights` adds a `log(count)` key bias in attention, a weighted ECDF and the total count as the context length.
   - Query rows never attend to other query rows, so query chunking does not change the outputs.
5. **Regressor reduction on device.** `v1_5/execution/quantiles.regression_stats` sorts the 999 quantiles, then takes the mean, interpolates the median or requested quantiles, or returns them raw.
6. **Output restoration**, `v1_5/execution/outputs.py`:
   - Classifier, `classification_probabilities`: undo each estimator's class shift (`output[..., order]`), average logits over estimators, softmax. `predict` returns `classes_[argmax]`; `predict_logits` returns the averaged logits. With ECOC, `ECOCCodec.decode_rows` combines the code rows' log-probabilities.
   - Regressor with `trim_count > 0` (the default, `E = 8`): `trimmed_member_quantiles` and `trimmed_regression_predictions`. Each estimator gives quantiles at 1001 levels (`MEAN_LEVELS`); estimators with a negative target sign are negated and reversed; estimators are sorted per row and level, `trim_count` are dropped from each end, the rest averaged, and `StandardScaler.inverse_transform` restores target units. `finish_trimmed_quantiles` gives the mean by integrating the quantile function, with tails bounded by the fitted target min and max.
   - Regressor with `trim_count = 0` (`E < 4`): `regression_predictions` undoes the signs, averages estimators and applies the inverse transform.
7. **Result.** `concatenate_parts` joins the chunks in row order: NumPy `[R_query, num_classes]` probabilities or logits, `[R_query]` labels, or `[R_query]` / `[R_query, 999]` / `[R_query, num_quantiles]` regression outputs.

## Contract

Read from the trace above and checked through the public estimators with `scripts/contract_probe.py` (run from `code/` as `HF_HUB_OFFLINE=1 .venv/bin/python ../scripts/contract_probe.py`; CPU, local weights).

### Inputs

- `X`: 2-D NumPy array or pandas DataFrame, at least one row and one column, at fit and at predict.
- `y`: 1-D, one value per row. An `[R_context, 1]` column is accepted with a `DataConversionWarning`; more than one target column raises.
- Roles: every column of `X` is a feature; `y` is the single target. There is no way to mark a column as ID, context-only or ignored.
- Query columns: same width as at fit. DataFrame columns are matched by name, so reordered columns are accepted and give the same output; unknown names raise. NumPy columns are matched by position.
- Auxiliary input: `fit(..., sample_count=...)`, nonnegative integer repetition counts per row. Zero-count rows are removed; fractional weights are rejected.

### Tasks

- Classification (`CausiloClassifier`) and regression (`CausiloRegressor`), one checkpoint each. Column types:
  - Features: numerical (numeric dtypes) and categorical (bool, pandas `Categorical`, object and string columns, with no text semantics). Datetime, timedelta, period and complex columns raise `TypeError`. These map to SDM `Stype.numerical` and `Stype.categorical`.
  - Targets: classifier takes discrete labels of any type (strings included; `classes_` is sorted); continuous labels raise. Regressor takes numeric targets.
- Class limit: 10 classes run natively. More classes go through ECOC with one estimator per code row; `predict_proba` works, `predict_logits` raises `NotImplementedError`. A single class gives probabilities of shape `[R_query, 1]`.
- Multi-target: not supported. Context-only columns: not supported. Related tables: not supported.

### Data handling

- Missing features (NaN, None, pandas NA): supported at fit and predict, including all-NaN query rows. NaN is kept through preprocessing and handled by the model's learned missing-value embedding; the feature's ECDF rank is NaN.
- Non-finite features: ±inf raises `ValueError` at fit and at predict.
- Targets: NaN raises; regression ±inf raises.
- Columns that are all NaN or constant in the context are dropped, whatever their query values.
- Unseen categories at predict become NaN (count feature 0). Unseen numeric levels in a categorical column are interpolated between neighbouring known levels.
- No masks or padding: each fit is one table, and NaN is the only missing marker.

### Limits

- No hard cap on rows or features; upstream plans memory and chunks query rows and estimators instead. Query rows are independent, so chunking does not change outputs (rows predicted one at a time equal the batch).
- At least one context row; one row works.
- `max_context`: optional per-estimator cap on context rows, using seeded subsampling that keeps every class.
- Ensemble: `n_estimators` (or `mode`) gives the estimator count, default 4 for classification and 8 for regression, capped at `2^groups · shifts`. ECOC forces one estimator per code row. `random_state` (default 42) seeds signs, class shifts, ECOC codebooks and context sampling.

### Pre- and post-processing

Fit on context rows only, in this order (details in the trace):

1. Target encoding: `LabelEncoder`, or `StandardScaler` to float32.
2. Feature encoding: ordinal categories plus a `log1p(count)` column above 50 categories; numerics as float64.
3. Column canonicalization: drop constant columns, order columns by value, group exact duplicates.
4. Ensemble plan: column signs per estimator; class shifts or target signs; one feature view per estimator.
5. Feature views: identity, robust or rank-Gaussian; float32 with NaN kept.

Restoration after the core:

- Classifier: undo class shifts, average logits over estimators, softmax. ECOC decodes code-row log-probabilities.
- Regressor: undo target signs (negating and reversing quantiles). With `E ≥ 4`, trim `E // 4` estimators from each end per row and level; average; inverse-standardize. The mean integrates the quantile function, with tails bounded by the context target min and max.

### Output

- Classifier: `predict_proba` gives `[R_query, num_classes]` probabilities in `classes_` order, summing to 1. `predict_logits` gives `[R_query, num_classes]` logits averaged over estimators, with `softmax(logits) == predict_proba`. `predict` gives `classes_[argmax]`.
- Regressor: `predict(X, output_type=...)` with `"mean"` (default) `[R_query]`, `"median"` `[R_query]`, `"raw"` `[R_query, 999]` sorted native quantiles, or `"quantiles"` with `quantiles=[...]` giving `[R_query, len(quantiles)]`. All in target units.
- Rows come back in query order.

### Task-specific semantics that affect predictions

- Predictions do not depend on input column order (canonical ordering); duplicate columns are not collapsed and do change predictions.
- Default regression `"mean"` is the trimmed, integrated quantile mean, not an average of estimator means.
- Classifier logits are averaged over estimators before softmax, not probabilities.
- On CUDA, upstream runs fp16 autocast with a bf16 feed-forward output; on CPU, fp32. Outputs differ slightly between devices.

## Port scope

Decisions on what the SDM port supports (plan step 2, last item). The goal is exact parity with upstream's public predictions at its default settings, except where a difference is listed below.

### Summary

- Class flags, as `KumoTabular`: `supported_feature_stypes = {numerical}` (categorical inputs become numerical in the recipe; SDM checks this flag after the recipe), `supported_target_stypes = {numerical, categorical}`, `supports_multi_target`, `supports_context_only_columns` and `supports_related_tables` all `False`. Tasks: classification and regression.
- Core (`_CausiloV1_5`): one estimator's forward pass, from preprocessed features and context targets to 10 logits or 999 quantiles. Estimators, views, signs and shifts live in the recipe.
- Classification: up to 10 classes natively; more through SDM's `ECOC` (below). **Documented difference** above 10 classes. Output: probabilities in class order; logits come from a recipe without `Softmax`, with no flag.
- Regression: output the 999 native quantiles named `"q001"` to `"q999"`, as `KumoTabular`. Upstream's integrated mean and its median/quantile interpolation are not reproduced. **Documented difference.**
- Missing values: supported, as upstream.
- Infinite feature values: clipped by SDM's processors instead of raising. **Documented difference**; no parity claim for infinite inputs.
- Column handling: upstream's column ordering and duplicate grouping become a local processor; constant columns are dropped with `DropConstantColumns`.
- Categorical features: `AlignCategories`, `AddCategoryCounts(min_cardinality=50)`, `ToNumerical`, plus the local interpolation of unseen numeric categories (below).
- Feature views: identity, robust and rank-Gaussian, matching upstream's formulas exactly. Step 10 maps each to existing processors where they match, and to local processors where they don't.
- Ensemble: upstream's plan is ported exactly (below). Default `num_estimators`: 4 for classification, 8 for regression.
- Left out: `sample_count`, `max_context`, `fit_batched` / `predict_batched`, saving and loading a fitted context, multi-device ensembles.

### More than 10 classes: SDM's ECOC

Upstream `v1_0/ecoc.ECOCCodec` against SDM `sdm/models/base/ecoc.ECOC`, checked with `scripts/ecoc_compare.py` (20 seeds each, 11 to 1000 classes):

- Same: code row count; per-row selection of the 9 least-used classes with random ties; random symbol assignment; best of 50 candidate codebooks (up to 200 classes) by minimum, then total, pairwise Hamming distance; decoding by averaging active log-probabilities, then softmax (same codebook and logits agree to within 4e-8).
- Different:
  - The RNG: NumPy `default_rng(random_state)` upstream, a torch generator in SDM. The same seed gives different codebooks.
  - Above 200 classes, the final, padded group: upstream takes padding classes from different earlier groups in turn and gives each a different symbol than on its first appearance; SDM picks them at random (0.5–0.95 classes per codebook reuse a symbol, against 0 upstream).
  - Upstream floors probabilities at 1e-12 before the log; SDM's `log_softmax` does not.
  - Upstream ignores `n_estimators` above 10 classes and runs one estimator with one codebook.

Decision: use SDM's `ECOC` as `KumoTabular` does, so the integration stays close to the existing SDM code. Above 10 classes, predictions are statistically equivalent to upstream's but not identical: other codebooks, no 1e-12 floor, and every estimator of the recipe runs with its own codebook instead of upstream's single estimator. Upstream's ECOC as a local subclass is an optional exact-parity extra in part 2 (plan step 14).

### Unseen numeric categories: interpolated, as upstream

Upstream (`v1_5/data/categorical.CategoricalEncoder._interpolate_unknown`): when every known level of a categorical column is a finite number (at least two levels, strictly increasing once sorted), an unseen query value strictly between the smallest and largest level gets a fractional ordinal code, linearly interpolated between its two neighbouring levels' codes. That column's `log1p(count)` feature is interpolated the same way. Unseen values outside the range, non-numeric unseen values and missing values stay NaN; unseen values in a count column that are not interpolated get count 0.

SDM's `AlignCategories` maps every unseen category to `-1` (missing), so this has no SDM equivalent.

Decision: port it as a `Processor` in `sdm/models/causilov1_5/` (following the `processor-development` skill), used in the default recipe in step 10. A candidate for moving into `sdm.processing` later.

### Ensemble: upstream's plan, ported exactly

Upstream (`v1_5/data/ensemble.make_ensemble_plan`, seeded with Python `random.Random(random_state)`):

- Estimator count `E = min(n_estimators, 2^groups · shifts)`, where `groups` counts the column groups after duplicate grouping, and `shifts` is the class count (classification) or 2 (regression).
- Column signs: estimator 0 is all +1; each column group is negative in exactly `⌊E/2⌋` estimators, refined so that estimators stay distinct. Duplicate columns share their group's sign.
- Classification: estimator `e` shifts class labels cyclically by `target_order[e % classes]`, with `target_order` starting at 0. Regression: estimator `e` multiplies the standardized target by `+1` or `−1` from the same cycle.
- Views: `feature_view_order` assigns identity, robust or rank-Gaussian per estimator (`E = 4` → `(0, 0, 1, 1)`, `E = 8` → `(0, 0, 0, 0, 1, 1, 2, 2)`).
- Restoration: undo the shifts or signs, then average. Classifier logits are averaged before softmax. Regression trims `E // 4` estimators from each end per row and quantile.

SDM's `FlipSign`, `ShuffleCategories(method="shift")` and `Choice(method="round_robin")` are similar but draw differently, so they would match upstream only statistically.

Decision: port the plan as local processors in `sdm/models/causilov1_5/`, seeded like upstream, so predictions match exactly at the default 4 and 8 estimators. Regression trimming uses `AverageEstimators(trim_fraction=0.25)`, since `int(0.25 · E) == E // 4`; negating and then sorting quantiles equals upstream's negate-and-reverse. Mapping SDM's `generator` to upstream's integer `random_state` is settled in step 9, together with ECOC. Candidates for moving into `sdm.processing` later.

## Not on the public numerical path

Available upstream but outside the numerics above: `fit_batched` / `predict_batched`, `save_context` / `load_context` and pickling, multi-device ensembles, memory planning and CUDA replay (`execution/memory.py`, `recompute.py`, `chunks.py`), Triton kernels (`kernels/`, CUDA-only fast paths for the same math), and the legacy `v1_0` runtime (apart from the rank-Gaussian normalizer and ECOC codec that 1.5 reuses). The Triton kernels and CUDA paths are still to be inspected and benchmarked against the port in step 13 of the plan.
