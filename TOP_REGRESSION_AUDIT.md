Summary
- Current code implements an event-level transformer S/B classifier (PyTorch + Lightning).
- Data flow: RecoSBInteractions -> hydra config -> dataset_factory -> TransformerDataModule -> Trainer / Predict / Performance utilities.

Current code map
- Entrypoint: RecoSBInteractions.py
  - Config system: Hydra + OmegaConf (configs/ directory, hydra.main in RecoSBInteractions.py).
  - Mode selection: `cfg.general.mode` with branches: train, predict, performance, input_plots.
  - Datamodule instantiation: `dataset_factory(cfg)` in RecoSBInteractions (calls TransformerDataModule when model name is transformer).
  - Model instantiation: `model_factory(cfg, datamodule=datamodule)` returns `TransformerModel(cfg)` for transformer; note for MLP the datamodule.setup() is called first to get n_features.
  - Trainer.fit / validate / test / predict calls: `src/utils/Train.train()` constructs L.Trainer and calls `trainer.fit(model=model_class, datamodule=datamodule)`; `Predict.predict()` uses `model=load_checkpoint_into_model(...)` and datamodule.test_dataloader()/sample_dataloader for scoring.
  - Smoke-test command (smallest likely):
    python RecoSBInteractions.py --config-name transformer general.mode=train general.device=cpu dataset.limit_events=512 train.n_epochs=1 dataset.train_batch_size=32 dataset.val_batch_size=64 dataset.test_batch_size=64 dataset.train_num_workers=0 dataset.val_num_workers=0 dataset.test_num_workers=0 dataset.cache.enabled=false trainer.accelerator=cpu trainer.devices=1 trainer.precision=32-true

- Model: src/models/Transformer.py
  - Class names: `TransformerClassifier` (nn.Module) and `TransformerModel` (LightningModule wrapper).
  - Constructor config fields read by TransformerModel:
    - token feature dim: `token_feature_dim_from_dataset_cfg(config.dataset)`
    - n_global = len(global_features_after_pooling_from_config(config))
    - d_model, nhead, num_layers, dim_feedforward, dropout, pooling, use_type_embedding, use_global_features_after_pooling, classifier_hidden_dim from config.model
  - Input tensor names and expected shapes (forward signature): `forward(self, tokens, type_ids, padding_mask, global_features)`
    - `tokens`: shape (batch, n_tokens, token_feature_dim)
    - `type_ids`: shape (batch, n_tokens)
    - `padding_mask`: shape (batch, n_tokens) boolean (True indicates padding)
    - `global_features`: shape (batch, n_global) or empty tensor if no globals
  - Pooling: supports `pooling` config 'cls' (learned CLS token) or 'mean' (masked mean). CLS token is prepended when pooling=='cls'.
  - Global features: if `use_global_features_after_pooling` True and `global_features.numel() > 0`, they are concatenated to pooled vector before classifier.
  - Loss: `self.criterion = nn.BCEWithLogitsLoss()`; training uses logits directly with this loss.
  - Metrics: validation collects `torch.sigmoid(logits)` and computes ROC AUC via `sklearn.metrics.roc_auc_score` in `on_validation_epoch_end`; Predict and Performance assume sigmoid(scores) in [0,1].
  - Classification-only logic: heavy — BCEWithLogitsLoss training, val `val_auc` logging, Predict uses `sigmoid` and writes `score` in CSV.
  - Minimal places to change for regression (high level): replace classifier head to output N targets, swap loss to regression (Huber/MSE), change metrics logging (MAE/RMSE), alter Predict/Performance to handle continuous outputs.

- DataModule: src/data/DataModuleTransformer.py
  - H5 opening/reading: uses h5py.File lazily via TransformerH5Dataset._h5_file(); top-level paths used: `/INPUTS/JET`, `/INPUTS/LEPTON` (code expects LEPTON name), `/INPUTS/MET`, `/INPUTS/GLOBAL`, and reads labels from `LABEL_PATH = "/LABELS/GLOBAL"`.
  - Train/val/test splits: `setup()` reads n_events from `/INPUTS/JET`, reads all labels via `get_sb_labels(h5_path)` and uses sklearn.train_test_split with optional stratify, and limit_events handling.
  - Token building: `_build_tokens` composes tokens by iterating jets, leptons, met and (optional) global token. It calls `_object_token_from_row` which uses either observables/scalers pipeline or default token_features list. Token order: jets then leptons then met then optional global token.
  - type_ids: integer per token using OBJECT_TYPE_IDS mapping (jet=0, electron=1, muon=2, MET=3) or placeholder 0 for global token.
  - padding_mask: boolean array True for padding, False for valid tokens (returned as torch.bool). In Transformer it uses encoder src_key_padding_mask where True indicates padding.
  - global_features: `_build_global_features` reads values from `/INPUTS/GLOBAL` or computes counts like `njet`, `nBJets_77`, etc. If none configured, returns empty tensor torch.empty(0).
  - labels: `_read_label` reads `h5_file[LABEL_PATH][event_idx]` where LABEL_PATH = `/LABELS/GLOBAL`. It returns a scalar float (cast to 0.0 if NaN). In the Dataset __getitem__ it returns `labels` as torch.tensor(label, dtype=torch.float32).
  - Batches: `_collate_transformer(batch)` returns dict with keys: `tokens`, `type_ids`, `padding_mask`, `global_features`, `labels`, `event_index` — all torch tensors stacked.
  - Where to later place `batch["targets"]`: add a new entry produced by TransformerH5Dataset.__getitem__ (and CachedTransformerDataset) and include it in `_collate_transformer` and cache payload building.

- Feature/config handling
  - Token features configured via `dataset.token_features` or `dataset.observables` (observables is preferred); `token_feature_dim_from_dataset_cfg` computes feature width from observable specs and scaler widths (PID expands to 4 dims).
  - Object types configured implicitly by `observables` INPUTS: JET / LEPTON / MET; type ids mapping is hardcoded in DataModuleTransformer. `use_global_token` flag enables global-as-token and associated global observable spec.
  - Global features configured via `dataset.global_features` and read post-pooling when `model.use_global_features_after_pooling` is True.
  - Labels configured implicitly: code expects `LABELS/GLOBAL` dataset in H5 with binary labels; `get_sb_labels` uses H5 path `LABELS:GLOBAL` via DataHelpers.get_feature_from_h5.
  - Scalers: `src/data/DataScaler.py` exposes named scalers (Log, SinCos, PID, Standard, MinMax, String). `TransformerDataModule._fit_scaler_state` fits Standard/MinMax scalers on train split and stores `self.scaler_state` used by `_apply_scaler`.
  - Hardcoded S/B assumptions: labels are binary (0/1) and many routines (Performance) validate labels are {0,1}. config.train.loss defaults to 'bce_logits' in transformer.yaml but code doesn't use that string directly — the model hardcodes BCEWithLogitsLoss.
  - Config fields to reuse for regression: dataset.observables, dataset.global_features, dataset.max_jets/max_leptons, dataset.use_global_token, dataset.target (to add later), model.pooling, model.use_global_features_after_pooling.

- Prediction/export: src/utils/Predict.py
  - Predictions generated in `_score_dataloader` which calls model forward for each batch and applies `torch.sigmoid(logits)` to produce `scores` (assumes classification logits).
  - Output format: Pandas DataFrame with columns `PREDICTION_COLUMNS = ["score","label","sample","path","event_index"]` and saved as CSV.
  - Assumes classification: uses sigmoid on logits and `label` is integer stored in batch; `score` is bounded [0,1].
  - Where to save regression predictions later: extend CSV columns to include predicted target columns plus their unscaled values and truth targets if present. `predict_sample` / `predict` functions should be adapted to handle multi-dimensional outputs (regression) and to write numeric columns (e.g. `top_lplus_pt_pred`, `top_lplus_pt_true`).
  - Truth saving: datamodule currently does not provide `targets` — we'll need to add `batch["targets"]` to Dataset and collate, then Predict can include them in the output rows.

- Performance/evaluation: src/utils/Performance.py
  - Metrics are classification-specific: score distributions, ROC curves, AUC summary, per-sample ROC.
  - For first regression pass this module can be ignored; later we should add regression metrics (MAE, RMSE, maybe R^2) and simple plots (pred vs true scatter, residual histograms).
  - Minimal regression metrics to add: per-target MAE and RMSE computed on test split; add a `summary_regression.csv` and scatter/residual plots for key targets.

H5 converter (TtbarDiLeptonVyPER.py) audit
- This converter writes H5 groups and datasets under `INPUTS` and `LABELS`.
- `INPUTS` datasets created: `JET`, `ELECTRON`, `MUON`, `GLOBAL` and `LABELS` datasets created: `JET`, `ELECTRON`, `MUON`, `NEUTRINO`.
- The converter writes per-object fields for node_dt: ('e','eta','phi','cos_phi','sin_phi','pt','btag','charge') when btag included; `GLOBAL` includes njet, nelectron, nmuon, met_met, met_phi, met_cosphi, met_sinphi, and optional nBJets_* features.
- Truth branches written by this converter (relevant):
  - neutrino vectors: written into LABELS/NEUTRINO with dtype fields 'px','py','pz' (two neutrinos padded to 2 entries).
  - per-lepton and per-jet *labels* in LABELS/ELECTRON and LABELS/MUON are set (1.0 / 2.0 encode charge sign in this converter for leptons; jets marked 1/2 for b/bbar indices), but the converter does NOT write explicit top or antitop four-vectors.
  - No explicit `LABELS/GLOBAL` dataset is created by this converter (important mismatch with TransformerDataModule which reads `/LABELS/GLOBAL`).
- Lepton association & mapping to `l+` / `l-`: converter sets per-lepton labels using charge (`el_labels = np.where(el_q > 0, 1.0, 2.0)`), so charge information exists and can be used to classify which lepton is positive. However the converter does not create explicit event-level `top_lplus_*` branches.
- Units: converter copies `Jet_e`, `Jet_pt` etc directly from ROOT. The rest of the codebase (configs and plot labels) suggest energies/pt are treated as GeV in user-facing plots; likely GeV but not guaranteed — recommend verifying the upstream ROOT branches to be certain (Root file documentation or header). Mark as "likely GeV, confirm upstream".
- Ambiguities:
  - Naming mismatch: DataModuleTransformer expects `/INPUTS/LEPTON` and `/INPUTS/MET` datasets, while converter writes `ELECTRON` and `MUON` separately and writes `MET` as `Met_pt` into INPUTS? The converter creates separate `ELECTRON` and `MUON` datasets and no dataset named `LEPTON` - the DataModule expects `LEPTON`. This requires a mapping layer or small adapter when using these converter-produced files.
  - Label path mismatch: TransformerDataModule reads `LABELS/GLOBAL` for the event-level S/B label; TtbarDiLeptonVyPER writes `LABELS/JET`, `LABELS/ELECTRON`, `LABELS/MUON`, `LABELS/NEUTRINO` and not `LABELS/GLOBAL`. That indicates the converter is for a different target schema; exercise caution.
  - No explicit top four-vectors: reconstructing top/antitop will need combining lepton + neutrino + jet four-vectors per event; the converter provides necessary primitives (lepton four-vectors, neutrino px/py/pz, and jets with energies) but not per-event matched top four-vectors.

Implementation map (staged changes for later conversion)
Stage 1 — Minimal regression conversion (small, audit-only changes later)
- Goal: Replace classifier head with regressor head producing N continuous outputs, use batch["targets"], Huber loss, validate MAE/RMSE.
- Files / functions to modify:
  - src/models/Transformer.py
    - change `TransformerClassifier.classifier` final Linear to `nn.Linear(classifier_input_dim, N_targets)` and remove final squeeze.
    - change `TransformerModel.__init__` to support `n_targets` from config (e.g. `config.model.get('n_targets', 10)` or derive from `dataset.target.branches` in config later).
    - replace `self.criterion = nn.BCEWithLogitsLoss()` with `self.criterion = nn.SmoothL1Loss()` (Huber) or MSE/L1 depending on config.
    - change `_shared_step` to handle vector targets (`labels = batch['targets'].float()` if present, fallback to `batch['labels']` for compatibility).
    - update validation: compute MAE/RMSE on concatenated predictions/targets and `self.log('val_mae', ...)`, `self.log('val_rmse', ...)`. Remove or guard `val_auc` computation.
  - src/utils/Predict.py
    - `_forward_model` should support multi-dim outputs: for regression, remove sigmoid, return raw predictions; close adaptation to handle batch dict.
    - `_score_dataloader` and predict functions: write predictions DataFrame with one column per target (e.g. `top_lplus_pt_pred`) and include truth columns if `batch['targets']` exists.
  - src/data/DataModuleTransformer.py
    - Add support for building `targets` from H5: new config section `dataset.target.branches` (list or mapping) and a helper `_read_targets(h5_file, event_idx)` that returns an array of shape (n_targets,), and store in dataset `__getitem__` as `targets` torch.tensor.
    - Update `_collate_transformer` to include `targets` if present in items.
    - Update cache payload construction `_build_cache_payload` / `_cache_payload_matches_config` to include `targets` and metadata for target branches and scaling state.
    - Possibly add `_fit_target_scaler_state(train_idx, h5_path)` if target scaling desired (see Stage 3).
  - configs/transformer.yaml and relevant config files
    - Add `dataset.target:` placeholder or example mapping (e.g., `dataset.target.branches: {top_lplus_pt: null, ...}`) and `model.n_targets`.

Stage 2 — Configurable target branch mapping
- Goal: Add `dataset.target.branches` to map target names → H5 branch names, support unit conversion and optional transforms.
- Files to change/add:
  - src/data/DataModuleTransformer.py
    - parse `config.dataset.target.branches` in `TransformerH5Dataset.__init__` and implement a `_target_from_h5` helper that reads specified branch(es) and assembles the target vector in a consistent order.
    - Validate presence of target branches in `_cache_payload_matches_config` metadata.
  - src/data/DataHelpers.py
    - (optional) add utilities for reading arbitrary branches with existing `get_feature_from_h5` patterns; or reuse existing patterns from converter reading code.
  - configs/* YAMLs
    - Add `dataset.target` entries in templates.
  - src/utils/utils.py or new helper module
    - add a helper that maps logical target names (e.g. `top_lplus_pt`) to H5 dataset keys provided by data converter (if needed), and adds unit conversion flags.
- Design notes: support log/angle parametrisations (e.g., store phi as sin/cos) via config flags `dataset.target.transforms`.

Stage 3 — Target scaling
- Goal: compute train-only target mean/std (or robust scale) and apply to model inputs/outputs, unscale for evaluation.
- Files to change:
  - src/data/DataModuleTransformer.py
    - implement `_fit_target_scaler_state` used during setup (mirrors `_fit_scaler_state` for observables). Store `self.target_scaler_state` and use it in `_read_targets` to scale targets before returning dataset item.
    - Add to cache payload metadata and caching logic.
  - src/models/Transformer.py
    - For training, model sees scaled targets; predictions must be unscaled in Predict and Performance for human-readable outputs.
  - src/utils/Predict.py & src/utils/Performance.py
    - Add unscaling step before computing metrics and before writing predicted values to CSV.

Stage 4 — Physics metrics & prediction export
- Goal: reconstruct four-vectors where needed, compute physics-level metrics like m_ttbar, and export predictions/truth.
- Files to change:
  - src/utils/Predict.py
    - include per-event predicted components and unscaled truth; provide options to reconstruct composite variables and save them in CSV.
  - src/utils/Performance.py
    - add regression plots: pred vs truth scatter, residual histograms, and save MAE/RMSE per-target; compute derived physics quantities (e.g., mttbar) per-event using reconstructed 4-vectors.
  - src/data/DataModuleTransformer.py
    - provide accessor methods to return raw object four-vector info in sample scoring mode (already available via datasets but may need consistent ordering/mapping).

Exact files/classes/functions to modify (short list)
- src/models/Transformer.py: TransformerClassifier, TransformerModel, forward/_shared_step, loss & metrics
- src/data/DataModuleTransformer.py: TransformerH5Dataset.__getitem__, _read_label, new _read_targets, _fit_target_scaler_state, _build_cache_payload, _cache_payload_matches_config, _collate_transformer, sample_dataloader metadata
- src/utils/Predict.py: _forward_model, _score_dataloader, predict_sample(s) outputs and CSV columns
- src/utils/Performance.py: add regression metrics and plotting utilities
- configs/transformer.yaml, configs/config_ttbar1L.yaml (examples for dataset.target.branches and model.n_targets)

Validation (commands run)
- Read inspected files with `sed`/file reads (performed during audit).
- Python compile check: `python -m compileall src RecoSBInteractions.py` — succeeded (no syntax errors reported).

Outstanding issues / things to confirm before implementation
- Confirm H5 schema used in practice for training: DataModuleTransformer expects `/INPUTS/LEPTON` and `/INPUTS/MET` and an event-level `/LABELS/GLOBAL` dataset. The converter `TtbarDiLeptonVyPER.py` produces `INPUTS/ELECTRON` and `INPUTS/MUON` and `LABELS/*` but not `LABELS/GLOBAL`. Either the converter output differs from the H5 files already used by this repo, or an adapter/translator is required. Verify which H5 source is the target for regression.
- Confirm units for energy/pt in the ROOT files (likely GeV based on plotting labels), and whether target scaling should convert MeV→GeV.
- Decide target parametrisation: regress (pt, eta, sin_phi, cos_phi, mass) or cartesian four-vector components. Recommend parametrising angles with sin/cos and masses in GeV for stability.

Audit file
- Wrote this report to: /home/leet/TopTransformer/TOP_REGRESSION_AUDIT.md

If you want, I can now:
- add `dataset.target` entries to `configs/transformer.yaml` as a concrete example (no code changes), or
- implement a minimal `batch['targets']` read path in DataModuleTransformer that reads `LABELS/GLOBAL` if present (small change) for later regressions (I will not modify model code yet as requested).

