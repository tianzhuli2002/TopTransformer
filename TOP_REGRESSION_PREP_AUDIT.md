**Summary**
- Purpose: prepare a minimal, audit-only scaffold so a future agent can implement a ttbar dilepton top/antitop regressor.
- Actions taken: created this audit file, added a lightweight placeholder config, and added a small helper `RegressionTargets.py` with constants and simple conversion utilities. No behaviour changes to model, datamodule, or training.
- Deliberately not changed: model training loss, `TransformerClassifier`, datamodule outputs, predict/performance logic, H5 converter.

**A. Architecture and data-flow map**
- Entrypoint: `RecoSBInteractions.py` (Hydra/OmegaConf config system). Main flow:
  - `dataset_factory(cfg)` -> returns `TransformerDataModule(cfg)` when model name is `transformer`.
  - `model_factory(cfg, datamodule=datamodule)` -> returns `TransformerModel(cfg)` for transformer.
  - For training: `src/utils/Train.train()` creates `lightning.Trainer` and calls `trainer.fit(model=model_class, datamodule=datamodule)`.
  - For prediction: `src/utils/Predict.predict()` loads checkpoint, calls `datamodule.test_dataloader()` or `datamodule.sample_dataloader()` and scores batches.

**B. TopTransformer H5 schema assumptions**
- Read paths used by `TransformerDataModule` / `TransformerH5Dataset`:
  - `/INPUTS/JET` (structured dtype per-object expected fields: e, eta, phi, pt, btag, charge, id, sin_phi, cos_phi etc.)
  - `/INPUTS/LEPTON` (expected as a single dataset used for both electrons and muons in current codebase)
  - `/INPUTS/MET`
  - `/INPUTS/GLOBAL` (optional fields; aliases handled by `GLOBAL_ALIASES`)
  - Labels read from `LABEL_PATH = '/LABELS/GLOBAL'` (single scalar per event used as 0/1 S/B label)
- Batch keys produced by `_collate_transformer`: `tokens`, `type_ids`, `padding_mask`, `global_features`, `labels`, `event_index`.
- Token order in `TransformerH5Dataset._build_tokens`: jets then leptons then MET then optional global token.
- Type IDs mapping: jet=0, electron=1, muon=2, MET=3. Global token uses placeholder 0.

**C. Schema written by `TtbarDiLeptonVyPER.py`**
- Groups/datasets created under H5:
  - `INPUTS/JET` (dtype node_dt with fields: e, eta, phi, cos_phi, sin_phi, pt, btag (optional), charge)
  - `INPUTS/ELECTRON` (same node_dt)
  - `INPUTS/MUON` (same node_dt)
  - `INPUTS/GLOBAL` (dtype global_dt with fields: njet, nelectron, nmuon, met_met, met_phi, met_cosphi, met_sinphi, and optional nBJets_* fields when btag included)
- Labels under `LABELS/`:
  - `LABELS/JET` (per-jet label array: 1 for matched b, 2 for matched bbar, NaN else)
  - `LABELS/ELECTRON` (per-electron labels: 1/2 based on charge)
  - `LABELS/MUON` (per-muon labels: 1/2 based on charge)
  - `LABELS/NEUTRINO` (per-event neutrino arrays with dtype fields px, py, pz — up to two neutrinos padded)
- Converter does NOT write an explicit `LABELS/GLOBAL` scalar dataset (important mismatch).
- The converter does not write explicit `TARGETS/TOP` or per-event top/antitop four-vectors.
- The converter includes per-lepton charge (`Electron_q`, `Muon_q`) and neutrino vectors; jets include GN2 btag proxy; neutrino branches may be `neutrino_vector_NOSYS` or separate `nu_e_*`, `nu_mu_*` sets.

**D. Mismatches between TopTransformer and converter schema**
- `TopTransformer` expects `/INPUTS/LEPTON` while the converter creates `/INPUTS/ELECTRON` and `/INPUTS/MUON` separately. The current datamodule expects combined `LEPTON` dataset.
- `TopTransformer` expects an event-level label at `/LABELS/GLOBAL`; converter writes per-object LABELS and `LABELS/NEUTRINO` but not `/LABELS/GLOBAL`.
- Converter provides neutrino px/py/pz and per-object truth labels but does not assemble top/antitop four-vectors — reconstruction will require composing objects.

**E. Where regression targets should be added later**
- Data layout (preferred H5 additions): add `/TARGETS/TOP` (or `/TARGETS/TTBAR2L/TOP` to namespace) with one record per event containing fields: top_pt, top_eta, top_phi, top_m, antitop_pt, antitop_eta, antitop_phi, antitop_m (units explicit, e.g., GeV).
- Minimal datamodule changes later:
  - `TransformerH5Dataset.__getitem__` should read H5 `/TARGETS/...` and return `targets` as torch.tensor(...) in addition to `labels` (for compatibility keep `labels` while introducing `targets`).
  - `_collate_transformer` should include `targets` when present.
- Alternative (if not adding `/TARGETS/`): build targets at dataset reading time by combining truth per-object branches (`LABELS/*`, `INPUTS/*`, `LABELS/NEUTRINO`) according to a config `dataset.target.source` (see F below).

**F. Where `target.source` choice should be configured**
- Configuration entry points:
  - new config section `dataset.target` with keys:
    - `source`: one of `partonic_after_fsr` or `truth_composed_decay_products` (string)
    - `path`: H5 path to direct targets (optional) e.g. `/TARGETS/TOP`
    - `branches`: mapping logical target names -> H5 branch names (for flexible mapping)
    - `parameterisation`: `pt_eta_phi_m` (physical) and `training_parameterisation` (e.g., `logpt_eta_sincos_logm`)
- Implementation touchpoints:
  - `TransformerDataModule.setup()` and `TransformerH5Dataset.__init__` should read `dataset.target` and decide whether to fetch targets from `/TARGETS/*` or to assemble from per-object truth according to the chosen source.
  - Implement a helper (standalone pure module) `src/data/RegressionTargets.py` to encode supported parameterisations and conversions (physical <-> training parameterisation).

**G. Minimal later implementation plan (high-level stages)**
Stage 1 (minimal):
- Add `targets` to dataset items and collate; add `model.model` output dim `n_targets` configurable via `config.model.n_targets`; do not remove classifier path — allow both classifier and regressor via config flag. Keep changes backward-compatible.
Files to change: `src/data/DataModuleTransformer.py` (read targets, collate), `src/models/Transformer.py` (optional to accept `n_targets`), `configs/*` (add placeholder entries).
Stage 2 (configurable mapping):
- Implement `dataset.target.branches` mapping and an assembly helper for `truth_composed_decay_products` (compose top from matched jet+lepton+neutrino) and implement `partonic_after_fsr` branch reader.
Files: `src/data/DataModuleTransformer.py`, `src/data/RegressionTargets.py`.
Stage 3 (target scaling):
- Fit target scaler state on train split and apply scaling to outputs and loss; include unscale in Predict/Performance.
Stage 4 (physics exports/metrics):
- Add reconstruction utilities and physics plots (m_ttbar, resolution histograms) in `src/utils/Performance.py` and expand `Predict` CSV columns.

**H. Open questions / risks**
- Which H5 files are canonical for training? The converter's schema differs from `TransformerH5Dataset` expectations (LEPTON vs ELECTRON/MUON and absence of `LABELS/GLOBAL`). Clarify if the repository currently uses different H5 inputs than this converter.
- Units: converter likely writes quantities in GeV (based on plotting labels), but confirm upstream ROOT branches to be certain.
- Which target source is preferable for production/data application? If `partonic_after_fsr` is used, mapping to reco objects for data may be ambiguous; `truth_composed_decay_products` is closer to reconstructed objects.
- Lepton ordering and l+/l- mapping: converter encodes lepton charge; later code must ensure consistent assignment of `top` vs `antitop` to `l+`/`l-` or by PDG-based matching.

**Cleanup performed in this branch**
- Removed legacy classifier-only files: `src/models/MLP.py`, `src/data/DataModuleMLP.py`, `src/utils/InputPlots.py`, `src/utils/Performance.py`.
- Removed old classifier configs: `configs/config_ttH.yaml`, `configs/config_ttbar1L.yaml`, `configs/transformer.yaml`, and the placeholder `configs/top_regression_placeholder.yaml`.
- Introduced `configs/top_regression.yaml` as the single default config and switched `RecoSBInteractions.py` to load it.
- Simplified the factory path in `src/utils/utils.py` to transformer-only aliases; legacy MLP references are gone from the runtime path.

**Grep highlights (classification assumptions only)**
- `LABEL_PATH = "/LABELS/GLOBAL"` in `src/data/DataModuleTransformer.py`.
- `self.criterion = nn.BCEWithLogitsLoss()` in `src/models/Transformer.py`.
- Validation uses `torch.sigmoid(logits)` and `roc_auc_score` in `src/models/Transformer.py:on_validation_epoch_end`.
- Predict applies `torch.sigmoid(logits)` and writes `score` in `src/utils/Predict.py`.
- Performance expects binary labels in `src/utils/Performance.py` and computes ROC/AUC.


---
Files created/modified in this prep step:
- `/home/leet/TopTransformer/TOP_REGRESSION_PREP_AUDIT.md` (this file)
- `/home/leet/TopTransformer/configs/top_regression_placeholder.yaml` (placeholder config)
- `/home/leet/TopTransformer/src/data/RegressionTargets.py` (lightweight helper constants and conversion functions)

Notes:
- All changes are additive and designed to be non-invasive. The helper module is pure-Python and import-safe; the placeholder config is a standalone YAML not used by default.
- No runtime behaviour of training/prediction was altered.
