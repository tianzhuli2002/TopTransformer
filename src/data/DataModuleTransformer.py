# src/data/DataModuleTransformer.py

import logging
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import h5py
import lightning as L
import numpy as np
import torch
from omegaconf import OmegaConf
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from src.data.DataHelpers import build_observable_specs
from src.data.DataScaler import get_transformer_by_name
from src.data.RegressionTargets import (
    fixed_top_mass_value,
    target_components_from_config,
    physical_array_to_training,
    physical_to_training,
    training_to_physical,
    validate_target_config,
)
from src.data.tail_sampler import build_tail_weighted_sampler, log_tail_sampler_diagnostics
from src.data.top_regression_truth import read_truth_mttbar_for_indices
from src.utils.utils import log_memory

logger = logging.getLogger(__name__)

LOG_OFFSET = float(get_transformer_by_name("Log").offset)
TARGET_FIELDS = (
    "top_pt",
    "top_eta",
    "top_phi",
    "top_m",
    "antitop_pt",
    "antitop_eta",
    "antitop_phi",
    "antitop_m",
)

TYPE_IDS = {
    "JET": 0,
    "ELECTRON": 1,
    "MUON": 2,
    "GLOBAL": 3,
}

OBJECT_DEFAULT_IDS = {
    "JET": 1.0,
    "ELECTRON": 2.0,
    "MUON": 3.0,
}

SUPPORTED_OBJECT_VARIABLES = (
    "e",
    "eta",
    "phi",
    "cos_phi",
    "sin_phi",
    "pt",
    "btag",
    "charge",
    "id",
    "is_valid",
)

SUPPORTED_GLOBAL_VARIABLES = (
    "njet",
    "n_jets",
    "nelectron",
    "nmuon",
    "met_met",
    "MET",
    "met_phi",
    "met_cosphi",
    "met_sinphi",
    "nBJets_90",
    "nBJets_85",
    "nBJets_77",
    "nBJets_70",
    "nBJets_65",
    "n_bjets",
    "HT",
    "m_llbb",
    "leading_jet_pt",
    "leading_bjet_pt",
    "dilepton_pt",
    "dilepton_mass",
    "min_m_lb",
    "mean_m_lb",
)

SCALERS_WITH_STATE = {"standard", "minmax"}
CACHE_VERSION = 3


def _safe_cache_name(text):
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(text))


def _plain_config_value(value):
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _normalise_target_cache_metadata(metadata):
    metadata = dict(_plain_config_value(metadata or {}))
    target_cfg = metadata.get("target")
    if isinstance(target_cfg, dict) and "scaler" not in target_cfg:
        target_cfg = dict(target_cfg)
        target_cfg["scaler"] = "standard"
        metadata["target"] = target_cfg
    if "target_scale_enabled" not in metadata and "target_scale" in metadata:
        metadata["target_scale_enabled"] = metadata.get("target_scale")
    if "target_scale" not in metadata and "target_scale_enabled" in metadata:
        metadata["target_scale"] = metadata.get("target_scale_enabled")
    if "target_scaler_type" not in metadata and metadata.get("target_scale_enabled") is not None:
        metadata["target_scaler_type"] = "standard"
    if "target_center" not in metadata and "target_mean" in metadata:
        metadata["target_center"] = metadata.get("target_mean")
    if "target_scale_values" not in metadata and "target_std" in metadata:
        metadata["target_scale_values"] = metadata.get("target_std")
    if "target_mean" not in metadata and "target_center" in metadata:
        metadata["target_mean"] = metadata.get("target_center")
    if "target_std" not in metadata and "target_scale_values" in metadata:
        metadata["target_std"] = metadata.get("target_scale_values")
    if "target_basis" not in metadata and "target_training_parameterisation" in metadata:
        metadata["target_basis"] = metadata.get("target_training_parameterisation")
    if "target_dim" not in metadata and "target_output_dim" in metadata:
        metadata["target_dim"] = metadata.get("target_output_dim")
    return metadata


def _h5_schema_summary(h5_path, paths):
    summary = {}
    with h5py.File(str(h5_path), "r") as h5_file:
        for path in paths:
            if path not in h5_file:
                summary[path] = None
                continue
            ds = h5_file[path]
            summary[path] = {
                "shape": tuple(int(v) for v in ds.shape),
                "dtype": str(ds.dtype),
                "dtype_names": list(ds.dtype.names or ()),
            }
    return summary


def _stable_json_hash(value, length=12):
    encoded = json.dumps(_plain_config_value(value), sort_keys=True, default=str).encode()
    return hashlib.sha1(encoded).hexdigest()[:length]


def _indices_hash(indices):
    indices = np.asarray(indices, dtype=np.int64)
    return hashlib.sha1(indices.tobytes()).hexdigest()[:16]


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if OmegaConf.is_config(value):
        return list(OmegaConf.to_container(value, resolve=True))
    return list(value)


def _normalise_inputs_name(value):
    return str(value).strip().upper()


def _observable_specs(cfg):
    return build_observable_specs(_as_list(cfg.get("observables", None)))


def _find_observable(cfg, inputs_name):
    target = _normalise_inputs_name(inputs_name)
    for spec in _observable_specs(cfg):
        if _normalise_inputs_name(spec.get("INPUTS", "")) == target:
            return spec
    return None


def _safe_log(value, eps=LOG_OFFSET):
    value = float(value) if np.isfinite(value) else 0.0
    return np.log(max(value, 0.0) + eps)


def _normalise_scaler_name(scaler_name):
    return str(scaler_name).strip().lower()


def _field(row, name, default=np.nan):
    if row.dtype.names is None or name not in row.dtype.names:
        return default
    return float(row[name])


def _is_valid_object(row):
    return np.isfinite(_field(row, "id")) and np.isfinite(_field(row, "pt")) and _field(row, "pt") > 0.0


def _physical_target_from_row(row):
    return np.asarray([float(row[name]) for name in TARGET_FIELDS], dtype=np.float32)


def _target_is_valid(values):
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape != (8,) or not np.isfinite(arr).all():
        return False
    if (arr[[0, 3, 4, 7]] <= 0).any():
        return False
    if np.isin(arr, [-1.0, -99.0]).any():
        return False
    return True


def _variables_and_scalers(spec, *, inputs_name):
    if spec is None:
        raise ValueError(f"Missing transformer observable spec for INPUTS:{inputs_name}.")

    variables = _as_list(spec.get("variables", spec.get("variable", [])))
    scalers = _as_list(spec.get("scalers", []))
    if len(variables) != len(scalers):
        raise ValueError(
            f"Transformer observable INPUTS:{inputs_name} has {len(variables)} variables "
            f"but {len(scalers)} scalers."
        )

    supported = SUPPORTED_GLOBAL_VARIABLES if inputs_name == "GLOBAL" else SUPPORTED_OBJECT_VARIABLES
    unknown = [name for name in variables if name not in supported]
    if unknown:
        raise ValueError(
            f"Unsupported transformer observable variable(s) for INPUTS:{inputs_name}: {unknown}. "
            f"Supported variables are: {list(supported)}"
        )
    return variables, scalers


def _expanded_feature_names(variables, scalers):
    names = []
    for variable, scaler_name in zip(variables, scalers):
        scaler = _normalise_scaler_name(scaler_name)
        if scaler == "pid":
            names.extend([f"{variable}:pid:{kind}" for kind in ("jet", "electron", "muon", "met")])
        elif scaler == "sincos":
            names.extend([f"{variable}:sin", f"{variable}:cos"])
        else:
            names.append(f"{variable}:{scaler}")
    return names


def _build_token_schema(cfg):
    specs = _observable_specs(cfg)
    if not specs:
        raise ValueError("Regression transformer requires dataset.observables with JET, ELECTRON, MUON, and GLOBAL blocks.")
    if _find_observable(cfg, "LEPTON") is not None:
        raise ValueError("Legacy INPUTS: LEPTON is not supported for top regression. Use separate ELECTRON and MUON blocks.")
    if _find_observable(cfg, "MET") is not None:
        raise ValueError("Separate INPUTS: MET tokens are disabled for top regression. Put MET fields in INPUTS: GLOBAL.")

    requested_inputs = ["JET", "ELECTRON", "MUON", "GLOBAL"]
    source_specs = OrderedDict()
    schema_names = []
    for inputs_name in requested_inputs:
        spec = _find_observable(cfg, inputs_name)
        variables, scalers = _variables_and_scalers(spec, inputs_name=inputs_name)
        expanded_names = _expanded_feature_names(variables, scalers)
        source_specs[inputs_name] = {
            "variables": variables,
            "scalers": scalers,
            "expanded_names": expanded_names,
        }
        for name in expanded_names:
            if name not in schema_names:
                schema_names.append(name)

    schema_index = {name: i for i, name in enumerate(schema_names)}
    for source_spec in source_specs.values():
        source_spec["schema_indices"] = [schema_index[name] for name in source_spec["expanded_names"]]

    return {"schema_names": schema_names, "schema_dim": len(schema_names), "source_specs": source_specs}


def token_feature_dim_from_dataset_cfg(cfg):
    return int(_build_token_schema(cfg)["schema_dim"])


def token_feature_names_from_dataset_cfg(cfg):
    return list(_build_token_schema(cfg)["schema_names"])


def _object_raw_value(row, variable, *, default_id):
    phi = _field(row, "phi", 0.0)
    if variable == "e":
        return _field(row, "e", 0.0)
    if variable == "eta":
        return _field(row, "eta", 0.0)
    if variable == "phi":
        return phi
    if variable == "sin_phi":
        return np.sin(phi)
    if variable == "cos_phi":
        return np.cos(phi)
    if variable == "pt":
        return _field(row, "pt", 0.0)
    if variable == "btag":
        return _field(row, "btag", 0.0)
    if variable == "charge":
        return _field(row, "charge", 0.0)
    if variable == "id":
        return _field(row, "id", default_id)
    if variable == "is_valid":
        return 1.0
    raise ValueError(f"Unsupported object variable: {variable}")


def _stateless_scale(value, scaler_name):
    scaler = _normalise_scaler_name(scaler_name)
    value = float(value) if np.isfinite(value) else 0.0
    if scaler in {"none", "passthrough"}:
        return [value]
    if scaler == "log":
        return [_safe_log(value)]
    if scaler in {"sincos", "pid"} or scaler.startswith("x"):
        transformed = get_transformer_by_name(scaler).transform(np.asarray([[value]], dtype=np.float32))
        return np.asarray(transformed, dtype=np.float32).reshape(-1).tolist()
    return None


class TransformerH5Dataset(Dataset):
    def __init__(
        self,
        h5_path,
        cfg,
        indices,
        *,
        scaler_state=None,
        target_mean=None,
        target_std=None,
        require_targets=True,
    ):
        self.h5_path = str(h5_path)
        self.config = cfg
        self.indices = np.asarray(indices, dtype=np.int64)
        self.scaler_state = scaler_state or {}
        self.target_mean = None if target_mean is None else np.asarray(target_mean, dtype=np.float32)
        self.target_std = None if target_std is None else np.asarray(target_std, dtype=np.float32)
        self.require_targets = bool(require_targets)
        self._files = {}

        schema = _build_token_schema(cfg)
        self.token_feature_dim = int(schema["schema_dim"])
        self.source_specs = schema["source_specs"]

        with h5py.File(self.h5_path, "r") as h5_file:
            self.has_targets = "/TARGETS/TOP" in h5_file
            if self.require_targets and not self.has_targets:
                raise ValueError(f"Training/validation/test require targets, but /TARGETS/TOP is missing in {self.h5_path}.")
            self.widths = {
                "JET": min(self._configured_particles("JET", cfg.get("max_jets", 10)), h5_file["/INPUTS/JET"].shape[1]),
                "ELECTRON": min(
                    self._configured_particles("ELECTRON", cfg.get("max_electrons", 2)),
                    h5_file["/INPUTS/ELECTRON"].shape[1],
                ),
                "MUON": min(self._configured_particles("MUON", cfg.get("max_muons", 2)), h5_file["/INPUTS/MUON"].shape[1]),
            }

    def _configured_particles(self, inputs_name, fallback):
        spec = _find_observable(self.config, inputs_name)
        return int(spec.get("num_particles", fallback))

    def __len__(self):
        return len(self.indices)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_files"] = {}
        return state

    def _h5_file(self):
        if self.h5_path not in self._files:
            self._files[self.h5_path] = h5py.File(self.h5_path, "r")
        return self._files[self.h5_path]

    def close(self):
        for h5_file in self._files.values():
            h5_file.close()
        self._files = {}

    def __getitem__(self, item):
        event_idx = int(self.indices[item])
        h5_file = self._h5_file()
        inputs = h5_file["/INPUTS"]
        objects = {
            "JET": inputs["JET"][event_idx, : self.widths["JET"]],
            "ELECTRON": inputs["ELECTRON"][event_idx, : self.widths["ELECTRON"]],
            "MUON": inputs["MUON"][event_idx, : self.widths["MUON"]],
        }
        tokens, type_ids, padding_mask = self._build_tokens(h5_file, event_idx, objects)

        item_dict = {
            "tokens": torch.tensor(tokens, dtype=torch.float32),
            "type_ids": torch.tensor(type_ids, dtype=torch.long),
            "padding_mask": torch.tensor(padding_mask, dtype=torch.bool),
            "event_index": torch.tensor(event_idx, dtype=torch.long),
        }
        if self.has_targets:
            physical = _physical_target_from_row(h5_file["/TARGETS/TOP"][event_idx])
            unscaled = physical_to_training(
                physical,
                self.config.target.get("training_parameterisation", "logpt_eta_sincos_logm"),
                eps=float(self.config.target.get("eps", 1.0e-6)),
                fixed_top_mass=fixed_top_mass_value(self.config.get("target", {})),
            ).astype(np.float32)
            targets = unscaled.copy()
            if bool(self.config.target.get("scale", False)):
                targets = (targets - self.target_mean) / self.target_std
            item_dict["targets"] = torch.tensor(targets, dtype=torch.float32)
            item_dict["targets_unscaled"] = torch.tensor(unscaled, dtype=torch.float32)
            item_dict["targets_physical"] = torch.tensor(physical, dtype=torch.float32)
            item_dict["target_center"] = torch.tensor(self.target_mean, dtype=torch.float32)
            item_dict["target_scale_values"] = torch.tensor(self.target_std, dtype=torch.float32)
            item_dict["target_mean"] = torch.tensor(self.target_mean, dtype=torch.float32)
            item_dict["target_std"] = torch.tensor(self.target_std, dtype=torch.float32)
        return item_dict

    def _build_tokens(self, h5_file, event_idx, objects):
        return self._build_tokens_from_loaded(h5_file["/INPUTS/GLOBAL"][event_idx], objects)

    def _build_tokens_from_loaded(self, global_row, objects):
        n_tokens = self.widths["JET"] + self.widths["ELECTRON"] + self.widths["MUON"] + 1
        tokens = np.zeros((n_tokens, self.token_feature_dim), dtype=np.float32)
        type_ids = np.zeros(n_tokens, dtype=np.int64)
        padding_mask = np.ones(n_tokens, dtype=bool)

        cursor = 0
        for source_name in ("JET", "ELECTRON", "MUON"):
            for row in objects[source_name]:
                if _is_valid_object(row):
                    tokens[cursor] = self._object_token(source_name, row)
                    type_ids[cursor] = TYPE_IDS[source_name]
                    padding_mask[cursor] = False
                cursor += 1

        tokens[cursor] = self._global_token_from_row(global_row, objects)
        type_ids[cursor] = TYPE_IDS["GLOBAL"]
        padding_mask[cursor] = False
        return tokens, type_ids, padding_mask

    def _object_token(self, source_name, row):
        spec = self.source_specs[source_name]
        token = np.zeros(self.token_feature_dim, dtype=np.float32)
        cursor = 0
        for variable, scaler in zip(spec["variables"], spec["scalers"]):
            raw = _object_raw_value(row, variable, default_id=OBJECT_DEFAULT_IDS[source_name])
            encoded = self._apply_scaler(raw, scaler, group=source_name, variable=variable)
            width = len(encoded)
            token[spec["schema_indices"][cursor : cursor + width]] = encoded
            cursor += width
        return np.nan_to_num(token, nan=0.0, posinf=0.0, neginf=0.0)

    def _global_token(self, h5_file, event_idx, objects):
        return self._global_token_from_row(h5_file["/INPUTS/GLOBAL"][event_idx], objects)

    def _global_token_from_row(self, row, objects):
        spec = self.source_specs["GLOBAL"]
        token = np.zeros(self.token_feature_dim, dtype=np.float32)
        cursor = 0
        for variable, scaler in zip(spec["variables"], spec["scalers"]):
            raw = self._global_value(row, variable, objects)
            encoded = self._apply_scaler(raw, scaler, group="GLOBAL", variable=variable)
            width = len(encoded)
            token[spec["schema_indices"][cursor : cursor + width]] = encoded
            cursor += width
        return np.nan_to_num(token, nan=0.0, posinf=0.0, neginf=0.0)

    def _global_value(self, row, variable, objects):
        if row.dtype.names is not None and variable in row.dtype.names:
            value = float(row[variable])
            if np.isfinite(value):
                return value
        if variable == "njet":
            return float(sum(_is_valid_object(row) for row in objects["JET"]))
        if variable == "n_jets":
            return float(sum(_is_valid_object(row) for row in objects["JET"]))
        if variable == "nelectron":
            return float(sum(_is_valid_object(row) for row in objects["ELECTRON"]))
        if variable == "nmuon":
            return float(sum(_is_valid_object(row) for row in objects["MUON"]))
        if variable == "MET":
            return self._global_value(row, "met_met", objects)
        if variable == "n_bjets":
            return self._global_value(row, "nBJets_77", objects)
        if variable == "HT":
            total = 0.0
            for group in ("JET", "ELECTRON", "MUON"):
                for object_row in objects[group]:
                    if _is_valid_object(object_row):
                        total += max(_field(object_row, "pt", 0.0), 0.0)
            total += max(self._global_value(row, "met_met", objects), 0.0)
            return total
        if variable == "leading_jet_pt":
            pts = [_field(object_row, "pt", 0.0) for object_row in objects["JET"] if _is_valid_object(object_row)]
            return float(max(pts)) if pts else 0.0
        if variable == "leading_bjet_pt":
            tagged = [
                _field(object_row, "pt", 0.0)
                for object_row in objects["JET"]
                if _is_valid_object(object_row) and _field(object_row, "btag", 0.0) > 0.0
            ]
            return float(max(tagged)) if tagged else 0.0
        return 0.0

    def _apply_scaler(self, value, scaler_name, *, group, variable):
        stateless = _stateless_scale(value, scaler_name)
        if stateless is not None:
            return stateless
        scaler = _normalise_scaler_name(scaler_name)
        state = self.scaler_state.get(group, {}).get(variable, {}).get(scaler, None)
        value = float(value) if np.isfinite(value) else 0.0
        if scaler == "standard":
            return [value] if state is None else [(value - state["mean"]) / state["scale"]]
        if scaler == "minmax":
            return [value] if state is None else [(value - state["min"]) / state["range"]]
        raise ValueError(f"Unsupported transformer scaler '{scaler_name}' for {group}:{variable}.")


class CachedTransformerDataset(Dataset):
    def __init__(self, cache_payload, positions):
        self.cache_payload = cache_payload
        self.positions = np.asarray(positions, dtype=np.int64)

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, item):
        pos = int(self.positions[item])
        result = {
            "tokens": self.cache_payload["tokens"][pos],
            "type_ids": self.cache_payload["type_ids"][pos],
            "padding_mask": self.cache_payload["padding_mask"][pos],
            "event_index": self.cache_payload["indices"][pos],
        }
        if "targets" in self.cache_payload:
            result["targets"] = self.cache_payload["targets"][pos]
            result["targets_unscaled"] = self.cache_payload["targets_unscaled"][pos]
            result["targets_physical"] = self.cache_payload["targets_physical"][pos]
            result["target_center"] = self.cache_payload.get("target_center", self.cache_payload["target_mean"])
            result["target_scale_values"] = self.cache_payload.get("target_scale_values", self.cache_payload["target_std"])
            result["target_mean"] = self.cache_payload["target_mean"]
            result["target_std"] = self.cache_payload["target_std"]
        return result


def _collate_transformer(batch):
    collated = {
        "tokens": torch.stack([item["tokens"] for item in batch]),
        "type_ids": torch.stack([item["type_ids"] for item in batch]),
        "padding_mask": torch.stack([item["padding_mask"] for item in batch]),
        "event_index": torch.stack([item["event_index"] for item in batch]),
    }
    if "targets" in batch[0]:
        for key in ("targets", "targets_unscaled", "targets_physical", "target_center", "target_scale_values", "target_mean", "target_std"):
            collated[key] = torch.stack([item[key] for item in batch])
    return collated


class TransformerDataModule(L.LightningDataModule):
    def __init__(self, config):
        super().__init__()
        self.full_config = config
        self.config = config.dataset
        self.h5_path = self.config.get("input_h5_path", self.config.get("train_set", None))
        self.random_seed = int(config.general.seed)
        self.is_setup = False
        self.scaler_state = {}
        self.target_mean = None
        self.target_std = None
        self.cache_payload = None
        self.cache_path = None
        self.cache_manifest_path = None
        self.predict_dataset = None
        self.predict_indices = None
        self.train_sampler = None

    def _target_parameterisation(self):
        return str(self.config.target.get("training_parameterisation", "logpt_eta_sincos_logm")).strip().lower()

    def _target_scaler_type(self):
        return str(self.config.target.get("scaler", "standard")).strip().lower()

    def _target_components(self):
        return target_components_from_config(self.config.get("target", {}))

    def _target_dim(self):
        return len(self._target_components())

    def _fixed_top_mass(self):
        return fixed_top_mass_value(self.config.get("target", {}))

    def setup(self, stage=None):
        if self.is_setup:
            return
        self.is_setup = True
        start = time.perf_counter()
        log_memory("datamodule setup start", logger)

        self._validate_config()
        mode = str(self.full_config.general.get("mode", "train")).lower()
        if stage == "predict" or mode == "predict":
            self._setup_predict()
            logger.info("TransformerDataModule predict setup completed in %.2f s.", time.perf_counter() - start)
            log_memory("datamodule predict setup end", logger)
            return

        token_names = token_feature_names_from_dataset_cfg(self.config)
        token_dim = token_feature_dim_from_dataset_cfg(self.config)

        require_targets = True
        with h5py.File(self.h5_path, "r") as h5_file:
            self._validate_h5_schema(h5_file, require_targets=require_targets)
            n_events = h5_file["/INPUTS/JET"].shape[0]
            groups = sorted(h5_file.keys())
            has_targets = str(self.config.target.get("path", "/TARGETS/TOP")) in h5_file
            self._log_target_diagnostics(h5_file)

        indices = np.arange(n_events, dtype=np.int64)
        limit_events = self.config.get("limit_events", None)
        if limit_events is not None and int(limit_events) < n_events:
            rng = np.random.default_rng(self.random_seed)
            indices = rng.permutation(indices)[: int(limit_events)]

        positions = np.arange(len(indices), dtype=np.int64)
        train_pos, temp_pos = train_test_split(
            positions,
            test_size=float(self.config.get("test_size", 0.1)),
            random_state=self.random_seed,
            shuffle=True,
        )
        val_pos, test_pos = train_test_split(
            temp_pos,
            test_size=0.5,
            random_state=self.random_seed,
            shuffle=True,
        )

        selected_indices = indices
        self.train_indices = selected_indices[train_pos]
        self.val_indices = selected_indices[val_pos]
        self.test_indices = selected_indices[test_pos]
        self.scaler_state = self._fit_scaler_state(self.train_indices)
        if has_targets:
            self.target_mean, self.target_std = self._fit_target_scaling(self.train_indices)
        else:
            if bool(self.config.target.get("scale", False)):
                logger.warning(
                    "Prediction H5 has no targets, so target scaling cannot be fitted from this file. "
                    "Using dataset.target.mean/std if provided, otherwise identity scaling."
                )
            target_dim = self._target_dim()
            self.target_mean = np.asarray(self.config.target.get("mean", [0.0] * target_dim), dtype=np.float32)
            self.target_std = np.asarray(self.config.target.get("std", [1.0] * target_dim), dtype=np.float32)
            self.target_std = np.maximum(self.target_std, 1.0e-6).astype(np.float32)

        if self._cache_enabled():
            self.cache_payload = self._load_or_build_cache(
                selected_indices,
                require_targets=require_targets,
                has_targets=has_targets,
                cache_context={
                    "limit_events": self.config.get("limit_events", None),
                    "selected_indices_hash": _indices_hash(selected_indices),
                },
            )
            self.train_dataset = CachedTransformerDataset(self.cache_payload, train_pos)
            self.val_dataset = CachedTransformerDataset(self.cache_payload, val_pos)
            self.test_dataset = CachedTransformerDataset(self.cache_payload, test_pos)
        else:
            self.cache_payload = None
            self.train_dataset = self._make_dataset(self.train_indices, require_targets=require_targets)
            self.val_dataset = self._make_dataset(self.val_indices, require_targets=require_targets)
            self.test_dataset = self._make_dataset(self.test_indices, require_targets=require_targets)

        self.train_sampler = self._build_train_sampler_if_enabled()

        logger.info("Transformer H5 path: %s", self.h5_path)
        logger.info("H5 top-level groups found: %s", groups)
        logger.info("Number of selected events: %d/%d", len(indices), n_events)
        logger.info("Token schema names=%s; dim=%d", token_names, token_dim)
        logger.info("Total tokens: %d", self._configured_total_tokens())
        logger.info(
            "Split sizes: train=%d, val=%d, test=%d",
            len(self.train_indices),
            len(self.val_indices),
            len(self.test_indices),
        )
        logger.info(
            "Target scaling scaler=%s center=%s scale=%s",
            self._target_scaler_type(),
            np.array2string(self.target_mean, precision=5),
            np.array2string(self.target_std, precision=5),
        )
        first = self.train_dataset[0]
        target_shape = tuple(first["targets"].shape) if "targets" in first else None
        logger.info(
            "First dataset item shapes: tokens=%s type_ids=%s padding_mask=%s targets=%s",
            tuple(first["tokens"].shape),
            tuple(first["type_ids"].shape),
            tuple(first["padding_mask"].shape),
            target_shape,
        )
        logger.info("TransformerDataModule setup completed in %.2f s.", time.perf_counter() - start)
        log_memory("datamodule setup end", logger)

    def _setup_predict(self):
        predict_h5_path = self.config.get("predict_set", None) or self.config.get("input_h5_path", None)
        if predict_h5_path is None:
            raise ValueError("Predict mode requires dataset.predict_set or dataset.input_h5_path.")
        self.h5_path = str(predict_h5_path)

        if self.config.get("train_set", None):
            logger.warning("Predict mode ignores dataset.train_set; using only dataset.predict_set/input_h5_path.")
        if int(self.config.get("train_num_workers", 0)) or int(self.config.get("val_num_workers", 0)):
            logger.warning(
                "Predict mode does not construct train/val loaders; dataset.train_num_workers=%s and "
                "dataset.val_num_workers=%s are ignored.",
                self.config.get("train_num_workers", 0),
                self.config.get("val_num_workers", 0),
            )

        with h5py.File(self.h5_path, "r") as h5_file:
            self._validate_h5_schema(h5_file, require_targets=False)
            n_events = h5_file["/INPUTS/JET"].shape[0]
            groups = sorted(h5_file.keys())
            has_targets = str(self.config.target.get("path", "/TARGETS/TOP")) in h5_file
            self._log_target_diagnostics(h5_file)

        indices = np.arange(n_events, dtype=np.int64)
        limit_events = self.config.get("limit_events", None)
        if limit_events is not None and int(limit_events) < n_events:
            rng = np.random.default_rng(self.random_seed)
            indices = rng.permutation(indices)[: int(limit_events)]

        self.predict_indices = indices
        self.scaler_state = {}
        self._set_target_scaling_from_config()

        if self._cache_enabled():
            self.cache_payload = self._load_or_build_cache(
                indices,
                require_targets=False,
                has_targets=has_targets,
                cache_context={
                    "limit_events": self.config.get("limit_events", None),
                    "selected_indices_hash": _indices_hash(indices),
                    "split": "predict",
                },
            )
            self.predict_dataset = CachedTransformerDataset(self.cache_payload, np.arange(len(indices), dtype=np.int64))
        else:
            self.cache_payload = None
            self.predict_dataset = self._make_dataset(indices, require_targets=False)

        token_names = token_feature_names_from_dataset_cfg(self.config)
        logger.info("Predict H5 path: %s", self.h5_path)
        logger.info("H5 top-level groups found: %s", groups)
        logger.info("Predict selected events: %d/%d", len(indices), n_events)
        logger.info("Predict dataset instantiated: predict=%d train=0 val=0", len(self.predict_dataset))
        logger.info("Token schema names=%s; dim=%d", token_names, len(token_names))
        logger.info(
            "Predict target scaling scaler=%s center=%s scale=%s",
            self._target_scaler_type(),
            np.array2string(self.target_mean, precision=5),
            np.array2string(self.target_std, precision=5),
        )

    def _set_target_scaling_from_config(self):
        center = self.config.target.get("center", self.config.target.get("mean", None))
        scale = self.config.target.get("scale_values", self.config.target.get("std", None))
        if center is None:
            center = [0.0] * self._target_dim()
        if scale is None:
            scale = [1.0] * self._target_dim()
        self.target_mean = np.asarray(center, dtype=np.float32)
        self.target_std = np.maximum(np.asarray(scale, dtype=np.float32), 1.0e-6).astype(np.float32)
        if self.target_mean.shape != (self._target_dim(),) or self.target_std.shape != (self._target_dim(),):
            raise ValueError(
                f"Configured target scaling shape mismatch for {self._target_parameterisation()}: "
                f"center={self.target_mean.shape} scale={self.target_std.shape} expected=({self._target_dim()},)."
            )

    def _validate_config(self):
        validate_target_config(self.config.get("target", {}))
        if _find_observable(self.config, "GLOBAL") is None:
            raise ValueError("Top regression requires an INPUTS: GLOBAL observable block for the mandatory global token.")
        for name, key in (("JET", "max_jets"), ("ELECTRON", "max_electrons"), ("MUON", "max_muons")):
            spec = _find_observable(self.config, name)
            if spec is None:
                raise ValueError(f"Missing required INPUTS: {name} observable block.")
            configured = int(self.config.get(key, spec.get("num_particles")))
            particles = int(spec.get("num_particles", configured))
            if particles != configured:
                raise ValueError(f"dataset.{key} ({configured}) must match INPUTS:{name} num_particles ({particles}).")

    def _validate_h5_schema(self, h5_file, *, require_targets):
        required = ["/INPUTS/JET", "/INPUTS/ELECTRON", "/INPUTS/MUON", "/INPUTS/GLOBAL"]
        if require_targets:
            required.append(str(self.config.target.get("path", "/TARGETS/TOP")))
        missing = [path for path in required if path not in h5_file]
        if missing:
            raise ValueError(f"H5 file {self.h5_path} is missing required regression datasets: {missing}")
        target_path = str(self.config.target.get("path", "/TARGETS/TOP"))
        if target_path in h5_file:
            names = h5_file[target_path].dtype.names or ()
            missing_fields = [field for field in TARGET_FIELDS if field not in names]
            if missing_fields:
                raise ValueError(f"{target_path} is missing target fields: {missing_fields}")

    def _build_train_sampler_if_enabled(self):
        sampler_cfg = self.full_config.get("train", {}).get("tail_sampler", {})
        if not bool(sampler_cfg.get("enabled", False)):
            return None
        variable = str(sampler_cfg.get("variable", "truth_mttbar")).strip()
        if variable != "truth_mttbar":
            raise ValueError("train.tail_sampler.variable currently supports only 'truth_mttbar'.")
        with h5py.File(self.h5_path, "r") as h5_file:
            truth_mttbar = read_truth_mttbar_for_indices(
                h5_file,
                self.train_indices,
                target_path=str(self.config.target.get("path", "/TARGETS/TOP")),
                chunk_size=int(sampler_cfg.get("chunk_size", self.config.get("cache", {}).get("chunk_size", 100000))),
                eps=float(self.config.target.get("eps", 1.0e-6)),
            )
        sampler, diagnostics = build_tail_weighted_sampler(
            truth_mttbar,
            sampler_cfg.get("bin_edges", [250.0, 600.0, 1000.0, 1500.0, float("inf")]),
            sampler_cfg.get("bin_fractions", [0.50, 0.25, 0.20, 0.05]),
            float(sampler_cfg.get("natural_mixture_fraction", 0.0)),
            bool(sampler_cfg.get("replacement", True)),
            int(sampler_cfg.get("seed", self.random_seed)),
            min_bin_count=int(sampler_cfg.get("min_bin_count", 1)),
            num_samples=len(self.train_dataset),
        )
        log_tail_sampler_diagnostics(diagnostics, prefix="Training tail sampler")
        return sampler

    def _log_target_diagnostics(self, h5_file):
        target_path = str(self.config.target.get("path", "/TARGETS/TOP"))
        if target_path not in h5_file:
            logger.info("No target path found at %s; prediction-only H5 is allowed.", target_path)
            return
        ds = h5_file[target_path]
        logger.info("Target path=%s fields=%s shape=%s", target_path, ds.dtype.names, ds.shape)
        logger.info("Target physical order: %s", list(TARGET_FIELDS))
        logger.info("Target training parameterisation: %s", self._target_parameterisation())
        logger.info("Target training order/components: %s", self._target_components())
        if len(ds) > 0:
            raw = _physical_target_from_row(ds[0])
            training = physical_to_training(
                raw,
                self._target_parameterisation(),
                eps=float(self.config.target.get("eps", 1.0e-6)),
                fixed_top_mass=self._fixed_top_mass(),
            ).astype(np.float32)
            roundtrip = training_to_physical(
                training,
                self._target_parameterisation(),
                eps=float(self.config.target.get("eps", 1.0e-6)),
                fixed_top_mass=self._fixed_top_mass(),
            ).astype(np.float32)
            rtol, atol = (1.0e-5, 1.0e-4)
            if self._target_parameterisation() == "cartesian_logm":
                rtol, atol = (1.0e-4, 1.0e-3)
            compare_idx = [0, 1, 2, 4, 5, 6] if self._fixed_top_mass() is not None else list(range(8))
            if not np.allclose(raw[compare_idx], roundtrip[compare_idx], rtol=rtol, atol=atol):
                raise ValueError(
                    "Target transform round-trip failed for event 0; check target/scaler ordering. "
                    f"raw={raw.tolist()} roundtrip={roundtrip.tolist()}"
                )
            logger.info(
                "Target event0 raw physical=%s training_basis=%s roundtrip_ok=true",
                np.array2string(raw, precision=5),
                np.array2string(training, precision=5),
            )
        diagnostic_limit = int(self.config.target.get("diagnostic_limit", self.config.get("diagnostic_limit", 100000)))
        diagnostic_limit = max(1, min(len(ds), diagnostic_limit))
        for field in TARGET_FIELDS:
            arr = np.asarray(ds[field][:diagnostic_limit], dtype=np.float64)
            finite = np.isfinite(arr)
            logger.info(
                "Target %s first_%d: finite=%.6f min=%.6g max=%.6g mean=%.6g std=%.6g",
                field,
                diagnostic_limit,
                float(finite.mean()),
                float(np.nanmin(arr[finite])) if finite.any() else float("nan"),
                float(np.nanmax(arr[finite])) if finite.any() else float("nan"),
                float(np.nanmean(arr[finite])) if finite.any() else float("nan"),
                float(np.nanstd(arr[finite])) if finite.any() else float("nan"),
            )

    def _configured_particles(self, inputs_name, fallback):
        spec = _find_observable(self.config, inputs_name)
        return int(spec.get("num_particles", fallback))

    def _configured_total_tokens(self):
        return (
            self._configured_particles("JET", self.config.get("max_jets", 10))
            + self._configured_particles("ELECTRON", self.config.get("max_electrons", 2))
            + self._configured_particles("MUON", self.config.get("max_muons", 2))
            + 1
        )

    def _make_dataset(self, indices, *, h5_path=None, require_targets=True):
        return TransformerH5Dataset(
            h5_path or self.h5_path,
            self.config,
            indices,
            scaler_state=self.scaler_state,
            target_mean=self.target_mean,
            target_std=self.target_std,
            require_targets=require_targets,
        )

    def _cache_enabled(self):
        return bool(self.config.get("cache", {}).get("enabled", False))

    def _cache_cfg(self):
        return self.config.get("cache", {}) or {}

    def _has_stateful_observable_scalers(self):
        schema = _build_token_schema(self.config)
        for spec in schema["source_specs"].values():
            if any(_normalise_scaler_name(scaler) in SCALERS_WITH_STATE for scaler in spec["scalers"]):
                return True
        return False

    def _cache_dataset_id(self, h5_path=None):
        dataset_id = self._cache_cfg().get("dataset_id", None)
        if dataset_id is None or str(dataset_id).strip() == "":
            dataset_id = Path(str(h5_path if h5_path is not None else self.h5_path)).stem
        return _safe_cache_name(dataset_id)

    def _cache_naming(self):
        naming = str(self._cache_cfg().get("naming", "simple")).strip().lower()
        if naming not in {"simple", "legacy"}:
            raise ValueError(f"Unsupported dataset.cache.naming={naming!r}; expected 'simple' or 'legacy'.")
        return naming

    def _target_basis_from_cfg(self):
        basis = self._target_parameterisation()
        fixed_mass = self._fixed_top_mass()
        if fixed_mass is not None:
            mass_tag = str(float(fixed_mass)).replace(".", "p")
            basis = f"{basis}_fixedm{mass_tag}"
        scaler_type = self._target_scaler_type()
        if scaler_type != "standard":
            basis = f"{basis}_{scaler_type}"
        return _safe_cache_name(basis)

    def _simple_cache_stem(self, h5_path=None):
        return f"{self._cache_dataset_id(h5_path)}_{self._target_basis_from_cfg()}"

    def _cache_source_h5_path(self):
        source_path = self._cache_cfg().get("source_h5_path", None)
        if source_path is None or str(source_path).strip() == "":
            legacy = self._cache_cfg().get("source_tag", None)
            return None if legacy is None or str(legacy).strip() == "" else str(legacy)
        return str(source_path)

    def _cache_source_file_name(self, h5_path=None):
        source_path = self._cache_source_h5_path()
        return Path(source_path if source_path else str(h5_path if h5_path is not None else self.h5_path)).name

    def _cache_dir(self, h5_path=None):
        cache_dir = self._cache_cfg().get("cache_dir", None)
        if cache_dir is None or str(cache_dir).strip() == "":
            cache_dir = (
                Path(str(h5_path if h5_path is not None else self.h5_path)).parent
                / ".transformer_cache"
                / "top_regression"
            )
        cache_dir = Path(str(cache_dir)).expanduser()
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir

    def _simple_cache_paths(self, h5_path=None):
        cache_path = self._cache_dir(h5_path) / f"{self._simple_cache_stem(h5_path)}.pt"
        return {
            "cache_path": cache_path,
            "manifest_path": Path(str(cache_path) + ".manifest.json"),
            "lock_path": Path(str(cache_path) + ".build.lock"),
        }

    def _h5_size_bytes(self, h5_path=None):
        return int(Path(str(h5_path if h5_path is not None else self.h5_path)).stat().st_size)

    def _cache_metadata(self, selected_indices, *, has_targets, cache_context=None):
        cache_context = cache_context or {}
        token_names = token_feature_names_from_dataset_cfg(self.config)
        h5_path = self.h5_path
        return {
            "cache_version": CACHE_VERSION,
            "dataset_id": self._cache_dataset_id(h5_path),
            "source_file_name": self._cache_source_file_name(h5_path),
            "input_h5_size_bytes": self._h5_size_bytes(h5_path),
            "input_schema": _h5_schema_summary(
                h5_path,
                [
                    "/INPUTS/JET",
                    "/INPUTS/ELECTRON",
                    "/INPUTS/MUON",
                    "/INPUTS/GLOBAL",
                    str(self.config.target.get("path", "/TARGETS/TOP")),
                ],
            ),
            "n_events_total": int(self._n_events_total()),
            "n_events_selected": int(len(selected_indices)),
            "selected_indices_hash": str(cache_context.get("selected_indices_hash", _indices_hash(selected_indices))),
            "split": str(cache_context.get("split", "train_val_test")),
            "random_seed": int(self.random_seed),
            "limit_events": _plain_config_value(cache_context.get("limit_events", self.config.get("limit_events", None))),
            "test_size": float(self.config.get("test_size", 0.2)),
            "max_jets": int(self.config.get("max_jets", 10)),
            "max_electrons": int(self.config.get("max_electrons", 2)),
            "max_muons": int(self.config.get("max_muons", 2)),
            "total_tokens": int(self._configured_total_tokens()),
            "token_schema_names": token_names,
            "token_feature_dim": int(len(token_names)),
            "observables": _plain_config_value(self.config.get("observables", [])),
            "target": _plain_config_value(self.config.get("target", {})),
            "target_path": str(self.config.target.get("path", "/TARGETS/TOP")),
            "target_fields": list(TARGET_FIELDS),
            "target_components": list(self._target_components()),
            "target_basis": self._target_parameterisation(),
            "target_training_parameterisation": self._target_parameterisation(),
            "target_dim": int(self.config.target.get("output_dim", self._target_dim())),
            "target_output_dim": int(self.config.target.get("output_dim", self._target_dim())),
            "target_scale": bool(self.config.target.get("scale", False)),
            "target_scale_enabled": bool(self.config.target.get("scale", False)),
            "target_scaler_type": self._target_scaler_type(),
            "target_center": self.target_mean.tolist() if self.target_mean is not None else None,
            "target_scale_values": self.target_std.tolist() if self.target_std is not None else None,
            "target_mean": self.target_mean.tolist() if self.target_mean is not None else None,
            "target_std": self.target_std.tolist() if self.target_std is not None else None,
            "scaler_state": _plain_config_value(self.scaler_state),
            "has_targets": bool(has_targets),
            "model_output_mode": str(self.full_config.model.get("output_mode", "deterministic")),
            "observable_losses_enabled": [
                name
                for name, section in _plain_config_value(self.full_config.train.get("observable_losses", {}) or {}).items()
                if isinstance(section, dict) and bool(section.get("enabled", False))
            ],
            "cache_chunk_size": int(self.config.get("cache", {}).get("chunk_size", 8192)),
        }

    def _cache_key_metadata(self, metadata):
        """
        Metadata used to name/hash the tensor cache.

        Keep only fields that affect the actual cached tensors. Do not include
        runtime paths, manifest paths, model output mode, trainer settings, or
        anything that should not require rebuilding the dataset cache.
        """
        ignored = {
            "cache_path",
            "manifest_path",
            "runtime_input_h5_path",
            "source_h5_path",
            "model_output_mode",
            "observable_losses_enabled",
        }

        return {
            key: value
            for key, value in dict(metadata).items()
            if key not in ignored
        }

    def _cache_path(self, selected_indices, *, has_targets, cache_context=None):
        cache_cfg = self._cache_cfg()
        mode = str(cache_cfg.get("mode", "disk")).lower()
        if mode != "disk":
            raise ValueError(f"Unsupported transformer cache mode: {mode}")
        metadata = self._cache_metadata(selected_indices, has_targets=has_targets, cache_context=cache_context)
        if self._cache_naming() == "simple":
            return self._simple_cache_paths(self.h5_path)["cache_path"], metadata

        cache_key = _stable_json_hash(self._cache_key_metadata(metadata), length=12)
        source_name = _safe_cache_name(metadata["dataset_id"])
        filename = (
            f"{source_name}"
            f"__tok{metadata['token_feature_dim']}"
            f"__jets{metadata['max_jets']}_el{metadata['max_electrons']}_mu{metadata['max_muons']}"
            f"__target{metadata['target_output_dim']}"
            f"__{metadata['split']}"
            f"__{metadata['n_events_selected']}ev"
            f"__{cache_key}.pt"
        )
        return self._cache_dir(self.h5_path) / filename, metadata

    def _n_events_total(self):
        with h5py.File(self.h5_path, "r") as h5_file:
            return int(h5_file["/INPUTS/JET"].shape[0])

    def _load_or_build_cache(self, selected_indices, *, require_targets, has_targets, cache_context=None):
        cache_cfg = self._cache_cfg()
        cache_path, metadata = self._cache_path(selected_indices, has_targets=has_targets, cache_context=cache_context)
        naming = self._cache_naming()
        cache_key = _stable_json_hash(self._cache_key_metadata(metadata), length=12)
        manifest_path = Path(str(cache_path) + ".manifest.json") if naming == "simple" else cache_path.with_suffix(".json")
        lock_path = Path(str(cache_path) + ".build.lock")
        self.cache_path = cache_path
        self.cache_manifest_path = manifest_path
        force_reload = bool(cache_cfg.get("force_reload", False)) or bool(cache_cfg.get("rebuild", False))
        start = time.perf_counter()

        self._log_cache_summary(
            naming=naming,
            metadata=metadata,
            cache_path=cache_path,
            manifest_path=manifest_path,
            force_reload=force_reload,
            action="using existing" if cache_path.exists() and not force_reload else "building",
        )
        self._log_cache_dir_summary(cache_path.parent)
        log_memory("cache lookup", logger)

        if force_reload:
            for path in (cache_path, manifest_path):
                if path.exists():
                    path.unlink()
                    logger.info("Removed transformer tensor cache file due to force_reload/rebuild: %s", path)
            if lock_path.exists():
                raise RuntimeError(
                    f"Cannot rebuild transformer tensor cache because build lock exists at {lock_path}. "
                    "Another process may be building it. Remove the lock only after confirming it is stale."
                )

        if cache_path.exists():
            payload = self._load_cache_payload(cache_path)
            self._warn_if_manifest_suspicious(manifest_path, metadata)
            ok, reason = self._cache_payload_is_structurally_compatible(
                payload,
                selected_indices,
                metadata,
                require_targets=require_targets,
                predict_relaxed=metadata.get("split") == "predict",
            )
            if ok:
                self._log_loaded_cache_payload(payload)
                logger.info("Loaded compatible transformer tensor cache in %.2f s.", time.perf_counter() - start)
                log_memory("cache load", logger)
                return payload
            if naming == "simple" and not force_reload:
                logger.warning("Simple transformer tensor cache is incompatible: %s. Searching compatible legacy caches.", reason)
                adopted = self._find_compatible_legacy_cache(cache_path.parent, selected_indices, metadata, require_targets=require_targets)
                if adopted is not None:
                    legacy_path, payload = adopted
                    self._adopt_legacy_cache(legacy_path, cache_path, replace=True)
                    self._write_cache_manifest(manifest_path, metadata, cache_key, cache_path=cache_path, cache_naming="simple")
                    logger.info("Found compatible legacy hashed cache; adopting as simple cache: %s -> %s", legacy_path, cache_path)
                    self._log_loaded_cache_payload(payload)
                    log_memory("cache legacy adoption", logger)
                    return payload
            raise RuntimeError(
                f"Transformer tensor cache at {cache_path} is structurally incompatible: {reason}. "
                "Set dataset.cache.force_reload=true or dataset.cache.rebuild=true to rebuild explicitly."
            )

        if naming == "simple" and not force_reload:
            adopted = self._find_compatible_legacy_cache(cache_path.parent, selected_indices, metadata, require_targets=require_targets)
            if adopted is not None:
                legacy_path, payload = adopted
                self._adopt_legacy_cache(legacy_path, cache_path)
                self._write_cache_manifest(manifest_path, metadata, cache_key, cache_path=cache_path, cache_naming="simple")
                self._log_cache_summary(
                    naming=naming,
                    metadata=metadata,
                    cache_path=cache_path,
                    manifest_path=manifest_path,
                    force_reload=force_reload,
                    action="adopting legacy",
                )
                logger.info("Found compatible legacy hashed cache; adopting as simple cache: %s -> %s", legacy_path, cache_path)
                self._log_loaded_cache_payload(payload)
                log_memory("cache legacy adoption", logger)
                return payload

            fallback = self._find_predict_cache_fallback(selected_indices, metadata) if metadata.get("split") == "predict" else None
            if fallback is not None:
                fallback_path, payload = fallback
                self.cache_path = fallback_path
                self.cache_manifest_path = Path(str(fallback_path) + ".manifest.json")
                logger.info("Loaded predict-compatible fallback cache from %s.", fallback_path)
                log_memory("cache fallback load", logger)
                return payload

        lock_fd = self._create_build_lock(lock_path, metadata)
        tmp_path = cache_path.with_suffix(cache_path.suffix + f".tmp.{os.getpid()}")
        try:
            if cache_path.exists():
                payload = self._load_cache_payload(cache_path)
                ok, reason = self._cache_payload_is_structurally_compatible(
                    payload,
                    selected_indices,
                    metadata,
                    require_targets=require_targets,
                    predict_relaxed=metadata.get("split") == "predict",
                )
                if ok:
                    logger.info("Transformer tensor cache appeared while waiting to build; using %s.", cache_path)
                    return payload
                raise RuntimeError(f"Transformer tensor cache appeared but is incompatible: {reason}")

            payload = self._build_cache_payload_chunked(selected_indices, metadata, require_targets=require_targets)
            torch.save(payload, tmp_path)
            os.replace(tmp_path, cache_path)
            self._write_cache_manifest(manifest_path, metadata, cache_key, cache_path=cache_path, cache_naming=naming)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
            self._remove_build_lock(lock_fd, lock_path)
        logger.info("Built transformer tensor cache with %d events in %.2f s at %s.", len(selected_indices), time.perf_counter() - start, cache_path)
        log_memory("cache build", logger)
        return payload

    def _load_cache_payload(self, cache_path):
        try:
            logger.info("Loading top-regression transformer tensor cache from %s.", cache_path)
            return torch.load(cache_path, map_location="cpu", weights_only=False)
        except Exception as exc:
            raise RuntimeError(f"Cannot deserialize transformer tensor cache at {cache_path}: {exc}") from exc

    def _create_build_lock(self, lock_path, metadata):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError as exc:
            raise RuntimeError(
                f"Transformer tensor cache is missing, but build lock exists at {lock_path}. "
                "Another process may be building it. If that process died, inspect and remove the stale lock."
            ) from exc
        lock_payload = {
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "h5_path": str(self.h5_path),
            "cache_stem": self._simple_cache_stem(self.h5_path),
            "target_basis": metadata.get("target_training_parameterisation"),
            "command": " ".join(sys.argv),
        }
        os.write(fd, (json.dumps(lock_payload, indent=2, sort_keys=True) + "\n").encode())
        os.fsync(fd)
        logger.info("Created transformer tensor cache build lock: %s", lock_path)
        return fd

    def _remove_build_lock(self, lock_fd, lock_path):
        try:
            os.close(lock_fd)
        finally:
            try:
                Path(lock_path).unlink()
                logger.info("Removed transformer tensor cache build lock: %s", lock_path)
            except FileNotFoundError:
                pass

    def _log_cache_summary(self, *, naming, metadata, cache_path, manifest_path, force_reload, action):
        logger.info(
            "TopTransformer tensor cache\n"
            "  naming: %s\n"
            "  h5: %s\n"
            "  target_basis: %s\n"
            "  expected target_dim: %s\n"
            "  cache_path: %s\n"
            "  manifest_path: %s\n"
            "  force_reload: %s\n"
            "  action: %s",
            naming,
            self.h5_path,
            metadata.get("target_training_parameterisation"),
            metadata.get("target_output_dim"),
            cache_path,
            manifest_path,
            force_reload,
            action,
        )

    def _log_loaded_cache_payload(self, payload):
        metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
        logger.info(
            "Loaded tensor cache payload: events=%d token_feature_dim=%d target_dim=%s target_components=%s",
            int(payload["tokens"].shape[0]),
            int(payload["tokens"].shape[-1]),
            int(payload["targets"].shape[-1]) if "targets" in payload else "<none>",
            metadata.get("target_components", metadata.get("target", {}).get("components", "<unknown>")),
        )
        if "target_mean" in payload and "target_std" in payload:
            logger.info(
                "Loaded tensor cache target mean=%s std=%s",
                np.array2string(payload["target_mean"].cpu().numpy(), precision=5),
                np.array2string(payload["target_std"].cpu().numpy(), precision=5),
            )

    def _warn_if_manifest_suspicious(self, manifest_path, metadata):
        if not manifest_path.exists():
            logger.warning("Transformer tensor cache manifest is missing: %s", manifest_path)
            return
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception as exc:
            logger.warning("Could not read transformer tensor cache manifest %s: %s", manifest_path, exc)
            return
        checks = (
            ("target_output_dim", metadata.get("target_output_dim")),
            ("token_feature_dim", metadata.get("token_feature_dim")),
            ("target_basis", metadata.get("target_training_parameterisation")),
            ("target_scaler_type", metadata.get("target_scaler_type")),
            ("target_components", metadata.get("target_components")),
        )
        for key, expected in checks:
            if key in manifest and _plain_config_value(manifest.get(key)) != _plain_config_value(expected):
                logger.warning(
                    "Transformer tensor cache manifest differs at %s: manifest=%s current=%s. "
                    "Payload tensors will decide compatibility.",
                    key,
                    manifest.get(key),
                    expected,
                )

    def _find_compatible_legacy_cache(self, cache_dir, selected_indices, metadata, *, require_targets):
        stem = self._simple_cache_stem(self.h5_path)
        patterns = [
            cache_dir / stem,
            cache_dir,
        ]
        candidates = []
        legacy_dir = patterns[0]
        if legacy_dir.exists() and legacy_dir.is_dir():
            candidates.extend(sorted(legacy_dir.glob("*.pt")))
        candidates.extend(sorted(cache_dir.glob(f"{stem}__*.pt")))
        candidates.extend(sorted(cache_dir.glob(f"{metadata['dataset_id']}__*.pt")))

        if len(candidates) < 256:
            for candidate in sorted(cache_dir.glob("**/*.pt")):
                if candidate not in candidates and (candidate.name.startswith(stem) or candidate.name.startswith(metadata["dataset_id"])):
                    candidates.append(candidate)
                if len(candidates) >= 256:
                    break

        for candidate in candidates[:256]:
            if candidate == self.cache_path:
                continue
            try:
                payload = self._load_cache_payload(candidate)
                ok, reason = self._cache_payload_is_structurally_compatible(
                    payload,
                    selected_indices,
                    metadata,
                    require_targets=require_targets,
                    predict_relaxed=metadata.get("split") == "predict",
                )
            except Exception as exc:
                logger.info("Skipping legacy transformer tensor cache %s: %s", candidate, exc)
                continue
            if ok:
                return candidate, payload
            logger.info("Rejected legacy transformer tensor cache %s: %s", candidate, reason)
        return None

    def _adopt_legacy_cache(self, legacy_path, cache_path, *, replace=False):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if cache_path.exists():
            if not replace:
                return
            cache_path.unlink()
        try:
            os.link(legacy_path, cache_path)
            logger.info("Hardlinked legacy transformer tensor cache to simple path.")
            return
        except OSError as exc:
            logger.warning("Could not hardlink legacy cache %s -> %s: %s", legacy_path, cache_path, exc)
        try:
            os.symlink(legacy_path, cache_path)
            logger.info("Symlinked legacy transformer tensor cache to simple path.")
            return
        except OSError as exc:
            logger.warning("Could not symlink legacy cache %s -> %s: %s", legacy_path, cache_path, exc)
        logger.warning("Hardlink and symlink failed; copying legacy cache to simple path. This may take time for large caches.")
        shutil.copy2(legacy_path, cache_path)

    def _find_predict_cache_fallback(self, selected_indices, metadata):
        """Reuse an all-event token cache for prediction even if target scaler metadata differs."""
        pattern = f"{_safe_cache_name(metadata['dataset_id'])}__*.pt"
        for candidate in sorted(self._cache_dir(self.h5_path).glob(pattern)):
            try:
                payload = torch.load(candidate, map_location="cpu", weights_only=False)
                ok, reason = self._cache_payload_is_structurally_compatible(
                    payload,
                    selected_indices,
                    metadata,
                    require_targets=False,
                    predict_relaxed=True,
                )
            except Exception as exc:
                logger.info("Skipping predict cache fallback %s: %s", candidate, exc)
                continue
            if ok:
                logger.info("Predict cache fallback accepted %s.", candidate)
                return candidate, payload
            logger.info("Predict cache fallback rejected %s: %s", candidate, reason)
        return None

    def _metadata_matches(self, actual, expected, *, predict_relaxed=False):
        """
        Check whether a tensor cache is compatible with the current datamodule config.

        Important:
        - Only tensor-structural metadata should be strict.
        - Runtime/model metadata such as model_output_mode must not invalidate a
            dataset cache, because the cached tensors are identical for deterministic
            and flow models.
        """
        always_ignored = {
            # Runtime paths / provenance only.
            "cache_path",
            "manifest_path",
            "runtime_input_h5_path",
            "source_h5_path",

            # Model/training runtime only. Does not change cached tensors.
            "model_output_mode",
            "observable_losses_enabled",
        }

        predict_ignored = set()
        if predict_relaxed:
            predict_ignored.update(
                {
                    "split",
                    "test_size",
                    "random_seed",
                    "target_mean",
                    "target_std",
                    "target_center",
                    "target_scale_values",
                    "target_scale",
                    "target_scale_enabled",
                    "target_scaler_type",
                    "target",
                    "has_targets",
                }
            )

        ignored = always_ignored | predict_ignored

        actual = _normalise_target_cache_metadata(actual)
        expected = _normalise_target_cache_metadata(expected)

        missing = sorted(set(expected) - set(actual) - ignored)
        if missing:
            return False, f"metadata missing keys: {missing}"

        for key, expected_value in expected.items():
            if key in ignored:
                continue

            actual_value = actual.get(key)

            if _plain_config_value(actual_value) != _plain_config_value(expected_value):
                if key in {
                    "target",
                    "target_fields",
                    "target_components",
                    "target_basis",
                    "target_training_parameterisation",
                    "target_dim",
                    "target_output_dim",
                    "target_scale_enabled",
                    "target_scaler_type",
                    "target_center",
                    "target_scale_values",
                    "target_mean",
                    "target_std",
                    "token_schema_names",
                    "token_feature_dim",
                    "observables",
                    "input_schema",
                }:
                    return False, f"scaler/target/token schema mismatch at metadata key {key!r}"

                return False, f"metadata differing key {key!r}"

        return True, "ok"

    def _git_commit(self):
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parents[2],
                check=True,
                capture_output=True,
                text=True,
            )
            return result.stdout.strip()
        except Exception:
            return None

    def _cache_manifest_metadata(self, cache_path, key_metadata, cache_key, *, cache_naming):
        h5_path = Path(str(self.h5_path))
        try:
            h5_stat = h5_path.stat()
            source_h5_size_bytes = int(h5_stat.st_size)
            source_h5_mtime = float(h5_stat.st_mtime)
        except OSError:
            source_h5_size_bytes = None
            source_h5_mtime = None
        return {
            "format": "TopTransformerTensorCache",
            "format_version": 1,
            "cache_version": CACHE_VERSION,
            "cache_naming": cache_naming,
            "cache_key": cache_key,
            "cache_path": str(cache_path),
            "manifest_path": str(Path(str(cache_path) + ".manifest.json") if cache_naming == "simple" else cache_path.with_suffix(".json")),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "hostname": socket.gethostname(),
            "repo": str(Path(__file__).resolve().parents[2]),
            "git_commit": self._git_commit(),
            "h5_path_at_build_time": str(self.h5_path),
            "h5_basename": h5_path.stem,
            "dataset_name": key_metadata.get("dataset_id"),
            "target_basis": key_metadata.get("target_training_parameterisation"),
            "target_scaler_type": key_metadata.get("target_scaler_type"),
            "target_dim": key_metadata.get("target_dim"),
            "target_output_dim": key_metadata.get("target_output_dim"),
            "dataset_id": key_metadata.get("dataset_id"),
            "runtime_input_h5_path": str(self.h5_path),
            "source_h5_path": self._cache_source_h5_path(),
            "source_file_name": key_metadata.get("source_file_name"),
            "source_h5_size_bytes": source_h5_size_bytes,
            "source_h5_mtime": source_h5_mtime,
            "n_events": key_metadata.get("n_events_selected"),
            "n_events_total": key_metadata.get("n_events_total"),
            "n_events_selected": key_metadata.get("n_events_selected"),
            "widths": {
                "JET": key_metadata.get("max_jets"),
                "ELECTRON": key_metadata.get("max_electrons"),
                "MUON": key_metadata.get("max_muons"),
            },
            "observables": key_metadata.get("observables"),
            "token_schema_names": key_metadata.get("token_schema_names"),
            "token_feature_dim": key_metadata.get("token_feature_dim"),
            "target_path": key_metadata.get("target_path"),
            "target_fields": key_metadata.get("target_fields"),
            "target_components": key_metadata.get("target_components"),
            "target_scale_enabled": key_metadata.get("target_scale"),
            "target_scale_values": key_metadata.get("target_scale_values"),
            "target_center": key_metadata.get("target_center"),
            "target_mean": key_metadata.get("target_mean"),
            "target_std": key_metadata.get("target_std"),
            "selected_indices_hash": key_metadata.get("selected_indices_hash"),
            "split": key_metadata.get("split"),
            "limit_events": key_metadata.get("limit_events"),
            "cache_chunk_size": key_metadata.get("cache_chunk_size"),
            "model_output_mode": key_metadata.get("model_output_mode"),
            "observable_losses_enabled": key_metadata.get("observable_losses_enabled"),
            "input_h5_size_bytes": key_metadata.get("input_h5_size_bytes"),
            "input_schema": key_metadata.get("input_schema"),
        }

    def _write_cache_manifest(self, manifest_path, metadata, cache_key, *, cache_path, cache_naming):
        manifest = self._cache_manifest_metadata(cache_path, metadata, cache_key, cache_naming=cache_naming)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n")
        logger.info("Wrote top-regression transformer cache manifest to %s.", manifest_path)
        return manifest_path

    @staticmethod
    def _log_cache_dir_summary(cache_dir):
        try:
            files = [path for path in Path(cache_dir).glob("**/*") if path.is_file()]
            total_bytes = sum(path.stat().st_size for path in files)
            logger.info("Top-regression cache dir summary: %s files=%d size=%.3f GB", cache_dir, len(files), total_bytes / 1.0e9)
        except OSError as exc:
            logger.warning("Could not summarize top-regression cache directory %s: %s", cache_dir, exc)

    def _cache_payload_is_structurally_compatible(self, payload, selected_indices, metadata, *, require_targets, predict_relaxed=False):
        try:
            tokens = payload["tokens"]
            type_ids = payload["type_ids"]
            padding_mask = payload["padding_mask"]
            indices = payload["indices"]
            payload_metadata = payload.get("metadata", {})
        except (TypeError, KeyError) as exc:
            return False, f"missing payload key: {exc}"

        if len(tokens.shape) != 3:
            return False, f"tokens shape must be rank-3, got {tuple(tokens.shape)}"
        if int(tokens.shape[1]) != self._configured_total_tokens():
            return False, f"token count {int(tokens.shape[1])} != expected {self._configured_total_tokens()}"
        if int(tokens.shape[2]) != int(metadata["token_feature_dim"]):
            return False, f"token feature dimension {int(tokens.shape[2])} != expected {metadata['token_feature_dim']}"
        if tokens.dtype != torch.float32:
            return False, f"tokens dtype {tokens.dtype} != torch.float32"

        n_events = int(tokens.shape[0])
        if n_events != len(selected_indices):
            return False, f"event count {n_events} != selected event count {len(selected_indices)}"
        if tuple(type_ids.shape) != (n_events, int(tokens.shape[1])) or type_ids.dtype != torch.long:
            return False, "type_ids shape or dtype is invalid"
        if tuple(padding_mask.shape) != (n_events, int(tokens.shape[1])) or padding_mask.dtype != torch.bool:
            return False, "padding_mask shape or dtype is invalid"
        if tuple(indices.shape) != (n_events,) or indices.dtype != torch.long:
            return False, "indices shape or dtype is invalid"
        if not torch.equal(indices.cpu(), torch.as_tensor(selected_indices, dtype=torch.long)):
            return False, "selected event indices differ"

        payload_components = payload_metadata.get("target_components")
        if payload_components is not None and list(payload_components) != list(metadata["target_components"]):
            return False, f"target components {payload_components} != expected {metadata['target_components']}"
        payload_target_dim = payload_metadata.get("target_output_dim")
        if payload_target_dim is not None and int(payload_target_dim) != int(metadata["target_output_dim"]):
            return False, f"target metadata dim {payload_target_dim} != expected {metadata['target_output_dim']}"

        if require_targets:
            target_dim = int(metadata["target_output_dim"])
            for key, shape, dtype in (
                ("targets", (n_events, target_dim), torch.float32),
                ("targets_unscaled", (n_events, target_dim), torch.float32),
                ("targets_physical", (n_events, 8), torch.float32),
                ("target_mean", (target_dim,), torch.float32),
                ("target_std", (target_dim,), torch.float32),
            ):
                if key not in payload:
                    return False, f"missing target payload key {key}"
                if tuple(payload[key].shape) != shape or payload[key].dtype != dtype:
                    return False, f"{key} shape or dtype is invalid"
            for key in ("target_center", "target_scale_values"):
                if key in payload and (tuple(payload[key].shape) != (target_dim,) or payload[key].dtype != torch.float32):
                    return False, f"{key} shape or dtype is invalid"
        ok, reason = self._metadata_matches(payload_metadata, metadata, predict_relaxed=predict_relaxed)
        if not ok:
            return ok, reason
        return True, "ok"

    def _build_cache_payload(self, selected_indices, metadata, *, require_targets):
        return self._build_cache_payload_eventwise_reference(selected_indices, metadata, require_targets=require_targets)

    def _build_cache_payload_eventwise_reference(self, selected_indices, metadata, *, require_targets):
        dataset = self._make_dataset(selected_indices, require_targets=require_targets)
        n_events = len(dataset)
        first = dataset[0]
        token_shape = tuple(first["tokens"].shape)
        tokens = torch.empty((n_events, *token_shape), dtype=torch.float32)
        type_ids = torch.empty((n_events, token_shape[0]), dtype=torch.long)
        padding_masks = torch.empty((n_events, token_shape[0]), dtype=torch.bool)

        has_targets = "targets" in first
        if has_targets:
            target_dim = self._target_dim()
            targets = torch.empty((n_events, target_dim), dtype=torch.float32)
            targets_unscaled = torch.empty((n_events, target_dim), dtype=torch.float32)
            targets_physical = torch.empty((n_events, 8), dtype=torch.float32)
        try:
            for idx in range(n_events):
                if idx > 0 and idx % 10000 == 0:
                    logger.info("Transformer cache build progress: %d/%d events.", idx, n_events)
                item = first if idx == 0 else dataset[idx]
                tokens[idx].copy_(item["tokens"])
                type_ids[idx].copy_(item["type_ids"])
                padding_masks[idx].copy_(item["padding_mask"])
                if has_targets:
                    targets[idx].copy_(item["targets"])
                    targets_unscaled[idx].copy_(item["targets_unscaled"])
                    targets_physical[idx].copy_(item["targets_physical"])
        finally:
            dataset.close()

        payload = {
            "indices": torch.as_tensor(selected_indices, dtype=torch.long),
            "tokens": tokens,
            "type_ids": type_ids,
            "padding_mask": padding_masks,
            "metadata": metadata,
        }
        if has_targets:
            payload.update(
                {
                    "targets": targets,
                    "targets_unscaled": targets_unscaled,
                    "targets_physical": targets_physical,
                    "target_center": torch.as_tensor(self.target_mean, dtype=torch.float32),
                    "target_scale_values": torch.as_tensor(self.target_std, dtype=torch.float32),
                    "target_mean": torch.as_tensor(self.target_mean, dtype=torch.float32),
                    "target_std": torch.as_tensor(self.target_std, dtype=torch.float32),
                }
            )
        return payload

    def _cache_chunk_size(self):
        return max(1, int(self.config.get("cache", {}).get("chunk_size", 8192)))

    def _build_cache_payload_chunked(self, selected_indices, metadata, *, require_targets):
        dataset = self._make_dataset(selected_indices, require_targets=require_targets)
        n_events = len(dataset)
        n_tokens = self._configured_total_tokens()
        tokens = torch.empty((n_events, n_tokens, dataset.token_feature_dim), dtype=torch.float32)
        type_ids = torch.empty((n_events, n_tokens), dtype=torch.long)
        padding_masks = torch.empty((n_events, n_tokens), dtype=torch.bool)
        has_targets = bool(dataset.has_targets)
        if has_targets:
            target_dim = self._target_dim()
            targets = torch.empty((n_events, target_dim), dtype=torch.float32)
            targets_unscaled = torch.empty((n_events, target_dim), dtype=torch.float32)
            targets_physical = torch.empty((n_events, 8), dtype=torch.float32)

        chunk_size = self._cache_chunk_size()
        target_path = str(self.config.target.get("path", "/TARGETS/TOP"))
        logger.info(
            "Top-regression chunked cache build: events=%d chunk_size=%d targets=%s.",
            n_events,
            chunk_size,
            has_targets,
        )
        try:
            with h5py.File(self.h5_path, "r") as h5_file:
                inputs = h5_file["/INPUTS"]
                for start_pos in range(0, n_events, chunk_size):
                    stop_pos = min(start_pos + chunk_size, n_events)
                    event_indices = np.asarray(selected_indices[start_pos:stop_pos], dtype=np.int64)
                    order = np.argsort(event_indices, kind="stable")
                    sorted_indices = event_indices[order]
                    restore = np.argsort(order, kind="stable")

                    objects_by_group = {
                        "JET": inputs["JET"][sorted_indices, : dataset.widths["JET"]][restore],
                        "ELECTRON": inputs["ELECTRON"][sorted_indices, : dataset.widths["ELECTRON"]][restore],
                        "MUON": inputs["MUON"][sorted_indices, : dataset.widths["MUON"]][restore],
                    }
                    global_rows = inputs["GLOBAL"][sorted_indices][restore]
                    if has_targets:
                        physical_chunk = np.stack(
                            [np.asarray(h5_file[target_path][field][sorted_indices], dtype=np.float32) for field in TARGET_FIELDS],
                            axis=1,
                        )[restore]
                        unscaled_chunk = physical_array_to_training(
                            physical_chunk,
                            self._target_parameterisation(),
                            eps=float(self.config.target.get("eps", 1.0e-6)),
                            fixed_top_mass=self._fixed_top_mass(),
                        ).astype(np.float32)
                        target_chunk = unscaled_chunk.copy()
                        if bool(self.config.target.get("scale", False)):
                            target_chunk = (target_chunk - self.target_mean) / self.target_std

                    for local_pos in range(len(event_indices)):
                        objects = {
                            group: rows[local_pos]
                            for group, rows in objects_by_group.items()
                        }
                        token_arr, type_arr, mask_arr = dataset._build_tokens_from_loaded(global_rows[local_pos], objects)
                        out_pos = start_pos + local_pos
                        tokens[out_pos].copy_(torch.from_numpy(token_arr))
                        type_ids[out_pos].copy_(torch.from_numpy(type_arr))
                        padding_masks[out_pos].copy_(torch.from_numpy(mask_arr))
                        if has_targets:
                            targets[out_pos].copy_(torch.from_numpy(target_chunk[local_pos]))
                            targets_unscaled[out_pos].copy_(torch.from_numpy(unscaled_chunk[local_pos]))
                            targets_physical[out_pos].copy_(torch.from_numpy(physical_chunk[local_pos]))
                    logger.info("Transformer cache build progress: %d/%d events.", stop_pos, n_events)
        finally:
            dataset.close()

        payload = {
            "indices": torch.as_tensor(selected_indices, dtype=torch.long),
            "tokens": tokens,
            "type_ids": type_ids,
            "padding_mask": padding_masks,
            "metadata": metadata,
        }
        if has_targets:
            payload.update(
                {
                    "targets": targets,
                    "targets_unscaled": targets_unscaled,
                    "targets_physical": targets_physical,
                    "target_center": torch.as_tensor(self.target_mean, dtype=torch.float32),
                    "target_scale_values": torch.as_tensor(self.target_std, dtype=torch.float32),
                    "target_mean": torch.as_tensor(self.target_mean, dtype=torch.float32),
                    "target_std": torch.as_tensor(self.target_std, dtype=torch.float32),
                }
            )
        return payload

    def _fit_scaler_state(self, train_indices):
        if not self._has_stateful_observable_scalers():
            logger.info("No stateful observable scalers configured; skipping observable scaler fit.")
            return {}

        schema = _build_token_schema(self.config)
        values_by_group = {
            group: {
                variable: []
                for variable, scaler in zip(spec["variables"], spec["scalers"])
                if _normalise_scaler_name(scaler) in SCALERS_WITH_STATE
            }
            for group, spec in schema["source_specs"].items()
        }

        with h5py.File(self.h5_path, "r") as h5_file:
            reader = self._make_dataset([], require_targets=False)
            for event_idx in np.sort(np.asarray(train_indices, dtype=np.int64)):
                inputs = h5_file["/INPUTS"]
                objects = {
                    "JET": inputs["JET"][event_idx, : self._configured_particles("JET", self.config.max_jets)],
                    "ELECTRON": inputs["ELECTRON"][event_idx, : self._configured_particles("ELECTRON", self.config.max_electrons)],
                    "MUON": inputs["MUON"][event_idx, : self._configured_particles("MUON", self.config.max_muons)],
                }
                for group in ("JET", "ELECTRON", "MUON"):
                    spec = schema["source_specs"][group]
                    for row in objects[group]:
                        if not _is_valid_object(row):
                            continue
                        for variable, scaler in zip(spec["variables"], spec["scalers"]):
                            if _normalise_scaler_name(scaler) in SCALERS_WITH_STATE:
                                values_by_group[group][variable].append(
                                    _object_raw_value(row, variable, default_id=OBJECT_DEFAULT_IDS[group])
                                )
                spec = schema["source_specs"]["GLOBAL"]
                global_row = h5_file["/INPUTS/GLOBAL"][event_idx]
                for variable, scaler in zip(spec["variables"], spec["scalers"]):
                    if _normalise_scaler_name(scaler) in SCALERS_WITH_STATE:
                        values_by_group["GLOBAL"][variable].append(reader._global_value(global_row, variable, objects))
            reader.close()

        state = {}
        for group, values_by_variable in values_by_group.items():
            state[group] = {}
            scaler_by_variable = {
                variable: _normalise_scaler_name(scaler)
                for variable, scaler in zip(schema["source_specs"][group]["variables"], schema["source_specs"][group]["scalers"])
            }
            for variable, values in values_by_variable.items():
                scaler = scaler_by_variable[variable]
                arr = np.asarray(values, dtype=np.float64)
                arr = arr[np.isfinite(arr)]
                if arr.size == 0:
                    arr = np.asarray([0.0], dtype=np.float64)
                if scaler == "standard":
                    std = float(arr.std())
                    state[group].setdefault(variable, {})[scaler] = {"mean": float(arr.mean()), "scale": max(std, 1.0e-6)}
                elif scaler == "minmax":
                    min_value = float(arr.min())
                    max_value = float(arr.max())
                    state[group].setdefault(variable, {})[scaler] = {
                        "min": min_value,
                        "max": max_value,
                        "range": max(max_value - min_value, 1.0e-6),
                    }
        return state

    def _fit_target_scaling(self, train_indices):
        start = time.perf_counter()
        target_path = str(self.config.target.get("path", "/TARGETS/TOP"))
        sorted_idx = np.sort(np.asarray(train_indices, dtype=np.int64))
        with h5py.File(self.h5_path, "r") as h5_file:
            ds = h5_file[target_path]
            physical = np.stack(
                [np.asarray(ds[field][sorted_idx], dtype=np.float32) for field in TARGET_FIELDS],
                axis=1,
            )
        valid = np.isfinite(physical).all(axis=1)
        valid &= (physical[:, [0, 3, 4, 7]] > 0).all(axis=1)
        valid &= ~np.isin(physical, [-1.0, -99.0]).any(axis=1)
        if not valid.all():
            first_bad = int(sorted_idx[np.flatnonzero(~valid)[0]])
            raise ValueError(f"Invalid target found at event_index={first_bad} in {target_path}.")
        arr = physical_array_to_training(
            physical,
            self._target_parameterisation(),
            eps=float(self.config.target.get("eps", 1.0e-6)),
            fixed_top_mass=self._fixed_top_mass(),
        )
        scaler_type = self._target_scaler_type()
        if scaler_type == "standard":
            mean = arr.mean(axis=0).astype(np.float32)
            std = arr.std(axis=0).astype(np.float32)
        elif scaler_type == "robust_iqr":
            mean = np.median(arr, axis=0).astype(np.float32)
            q25, q75 = np.percentile(arr, [25.0, 75.0], axis=0)
            std = (q75 - q25).astype(np.float32)
        else:
            raise ValueError("dataset.target.scaler must be one of: standard, robust_iqr.")
        std = np.maximum(std, 1.0e-6).astype(np.float32)
        if not bool(self.config.target.get("scale", False)):
            mean = np.zeros_like(mean, dtype=np.float32)
            std = np.ones_like(std, dtype=np.float32)
        probe = arr[: min(128, arr.shape[0])].astype(np.float32)
        restored = ((probe - mean) / std) * std + mean
        if not np.allclose(restored, probe, rtol=1.0e-5, atol=1.0e-5):
            raise ValueError(f"Target {scaler_type} scaling round-trip validation failed.")
        logger.info("Target components: %s", self._target_components())
        logger.info("Fitted %s target scaling from %d events in %.2f s.", scaler_type, len(sorted_idx), time.perf_counter() - start)
        return mean, std

    def unscale_targets(self, values):
        arr = np.asarray(values, dtype=np.float32)
        return arr * self.target_std + self.target_mean

    def sample_dataloader(self, sample_cfg, batch_size=None):
        h5_path = sample_cfg.get("path")
        if h5_path is None:
            raise ValueError("Sample config requires a path.")
        with h5py.File(str(h5_path), "r") as h5_file:
            self._validate_h5_schema(h5_file, require_targets=False)
            n_events = h5_file["/INPUTS/JET"].shape[0]
        selected_indices = np.arange(n_events, dtype=np.int64)
        max_events = sample_cfg.get("max_events", None)
        if max_events is not None:
            selected_indices = selected_indices[: int(max_events)]
        dataset = self._make_dataset(
            selected_indices,
            h5_path=str(h5_path),
            require_targets=False,
        )
        return DataLoader(
            dataset,
            batch_size=int(batch_size or self.config.get("test_batch_size", 1024)),
            shuffle=False,
            collate_fn=_collate_transformer,
            **self._dataloader_kwargs("predict"),
        )

    def predict_dataloader(self):
        if self.predict_dataset is None:
            raise RuntimeError("predict_dataloader() called before predict setup.")
        return DataLoader(
            self.predict_dataset,
            batch_size=int(self.config.get("test_batch_size", 1024)),
            shuffle=False,
            collate_fn=_collate_transformer,
            **self._dataloader_kwargs("predict"),
        )

    def _dataloader_kwargs(self, split):
        if split == "predict":
            num_workers = int(self.config.get("predict_num_workers", self.config.get("test_num_workers", 0)))
        else:
            num_workers = int(self.config.get(f"{split}_num_workers", 0))
        pin_memory = bool(self.config.get("pin_memory", False)) and torch.cuda.is_available()
        if bool(self.config.get("pin_memory", False)) and not pin_memory:
            logger.info("Disabling pin_memory because CUDA is not available in this process.")
        kwargs = {
            "num_workers": num_workers,
            "pin_memory": pin_memory,
        }
        if num_workers > 0:
            kwargs["persistent_workers"] = False if split == "predict" else bool(self.config.get("persistent_workers", False))
            prefetch_factor = self.config.get("prefetch_factor", None)
            if prefetch_factor is not None:
                kwargs["prefetch_factor"] = int(prefetch_factor)
        logger.info(
            "DataLoader[%s]: batch_size=%s num_workers=%d pin_memory=%s persistent_workers=%s prefetch_factor=%s",
            split,
            self.config.get("test_batch_size", None) if split in {"test", "predict"} else self.config.get(f"{split}_batch_size", None),
            num_workers,
            pin_memory,
            kwargs.get("persistent_workers", False),
            kwargs.get("prefetch_factor", None),
        )
        return kwargs

    def train_dataloader(self):
        sampler = self.train_sampler
        return DataLoader(
            self.train_dataset,
            batch_size=int(self.config.train_batch_size),
            shuffle=sampler is None,
            sampler=sampler,
            collate_fn=_collate_transformer,
            **self._dataloader_kwargs("train"),
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=int(self.config.val_batch_size),
            shuffle=False,
            collate_fn=_collate_transformer,
            **self._dataloader_kwargs("val"),
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=int(self.config.test_batch_size),
            shuffle=False,
            collate_fn=_collate_transformer,
            **self._dataloader_kwargs("test"),
        )
