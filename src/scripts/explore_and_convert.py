import os
import h5py
import numpy as np

def explore_hdf5_file(path, file_name):

    # Explore the HDF5 file
    hyper_style = True
    file_path = os.path.join(path, file_name)
    with h5py.File(file_path, 'r') as f:
        print("Keys in the HDF5 file:")
        for key in f.keys():
            print(f" - {key}")
            try:
                for subkey in f[key].keys():
                    print(f"   - {subkey}")
                    print(f"     Shape: {f[key][subkey].shape}, Dtype: {f[key][subkey].dtype}")
            except:
                print(f" - {key} is not a group")
                # If it's not a group, print its shape and dtype
                print(f"     Shape: {f[key].shape}, Dtype: {f[key].dtype}")
                hyper_style = False
        try:
            class_array = f["LABELS"]["GLOBAL"][:]
        except KeyError:
            class_array = f["CLASS"]["signal"]
            hyper_style = False
        print(f"\nUnique classes in LABELS/GLOBAL: {np.unique(class_array)}")
        print(f"Number of class 0 events: {np.sum(class_array == 0)}")
        print(f"Number of class 1 events: {np.sum(class_array == 1)}")

        return hyper_style

def convert_to_hyper_style(original_file_path, output_file_path):
    target_global_dtype = np.dtype([
        ("njet", np.float32),
        ("nBJets_90", np.float32),
        ("nBJets_85", np.float32),
        ("nBJets_77", np.float32),
        ("nBJets_70", np.float32),
        ("nBJets_65", np.float32),
    ])
    target_object_dtype = np.dtype([
        ("e", np.float32),
        ("eta", np.float32),
        ("phi", np.float32),
        ("pt", np.float32),
        ("btag", np.float32),
        ("charge", np.float32),
        ("id", np.float32),
    ])
    target_widths = {"JET": 20, "LEPTON": 3, "MET": 1}
    chunk_size = 50_000

    def _nan_structured_array(shape, dtype):
        array = np.empty(shape, dtype=dtype)
        for field_name in dtype.names:
            array[field_name].fill(np.nan)
        return array

    def _get_field(structured_array, *field_names, required=True):
        if structured_array.dtype.names is None:
            raise ValueError("Expected a structured array during conversion.")
        for field_name in field_names:
            if field_name in structured_array.dtype.names:
                return np.asarray(structured_array[field_name])
        if required:
            raise KeyError(f"Could not find any of the fields {field_names} in {structured_array.dtype.names}.")
        return None

    def _copy_object_fields(target_array, source_array, source_width, field_map):
        for target_field, source_field_names in field_map.items():
            values = _get_field(source_array, *source_field_names)
            target_array[target_field][:, :source_width] = np.asarray(values, dtype=np.float32)

    with h5py.File(original_file_path, "r") as source_file, h5py.File(output_file_path, "w") as target_file:
        required_keys = ("CLASS", "GLOBAL", "JET", "LEPTON", "MET")
        missing_keys = [key for key in required_keys if key not in source_file]
        if missing_keys:
            raise KeyError(f"Input file is missing required datasets: {missing_keys}")

        class_ds = source_file["CLASS"]
        global_ds = source_file["GLOBAL"]
        jet_ds = source_file["JET"]
        lepton_ds = source_file["LEPTON"]
        met_ds = source_file["MET"]
        source_datasets = {
            "GLOBAL": global_ds,
            "JET": jet_ds,
            "LEPTON": lepton_ds,
            "MET": met_ds,
        }

        n_events = class_ds.shape[0]
        for dataset_name, dataset in (("GLOBAL", global_ds), ("JET", jet_ds), ("LEPTON", lepton_ds), ("MET", met_ds)):
            if dataset.shape[0] != n_events:
                raise ValueError(
                    f"Dataset '{dataset_name}' has {dataset.shape[0]} events, expected {n_events} to match CLASS."
                )
        for dataset_name, target_width in target_widths.items():
            source_width = source_datasets[dataset_name].shape[1]
            if source_width > target_width:
                raise ValueError(
                    f"Dataset '{dataset_name}' has width {source_width}, which exceeds the target width {target_width}."
                )

        inputs_group = target_file.create_group("INPUTS")
        labels_group = target_file.create_group("LABELS")
        input_datasets = {
            "GLOBAL": inputs_group.create_dataset("GLOBAL", shape=(n_events, 1), dtype=target_global_dtype),
            "JET": inputs_group.create_dataset("JET", shape=(n_events, target_widths["JET"]), dtype=target_object_dtype),
            "LEPTON": inputs_group.create_dataset(
                "LEPTON", shape=(n_events, target_widths["LEPTON"]), dtype=target_object_dtype
            ),
            "MET": inputs_group.create_dataset("MET", shape=(n_events, target_widths["MET"]), dtype=target_object_dtype),
        }
        label_datasets = {
            "GLOBAL": labels_group.create_dataset("GLOBAL", shape=(n_events, 1), dtype=np.float64),
            "JET": labels_group.create_dataset(
                "JET", shape=(n_events, target_widths["JET"]), dtype=np.float64, fillvalue=0.0
            ),
            "LEPTON": labels_group.create_dataset(
                "LEPTON", shape=(n_events, target_widths["LEPTON"]), dtype=np.float64, fillvalue=0.0
            ),
            "MET": labels_group.create_dataset(
                "MET", shape=(n_events, target_widths["MET"]), dtype=np.float64, fillvalue=0.0
            ),
        }

        legacy_nbjets = _get_field(global_ds, "Nbjets", "nbjets", required=False)
        missing_threshold_fields = [
            field_name
            for field_name in ("nBJets_90", "nBJets_85", "nBJets_77", "nBJets_70", "nBJets_65")
            if global_ds.dtype.names is None or field_name not in global_ds.dtype.names
        ]
        if missing_threshold_fields and legacy_nbjets is not None:
            print(
                "Using legacy GLOBAL/Nbjets values to populate "
                f"{', '.join(missing_threshold_fields)} during conversion."
            )

        print(f"Converting {n_events} events from {original_file_path} to {output_file_path}")
        for start in range(0, n_events, chunk_size):
            stop = min(start + chunk_size, n_events)
            chunk_len = stop - start
            class_chunk = class_ds[start:stop]
            global_chunk = global_ds[start:stop]
            jet_chunk = jet_ds[start:stop]
            lepton_chunk = lepton_ds[start:stop]
            met_chunk = met_ds[start:stop]

            converted_global = np.zeros((chunk_len, 1), dtype=target_global_dtype)
            converted_global["njet"][:, 0] = np.asarray(
                _get_field(global_chunk, "njet", "Njets"),
                dtype=np.float32,
            ).reshape(chunk_len, -1)[:, 0]
            for field_name in ("nBJets_90", "nBJets_85", "nBJets_77", "nBJets_70", "nBJets_65"):
                values = _get_field(global_chunk, field_name, required=False)
                if values is None:
                    if legacy_nbjets is None:
                        raise KeyError(
                            f"GLOBAL dataset is missing '{field_name}' and no legacy 'Nbjets' fallback is available."
                        )
                    values = _get_field(global_chunk, "Nbjets", "nbjets")
                converted_global[field_name][:, 0] = np.asarray(values, dtype=np.float32).reshape(chunk_len, -1)[:, 0]
            input_datasets["GLOBAL"][start:stop] = converted_global

            converted_jets = _nan_structured_array((chunk_len, target_widths["JET"]), target_object_dtype)
            jet_width = jet_chunk.shape[1]
            if jet_width > 0:
                _copy_object_fields(
                    converted_jets,
                    jet_chunk,
                    jet_width,
                    {
                        "e": ("e",),
                        "eta": ("eta",),
                        "phi": ("phi",),
                        "pt": ("pt",),
                        "btag": ("btag",),
                    },
                )
                jet_valid = np.isfinite(converted_jets["pt"][:, :jet_width]) & (converted_jets["pt"][:, :jet_width] > 0.0)
                converted_jets["charge"][:, :jet_width] = np.where(jet_valid, 0.0, np.nan)
                converted_jets["id"][:, :jet_width] = np.where(jet_valid, 1.0, np.nan)
            input_datasets["JET"][start:stop] = converted_jets

            converted_leptons = _nan_structured_array((chunk_len, target_widths["LEPTON"]), target_object_dtype)
            lepton_width = lepton_chunk.shape[1]
            if lepton_width > 0:
                _copy_object_fields(
                    converted_leptons,
                    lepton_chunk,
                    lepton_width,
                    {
                        "e": ("e",),
                        "eta": ("eta",),
                        "phi": ("phi",),
                        "pt": ("pt",),
                    },
                )
                is_el = _get_field(lepton_chunk, "is_el", required=False)
                is_mu = _get_field(lepton_chunk, "is_mu", required=False)
                if is_el is None:
                    is_el = np.zeros((chunk_len, lepton_width), dtype=np.float32)
                if is_mu is None:
                    is_mu = np.zeros((chunk_len, lepton_width), dtype=np.float32)
                lepton_valid = np.isfinite(converted_leptons["pt"][:, :lepton_width]) & (
                    converted_leptons["pt"][:, :lepton_width] > 0.0
                )
                lepton_ids = np.where(
                    np.asarray(is_el) > 0,
                    2.0,
                    np.where(np.asarray(is_mu) > 0, 3.0, np.nan),
                )
                lepton_ids = np.where(lepton_valid, lepton_ids, np.nan)
                converted_leptons["btag"][:, :lepton_width] = np.where(np.isfinite(lepton_ids), 0.0, np.nan)
                converted_leptons["charge"][:, :lepton_width] = np.where(np.isfinite(lepton_ids), 0.0, np.nan)
                converted_leptons["id"][:, :lepton_width] = lepton_ids.astype(np.float32)
            input_datasets["LEPTON"][start:stop] = converted_leptons

            converted_met = _nan_structured_array((chunk_len, target_widths["MET"]), target_object_dtype)
            met_width = met_chunk.shape[1]
            if met_width > 0:
                met_pt = np.asarray(_get_field(met_chunk, "met", "pt"), dtype=np.float32)
                met_phi = np.asarray(_get_field(met_chunk, "phi"), dtype=np.float32)
                met_valid = np.isfinite(met_pt)
                converted_met["e"][:, :met_width] = met_pt
                converted_met["eta"][:, :met_width] = np.where(met_valid, 0.0, np.nan)
                converted_met["phi"][:, :met_width] = met_phi
                converted_met["pt"][:, :met_width] = met_pt
                converted_met["btag"][:, :met_width] = np.where(met_valid, 0.0, np.nan)
                converted_met["charge"][:, :met_width] = np.where(met_valid, 0.0, np.nan)
                converted_met["id"][:, :met_width] = np.where(met_valid, 4.0, np.nan)
            input_datasets["MET"][start:stop] = converted_met

            labels = np.asarray(_get_field(class_chunk, "signal"), dtype=np.float64).reshape(chunk_len, -1)
            label_datasets["GLOBAL"][start:stop] = labels[:, :1]

            print(f"Converted events: {stop}/{n_events}", end="\r" if stop < n_events else "\n")

def create_parser():
    import argparse

    parser = argparse.ArgumentParser(
        description="Explore and convert HDF5 files to HyPER style."
    )

    parser.add_argument(
        "path",
        type=str,
        help="Directory containing the HDF5 file.",
    )

    parser.add_argument(
        "file_name",
        type=str,
        help="Name of the HDF5 file to explore and potentially convert.",
    )

    parser.add_argument(
        "--convert_path",
        type=str,
        default=None,
        help="Directory where the converted HDF5 file will be saved.",
    )

    return parser.parse_args()

if __name__ == "__main__":
    args = create_parser()
    hyper_style = explore_hdf5_file(args.path, args.file_name)
    # Convert if requested and not already in HyPER style
    if (not hyper_style and args.convert_path is not None):
        print("\nConverting to HyPER style...")
        file_path = os.path.join(args.path, args.file_name)
        output_path = os.path.join(args.convert_path, "hyper_converted_" + args.file_name)
        convert_to_hyper_style(file_path, output_path)
        print(f"Converted file saved to: {output_path}")
    elif not hyper_style:
        print("\nFile is not in HyPER style. But no conversion requested since --convert_path was not provided.")
    else:
        print("\nFile is already in HyPER style. No conversion needed.")
    