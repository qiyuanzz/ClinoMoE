import os
import pickle

import numpy as np
import pandas as pd
import torch
import yaml


def seed_torch(seed=7):
    import random

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_yaml(yaml_path):
    with open(yaml_path, "r") as f:
        return yaml.safe_load(f)


def collate_fn_map(batch):
    if len(batch[0]) == 2:
        data_dicts, label_dicts = zip(*batch)
        include_ids = False
    elif len(batch[0]) == 4:
        data_dicts, label_dicts, case_ids, file_ids = zip(*batch)
        include_ids = True
    else:
        raise ValueError(f"Unexpected batch structure: got {len(batch[0])} elements")

    collated_data = {}
    collated_labels = {}

    if data_dicts and isinstance(data_dicts[0], dict):
        modalities = list(data_dicts[0].keys())
        for modality in modalities:
            modality_data = [sample[modality] for sample in data_dicts if sample[modality] is not None]
            if not modality_data:
                collated_data[modality] = None
            elif isinstance(modality_data[0], torch.Tensor):
                try:
                    collated_data[modality] = torch.stack(modality_data)
                except RuntimeError:
                    collated_data[modality] = modality_data
            else:
                collated_data[modality] = modality_data

    if label_dicts and isinstance(label_dicts[0], dict):
        label_keys = list(label_dicts[0].keys())
        for key in label_keys:
            label_values = [sample[key] for sample in label_dicts]
            try:
                collated_labels[key] = torch.tensor(label_values)
            except ValueError:
                collated_labels[key] = label_values

    if include_ids:
        return collated_data, collated_labels, list(case_ids), list(file_ids)
    return collated_data, collated_labels


def collate_fn_map_list(batch):
    if len(batch[0]) == 2:
        data_dicts, label_dicts = zip(*batch)
        include_ids = False
    elif len(batch[0]) == 4:
        data_dicts, label_dicts, case_ids, file_ids = zip(*batch)
        include_ids = True
    else:
        raise ValueError(f"Unexpected batch structure: got {len(batch[0])} elements")

    collated_data = {}
    collated_labels = {}

    if data_dicts and isinstance(data_dicts[0], dict):
        variable_length_keys = ["wsi", "tissue", "rosie", "loki"]
        modalities = list(data_dicts[0].keys())
        for modality in modalities:
            modality_data = [sample[modality] for sample in data_dicts]
            if modality in variable_length_keys:
                collated_data[modality] = modality_data
            elif modality_data and isinstance(modality_data[0], torch.Tensor):
                try:
                    collated_data[modality] = torch.stack(modality_data)
                except RuntimeError:
                    collated_data[modality] = modality_data
            else:
                collated_data[modality] = modality_data

    if label_dicts and isinstance(label_dicts[0], dict):
        label_keys = list(label_dicts[0].keys())
        for key in label_keys:
            label_values = [sample[key] for sample in label_dicts]
            try:
                collated_labels[key] = torch.tensor(label_values).float()
            except ValueError:
                collated_labels[key] = label_values

    if include_ids:
        return collated_data, collated_labels, list(case_ids), list(file_ids)
    return collated_data, collated_labels


def save_pkl(filename, save_object):
    with open(filename, "wb") as writer:
        pickle.dump(save_object, writer)


def pkl_to_csv(file_path):
    with open(file_path, "rb") as f:
        data = pickle.load(f)

    df = pd.DataFrame(data)
    stats_df = pd.DataFrame({"mean": df.mean(), "std": df.std()}).T
    result_df = pd.concat([df, stats_df], ignore_index=False)
    result_df.to_csv(file_path.replace(".pkl", ".csv"), index=True)

    print("Mean metrics:\n", df.mean())
    print("Std metrics:\n", df.std())


def generateSaveFilename(args):
    def fmt_sci(value):
        return f"{value:.0e}".lower().replace("e-0", "e-")

    modality_string = "_".join(args.modality)
    if args.model_type == "moe_abmil":
        return f"{modality_string}_{args.model_type}_gc_{args.gc}_lr_{fmt_sci(args.lr)}_lambda_router{args.lambda_router}"
    if args.model_type == "ClinoMoE":
        return (
            f"{modality_string}_{args.model_type}_gc_{args.gc}_lr_{fmt_sci(args.lr)}"
            f"_lambda_clinic{args.lambda_clinic}_lambda_domain{args.lambda_domain}"
        )
    return f"{modality_string}_{args.model_type}_gc_{args.gc}_lr_{fmt_sci(args.lr)}"
