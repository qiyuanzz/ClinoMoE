import os
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.utils import shuffle

warnings.filterwarnings("ignore")


def check_case_id(data, wsi_dir=None):
    data.dropna(subset=["case_id", "file_id", "OS", "vital_status"], inplace=True)
    non_numeric_survival = data[~pd.to_numeric(data["OS"], errors="coerce").notnull()]
    if not non_numeric_survival.empty:
        data = data[pd.to_numeric(data["OS"], errors="coerce").notnull()]

    case_ids = data["case_id"].drop_duplicates().tolist()
    case_to_remove = []

    if wsi_dir:
        for case_id in case_ids:
            file_ids = data[data["case_id"] == case_id]["file_id"].tolist()
            case_exist = 0
            for file_id in file_ids:
                file_path = os.path.join(wsi_dir, f"{file_id}.pt")
                if os.path.exists(file_path):
                    case_exist += 1
            if case_exist == 0:
                case_to_remove.append(case_id)

    case_ids = [case_id for case_id in case_ids if case_id not in case_to_remove]
    case_ids.sort()
    print(f"Total unique case IDs: {len(case_ids)}")
    return case_ids


def create_5fold_cv(case_ids, data, save_dir="data/splits/default", random_state=42, n_folds=5, filter_long_alive=False):
    eps = 1e-5
    n_bins = 4

    data = data[data["case_id"].isin(case_ids)]
    data = data.drop_duplicates(subset=["case_id"])
    data["vital_status"] = pd.to_numeric(data["vital_status"], errors="coerce")
    data["OS"] = pd.to_numeric(data["OS"], errors="coerce")
    data = shuffle(data, random_state=random_state)
    data.reset_index(drop=True, inplace=True)

    os.makedirs(save_dir, exist_ok=True)

    uncensorship_data = data[data["vital_status"] < 1]
    try:
        _, q_bins = pd.qcut(uncensorship_data["OS"], q=n_bins, retbins=True, labels=False)
        q_bins[-1] = data["OS"].max() + eps
        q_bins[0] = data["OS"].min() - eps
    except ValueError:
        print("Warning: Not enough data for qcut, using linear cut.")
        _, q_bins = pd.cut(data["OS"], bins=n_bins, retbins=True)

    disc_labels = pd.cut(data["OS"], bins=q_bins, labels=False, right=False, include_lowest=True)
    data.insert(2, "label", disc_labels.values.astype(int))

    if filter_long_alive:
        valid_labels = data["label"].between(0, n_bins - 1, inclusive="both")
        data = data[valid_labels]
        data.reset_index(drop=True, inplace=True)

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    x_values = data["case_id"].values
    y_values = data["label"].values

    print(f"\nStarting {n_folds}-Fold Cross Validation (test split reuses validation split)...")
    for fold, (train_idx, val_idx) in enumerate(skf.split(x_values, y_values)):
        train_df = data.iloc[train_idx]
        val_df = data.iloc[val_idx]
        test_df = val_df.copy()

        print(f"Fold {fold} -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

        train_ids = train_df["case_id"].astype(str).tolist()
        val_ids = val_df["case_id"].astype(str).tolist()
        test_ids = test_df["case_id"].astype(str).tolist()
        max_len = max(len(train_ids), len(val_ids), len(test_ids))

        out_df = pd.DataFrame(
            {
                "train": train_ids + [""] * (max_len - len(train_ids)),
                "train_labels": train_df["label"].tolist() + [""] * (max_len - len(train_df)),
                "train_OS": train_df["OS"].tolist() + [""] * (max_len - len(train_df)),
                "val": val_ids + [""] * (max_len - len(val_ids)),
                "val_labels": val_df["label"].tolist() + [""] * (max_len - len(val_df)),
                "val_OS": val_df["OS"].tolist() + [""] * (max_len - len(val_df)),
                "test": test_ids + [""] * (max_len - len(test_ids)),
                "test_labels": test_df["label"].tolist() + [""] * (max_len - len(test_df)),
                "test_OS": test_df["OS"].tolist() + [""] * (max_len - len(test_df)),
            }
        )

        save_path = os.path.join(save_dir, f"splits_{fold}.csv")
        out_df.to_csv(save_path, index=False)
        print(f"Saved: {save_path}")

    print("5-Fold CV generation complete.")


if __name__ == "__main__":
    dataset_name = "TCGA_COADREAD"
    metadata_path = f"info/{dataset_name}.xlsx"
    feature_root = os.path.join("data", "features", dataset_name, "pt_files")

    dataframe = pd.read_excel(metadata_path, dtype=str)
    dataframe = dataframe.drop_duplicates(subset=["case_id"])
    dataframe = dataframe.dropna(subset=["case_id", "file_id", "OS", "vital_status", "T", "N", "M", "stage", "age", "sex"])
    dataframe = dataframe[pd.to_numeric(dataframe["OS"], errors="coerce") > 0]
    dataframe = dataframe.reset_index(drop=True)

    valid_case_ids = check_case_id(dataframe, wsi_dir=feature_root)
    create_5fold_cv(valid_case_ids, dataframe, save_dir=f"data/splits/{dataset_name}")
