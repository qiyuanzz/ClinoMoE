import os

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class WSIDataset(Dataset):
    def __init__(self, args, mode="train"):
        if args.info.endswith(("xls", "xlsx")):
            self.data = pd.read_excel(args.info, dtype=str)
        else:
            self.data = pd.read_csv(args.info, dtype=str)

        self.wsi_dir = args.wsi_dir
        self.mif_dir = getattr(args, "mif_dir", None)
        self.modality = args.modality
        self.mode = mode
        self.fold_csv = pd.read_csv(os.path.join(args.fold_csv, f"splits_{args.split}.csv"), dtype=str)

        label_map = {"train": "train_labels", "val": "val_labels", "test": "test_labels"}
        case_ids = self.fold_csv[mode].dropna().tolist()
        case_labels = self.fold_csv[label_map[mode]].dropna().tolist()
        label_lookup = dict(zip(case_ids, case_labels))

        self.samples = []
        center_patient_count = {}
        for case_id in case_ids:
            case_data = self.data[self.data["case_id"] == case_id]
            try:
                label = int(label_lookup[case_id])
                times = float(case_data["OS"].iloc[0])
                censor_status = int(case_data["vital_status"].iloc[0])
                center = str(case_data["center"].iloc[0])
                stage = int(case_data["stage"].iloc[0])
                t_label = int(case_data["T"].iloc[0])
                n_label = int(case_data["N"].iloc[0])
                m_label = int(case_data["M"].iloc[0])
                center_patient_count[center] = center_patient_count.get(center, 0) + 1
                if np.isnan(times) or times <= 0 or np.isnan(stage):
                    print(f"Skipping case {case_id} due to invalid data.")
                    continue
            except Exception:
                print(f"Skipping case {case_id} due to missing critical information.")
                continue

            slide_ids = case_data["file_id"].tolist()
            for file_id in slide_ids:
                all_exists = True
                wsi_path = os.path.join(self.wsi_dir, center, "pt_files", f"{file_id}.pt")
                if not os.path.exists(wsi_path):
                    print(f"Missing WSI file: {wsi_path}")
                    all_exists = False

                if "tissue" in self.modality:
                    tissue_path = os.path.join(args.tissue_dir, file_id, f"{file_id}.h5")
                    if not os.path.exists(tissue_path):
                        print(f"Missing tissue file: {tissue_path}")
                        all_exists = False

                if all_exists:
                    self.samples.append((case_id, file_id, label, times, censor_status, center, stage, t_label, n_label, m_label))

        print(f"Center-wise patient counts in [{mode}] set: {center_patient_count}")
        print(f"[{mode.upper()}] Loaded samples: {len(self.samples)}")
        print("Alive samples:", sum(1 for sample in self.samples if sample[4] == 0))
        print("Deceased samples:", sum(1 for sample in self.samples if sample[4] == 1))

    def __len__(self):
        return len(self.samples)

    def load_wsi_features(self, encoder, case_id, file_id, center):
        file_path = os.path.join(self.wsi_dir, center, "pt_files", f"{file_id}.pt")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"WSI feature file not found: {file_path}")
        return torch.load(file_path, map_location="cpu")

    def load_mif_features(self, encoder, case_id, file_id, center):
        file_path = os.path.join(self.mif_dir, center, "pt_files", f"{file_id}.pt")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"mIF feature file not found: {file_path}")
        return torch.load(file_path, map_location="cpu")

    def load_tissue_features(self, encoder, case_id, file_id, center):
        file_path = os.path.join(self.tissue_dir, file_id, f"{file_id}.h5")
        with h5py.File(file_path, "r") as f:
            return f["preds"][:]

    def center2id(self, center):
        unique_centers = sorted(self.data["center"].dropna().unique().tolist())
        center2id_map = {center_name: idx for idx, center_name in enumerate(unique_centers)}
        return center2id_map[center]

    def __getitem__(self, idx):
        case_id, file_id, label, times, censor_status, center, stage, t_label, n_label, m_label = self.samples[idx]
        data_dict = {}

        for modality_name in self.modality:
            if modality_name == "wsi":
                data_dict[modality_name] = self.load_wsi_features("uni2", case_id, file_id, center)
            elif modality_name == "rosie":
                data_dict[modality_name] = self.load_wsi_features("rosie", case_id, file_id, center)
            elif modality_name == "loki":
                data_dict[modality_name] = self.load_wsi_features("loki", case_id, file_id, center)
            elif modality_name == "tissue":
                data_dict[modality_name] = self.load_tissue_features("tissue", case_id, file_id, center)
            elif modality_name == "mif":
                data_dict[modality_name] = self.load_mif_features("mif", case_id, file_id, center)
            else:
                raise ValueError(f"Unknown modality: {modality_name}")

        label_dict = {
            "times": int(times),
            "censor_status": int(censor_status),
            "label": int(label),
            "center_name": center,
            "center": int(self.center2id(center)),
            "stage": int(stage),
            "T": int(t_label),
            "N": int(n_label),
            "M": int(m_label),
        }
        return data_dict, label_dict, case_id, file_id


class WSIDataset_Prototype(Dataset):
    def __init__(self, args, mode="train"):
        if args.info.endswith(("xls", "xlsx")):
            self.data = pd.read_excel(args.info, dtype=str)
        else:
            raise ValueError("info must be an Excel file")

        self.wsi_dir = args.wsi_dir
        self.modality = args.modality
        self.mode = mode

        if "center" not in self.data.columns:
            raise ValueError("Excel info file must contain a 'center' column for domain adaptation.")

        unique_centers = sorted(self.data["center"].dropna().unique().tolist())
        self.center2id = {center_name: idx for idx, center_name in enumerate(unique_centers)}
        self.num_centers = len(unique_centers)
        if mode == "train":
            print(f"Center mapping: {self.center2id}")
            args.num_centers = self.num_centers

        self.fold_csv = pd.read_csv(os.path.join(args.fold_csv, f"splits_{args.split}.csv"), dtype=str)
        label_map = {"train": "train_labels", "val": "val_labels", "test": "test_labels"}
        if mode not in label_map:
            raise ValueError(f"Unknown mode: {mode}")

        case_ids = self.fold_csv[mode].dropna().tolist()
        case_labels = self.fold_csv[label_map[mode]].dropna().tolist()

        self.samples = []
        for case_id, label in zip(case_ids, case_labels):
            subset = self.data[self.data["case_id"] == case_id]
            if subset.empty:
                continue

            slide_ids = subset["file_id"].tolist()
            times = subset["OS"].iloc[0]
            censor_status = subset["vital_status"].iloc[0]
            center = subset["center"].iloc[0]

            for file_id in slide_ids:
                if isinstance(self.modality, list):
                    all_required_modalities_exist = True
                    if "wsi" in self.modality:
                        wsi_path = os.path.join(args.wsi_dir, center, "pt_files", f"{file_id}.pt")
                        if not os.path.exists(wsi_path):
                            all_required_modalities_exist = False
                    if "tissue" in self.modality:
                        tissue_path = os.path.join(args.tissue_dir, file_id, f"{file_id}.h5")
                        if not os.path.exists(tissue_path):
                            all_required_modalities_exist = False
                    if all_required_modalities_exist:
                        self.samples.append((case_id, file_id, label, times, censor_status, center))

        if "tissue" in self.modality:
            self.tissue_dir = args.tissue_dir

    def __len__(self):
        return len(self.samples)

    def load_wsi_features(self, encoder, case_id, file_id, center):
        file_path = os.path.join(self.wsi_dir, center, "pt_files", f"{file_id}.pt")
        return torch.load(file_path, map_location="cpu")

    def load_tissue_features(self, encoder, case_id, file_id, center):
        file_path = os.path.join(self.tissue_dir, file_id, f"{file_id}.h5")
        with h5py.File(file_path, "r") as f:
            return torch.from_numpy(f["preds"][:]).float()

    def __getitem__(self, idx):
        case_id, file_id, label, times, censor_status, center = self.samples[idx]
        data_dict = {}

        for modality_name in self.modality:
            if modality_name == "wsi":
                feat = self.load_wsi_features("uni2", case_id, file_id, center)
            elif modality_name == "rosie":
                feat = self.load_wsi_features("rosie", case_id, file_id, center)
            elif modality_name == "loki":
                feat = self.load_wsi_features("loki", case_id, file_id, center)
            elif modality_name == "tissue":
                feat = self.load_tissue_features("tissue", case_id, file_id, center)
            else:
                raise ValueError(f"Unknown modality: {modality_name}")
            data_dict[modality_name] = feat

        label_dict = {
            "times": float(times),
            "censor_status": int(censor_status),
            "label": int(label),
            "center_id": int(self.center2id[center]),
        }
        return data_dict, label_dict, case_id, file_id


if __name__ == "__main__":
    pass
