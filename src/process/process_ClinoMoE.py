import os
from collections import defaultdict

import h5py
import numpy as np
import pandas as pd
import swanlab
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sksurv.metrics import concordance_index_censored
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset.wsi_dataset import WSIDataset
from src.models.create_model import create_model
from src.utils.model_utils import EarlyStopping, build_loss_function, get_optimizer, get_scheduler
from src.utils.utils import collate_fn_map


def to_device(data, device):
    if isinstance(data, dict):
        return {key: to_device(value, device) for key, value in data.items()}
    if isinstance(data, torch.Tensor):
        return data.to(device).float()
    return data


def compute_patient_classification_metrics(patient_logits_dict, patient_labels):
    patient_ids = list(patient_labels.keys())
    results = {}
    tasks = ["T", "N", "M", "stage"]

    for task in tasks:
        y_true = []
        y_probs = []
        y_pred = []
        task_data = patient_logits_dict[task]

        for patient_id in patient_ids:
            avg_logits = np.mean(task_data[patient_id], axis=0)
            probs = F.softmax(torch.from_numpy(avg_logits), dim=0).numpy()
            y_probs.append(probs)
            y_true.append(patient_labels[patient_id][task])
            y_pred.append(np.argmax(avg_logits))

        y_true = np.array(y_true)
        y_probs = np.array(y_probs)
        y_pred = np.array(y_pred)

        acc = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)

        try:
            if y_probs.shape[1] == 2:
                auc = roc_auc_score(y_true, y_probs[:, 1])
            else:
                auc = roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro")
        except Exception as exc:
            print(f"Warning: Could not calculate AUC for task {task}: {exc}")
            auc = 0.0

        results[f"acc_{task}"] = acc
        results[f"f1_{task}"] = f1
        results[f"pre_{task}"] = precision
        results[f"rec_{task}"] = recall
        results[f"auc_{task}"] = auc

    return results


def compute_c_index(censorships, event_times, risk_scores):
    try:
        event_indicator = (1 - np.array(censorships)).astype(bool)
        return concordance_index_censored(
            event_indicator,
            np.array(event_times),
            np.array(risk_scores),
            tied_tol=1e-08,
        )[0]
    except Exception as exc:
        print(f"C-Index calculation error: {exc}")
        return 0.0


def log_metrics(epoch, metrics, args, mode="train"):
    log_str = f"[{mode.upper()}] Epoch: {epoch}"
    swan_data = {}

    for key, value in metrics.items():
        log_str += f", {key}: {value:.4f}"
        if args.swanlab_mode != "disabled":
            swan_data[f"fold{args.split}/{mode}_{key}"] = value

    print(log_str)
    if args.swanlab_mode != "disabled":
        swanlab.log(swan_data)

    with open(os.path.join(args.fold_save, "log.txt"), "a") as f:
        f.write(log_str + "\n")


def save_sample_results_h5(fold_save_dir, center_name, file_id, case_id, attention, risk, feature, logits_dict, labels_dict):
    save_path = os.path.join(fold_save_dir, center_name)
    os.makedirs(save_path, exist_ok=True)
    h5_file_path = os.path.join(save_path, f"{file_id}.h5")

    with h5py.File(h5_file_path, "w", libver="latest") as f:
        dt = h5py.special_dtype(vlen=str)
        f.create_dataset("case_id", data=np.array([str(case_id)], dtype=dt))
        f.create_dataset("file_id", data=np.array([str(file_id)], dtype=dt))
        f.create_dataset("center_name", data=np.array([str(center_name)], dtype=dt))
        f.create_dataset("attention", data=attention.astype(np.float32), compression="gzip", compression_opts=4)
        f.create_dataset("feature", data=feature.astype(np.float32), compression="gzip", compression_opts=4)
        f.create_dataset("risk", data=np.array([float(risk)], dtype=np.float32))

        logits_group = f.create_group("logits")
        for task, value in logits_dict.items():
            logits_group.create_dataset(task.lower(), data=value.astype(np.float32))

        label_group = f.create_group("label")
        for key, value in labels_dict.items():
            label_group.create_dataset(key.lower(), data=np.array([value]))


def train_loop(epoch, model, loader, criterion, optimizer, scheduler, args):
    model.train()
    device = torch.device(f"cuda:{args.device}")
    clinic_criterion = nn.CrossEntropyLoss()
    domain_criterion = nn.CrossEntropyLoss()

    sums = {
        "loss": 0,
        "loss_cox": 0,
        "loss_t": 0,
        "loss_n": 0,
        "loss_m": 0,
        "loss_stage": 0,
        "loss_domain": 0,
    }
    num_updates = 0
    all_metrics = {"risks": [], "censors": [], "times": []}

    pbar = tqdm(loader, desc=f"Epoch {epoch} [TNM-MoE Train]", leave=False)
    for i, (data_dict, label_dict, _, _) in enumerate(pbar):
        data_dict = to_device(data_dict, device)
        label_dict = to_device(label_dict, device)

        progress = float(i + epoch * len(loader)) / (args.num_epochs * len(loader))
        alpha = 2.0 / (1.0 + np.exp(-10 * progress)) - 1
        output = model(
            feat=data_dict,
            stage_label=label_dict["stage"],
            t_label=label_dict["T"],
            n_label=label_dict["N"],
            m_label=label_dict["M"],
            alpha=alpha,
        )

        l_cox = criterion(output["logits"], label_dict["times"].view(-1, 1), label_dict["censor_status"].view(-1, 1))["loss"]
        l_t = clinic_criterion(output["t_logits"], label_dict["T"].long())
        l_n = clinic_criterion(output["n_logits"], label_dict["N"].long())
        l_m = clinic_criterion(output["m_logits"], label_dict["M"].long())
        l_stage = clinic_criterion(output["stage_logits"], label_dict["stage"].long())
        l_domain = domain_criterion(output["domain_logits"], label_dict["center"].long())

        lam_clinic = getattr(args, "lambda_clinic", 1.0)
        lam_domain = getattr(args, "lambda_domain", 1.0)
        total_loss = l_cox + lam_clinic * (l_t + l_n + l_m + l_stage) + lam_domain * l_domain

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        sums["loss"] += total_loss.item()
        sums["loss_cox"] += l_cox.item()
        sums["loss_t"] += l_t.item()
        sums["loss_n"] += l_n.item()
        sums["loss_m"] += l_m.item()
        sums["loss_stage"] += l_stage.item()
        sums["loss_domain"] += l_domain.item()
        all_metrics["risks"].extend(output["risk"].detach().cpu().numpy().flatten())
        all_metrics["censors"].extend(label_dict["censor_status"].detach().cpu().numpy().flatten())
        all_metrics["times"].extend(label_dict["times"].detach().cpu().numpy().flatten())
        num_updates += 1

    if scheduler:
        scheduler.step()

    avg_metrics = {key: value / num_updates for key, value in sums.items()}
    avg_metrics["c_index"] = compute_c_index(all_metrics["censors"], all_metrics["times"], all_metrics["risks"])
    log_metrics(epoch, avg_metrics, args, mode="train")


@torch.no_grad()
def val_loop(epoch, model, loader, criterion, early_stopper, args):
    model.eval()
    device = torch.device(f"cuda:{args.device}")
    clinic_criterion = nn.CrossEntropyLoss()
    domain_criterion = nn.CrossEntropyLoss()

    patient_results = defaultdict(lambda: {"risks": [], "time": 0, "censor": 0})
    val_buffer = defaultdict(list)

    pbar = tqdm(loader, desc=f"Epoch {epoch} [VAL]", leave=False)
    for data_dict, label_dict, case_ids, _ in pbar:
        data_dict = to_device(data_dict, device)
        label_dict = to_device(label_dict, device)

        output = model(
            feat=data_dict,
            stage_label=label_dict["stage"],
            t_label=label_dict["T"],
            n_label=label_dict["N"],
            m_label=label_dict["M"],
            alpha=0.0,
        )

        val_buffer["logits"].append(output["logits"])
        val_buffer["t_logits"].append(output["t_logits"])
        val_buffer["n_logits"].append(output["n_logits"])
        val_buffer["m_logits"].append(output["m_logits"])
        val_buffer["domain_logits"].append(output["domain_logits"])
        val_buffer["stage_logits"].append(output["stage_logits"])
        val_buffer["times"].append(label_dict["times"])
        val_buffer["censors"].append(label_dict["censor_status"])
        val_buffer["t_labs"].append(label_dict["T"])
        val_buffer["n_labs"].append(label_dict["N"])
        val_buffer["m_labs"].append(label_dict["M"])
        val_buffer["stage_labs"].append(label_dict["stage"])
        val_buffer["domain_labs"].append(label_dict["center"])

        risks = output["risk"].cpu().numpy().flatten()
        times = label_dict["times"].cpu().numpy().flatten()
        censors = label_dict["censor_status"].cpu().numpy().flatten()
        for idx in range(len(risks)):
            case_id = str(case_ids[idx])
            patient_results[case_id]["risks"].append(risks[idx])
            patient_results[case_id]["time"] = float(times[idx])
            patient_results[case_id]["censor"] = int(censors[idx])

    batch_logits = torch.cat(val_buffer["logits"], dim=0)
    v_l_cox = criterion(
        batch_logits,
        torch.cat(val_buffer["times"], 0).view(-1, 1),
        torch.cat(val_buffer["censors"], 0).view(-1, 1),
    )["loss"].item()
    v_l_t = clinic_criterion(torch.cat(val_buffer["t_logits"], 0), torch.cat(val_buffer["t_labs"], 0).long()).item()
    v_l_n = clinic_criterion(torch.cat(val_buffer["n_logits"], 0), torch.cat(val_buffer["n_labs"], 0).long()).item()
    v_l_m = clinic_criterion(torch.cat(val_buffer["m_logits"], 0), torch.cat(val_buffer["m_labs"], 0).long()).item()
    v_l_st = clinic_criterion(torch.cat(val_buffer["stage_logits"], 0), torch.cat(val_buffer["stage_labs"], 0).long()).item()
    l_domain = domain_criterion(torch.cat(val_buffer["domain_logits"], 0), torch.cat(val_buffer["domain_labs"], 0).long()).item()

    lam_clinic = getattr(args, "lambda_clinic", 1.0)
    lam_domain = getattr(args, "lambda_domain", 1.0)
    v_total_loss = v_l_cox + lam_clinic * (v_l_t + v_l_n + v_l_m + v_l_st) + lam_domain * l_domain

    patient_ids = list(patient_results.keys())
    patient_risks = [np.mean(patient_results[patient_id]["risks"]) for patient_id in patient_ids]
    patient_times = [patient_results[patient_id]["time"] for patient_id in patient_ids]
    patient_censors = [patient_results[patient_id]["censor"] for patient_id in patient_ids]
    c_index = compute_c_index(patient_censors, patient_times, patient_risks)

    metrics = {
        "loss": v_total_loss,
        "loss_cox": v_l_cox,
        "loss_t": v_l_t,
        "loss_n": v_l_n,
        "loss_m": v_l_m,
        "loss_stage": v_l_st,
        "loss_domain": l_domain,
        "c_index": c_index,
    }
    log_metrics(epoch, metrics, args, mode="val")
    early_stopper(epoch=epoch, auc=c_index, model=model, ckpt_name=os.path.join(args.fold_save, "best_checkpoint.pt"))
    return early_stopper.early_stop


@torch.no_grad()
def test_loop(model, loader, args):
    model.eval()
    device = torch.device(f"cuda:{args.device}")
    patient_risks = defaultdict(list)
    patient_meta = {}
    test_info = {}

    for data_dict, label_dict, case_ids, file_ids in tqdm(loader, desc="[TESTING]", leave=False):
        data_dict = to_device(data_dict, device)
        label_dict = to_device(label_dict, device)
        output = model(
            feat=data_dict,
            stage_label=label_dict["stage"],
            t_label=label_dict["T"],
            n_label=label_dict["N"],
            m_label=label_dict["M"],
            alpha=0.0,
        )

        risks = output["risk"].cpu().numpy().flatten()
        times = label_dict["times"].cpu().numpy().flatten()
        censors = label_dict["censor_status"].cpu().numpy().flatten()
        t_weights = F.softmax(output["t_logits"], dim=-1).cpu().numpy()
        n_weights = F.softmax(output["n_logits"], dim=-1).cpu().numpy()
        m_weights = F.softmax(output["m_logits"], dim=-1).cpu().numpy()
        stage_weights = output["gate_weights"].cpu().numpy()

        for idx in range(len(risks)):
            case_id = str(case_ids[idx])
            file_id = str(file_ids[idx])
            risk = float(risks[idx])
            time = float(times[idx])
            censor = float(censors[idx])
            test_info[file_id] = {
                "case_id": case_id,
                "risk": risk,
                "time": time,
                "censor": censor,
                "t_expert_weights": t_weights[idx].tolist(),
                "n_expert_weights": n_weights[idx].tolist(),
                "m_expert_weights": m_weights[idx].tolist(),
                "stage_expert_weights": stage_weights[idx].tolist(),
            }
            patient_risks[case_id].append(risk)
            patient_meta[case_id] = (time, censor)

    patient_ids = list(patient_risks.keys())
    patient_risk_values = [np.mean(patient_risks[patient_id]) for patient_id in patient_ids]
    patient_times = [patient_meta[patient_id][0] for patient_id in patient_ids]
    patient_censors = [patient_meta[patient_id][1] for patient_id in patient_ids]
    c_index = compute_c_index(patient_censors, patient_times, patient_risk_values)
    print(f"Final Patient-level C-Index: {c_index:.4f}")
    return {"c_index": c_index}, test_info


@torch.no_grad()
def summary_loop(model, loader, args):
    model.eval()
    device = torch.device(f"cuda:{args.device}")

    patient_risks = defaultdict(list)
    patient_meta = {}
    patient_labels = {}
    patient_logits_dict = {
        "T": defaultdict(list),
        "N": defaultdict(list),
        "M": defaultdict(list),
        "stage": defaultdict(list),
    }
    test_info = {}

    for data_dict, label_dict, case_ids, file_ids in tqdm(loader, desc=f"[Inference {args.split}]", leave=False):
        data_dict = to_device(data_dict, device)
        label_dict = to_device(label_dict, device)
        output = model(
            feat=data_dict,
            stage_label=label_dict["stage"],
            t_label=label_dict["T"],
            n_label=label_dict["N"],
            m_label=label_dict["M"],
            alpha=0.0,
            return_atten=args.return_atten,
        )

        risks = output["risk"].cpu().numpy().flatten()
        for idx in range(len(risks)):
            case_id = str(case_ids[idx])
            file_id = str(file_ids[idx])

            if args.return_atten:
                center_name = label_dict["center_name"][idx]
                feature = output["feature"][idx].cpu().numpy()
                logits_dict = {
                    "T": output["t_logits"][idx].cpu().numpy(),
                    "N": output["n_logits"][idx].cpu().numpy(),
                    "M": output["m_logits"][idx].cpu().numpy(),
                    "stage": output["stage_logits"][idx].cpu().numpy(),
                }
                labels_dict = {
                    "T": int(label_dict["T"][idx]),
                    "N": int(label_dict["N"][idx]),
                    "M": int(label_dict["M"][idx]),
                    "stage": int(label_dict["stage"][idx]),
                    "time": float(label_dict["times"][idx]),
                    "censor": int(label_dict["censor_status"][idx]),
                }
                save_sample_results_h5(
                    fold_save_dir=args.fold_save,
                    center_name=center_name,
                    file_id=file_id,
                    case_id=case_id,
                    attention=output["atten"][idx].cpu().numpy(),
                    risk=risks[idx],
                    feature=feature,
                    logits_dict=logits_dict,
                    labels_dict=labels_dict,
                )

            patient_risks[case_id].append(risks[idx])
            patient_meta[case_id] = (float(label_dict["times"][idx]), float(label_dict["censor_status"][idx]))
            patient_logits_dict["T"][case_id].append(output["t_logits"][idx].cpu().numpy())
            patient_logits_dict["N"][case_id].append(output["n_logits"][idx].cpu().numpy())
            patient_logits_dict["M"][case_id].append(output["m_logits"][idx].cpu().numpy())
            patient_logits_dict["stage"][case_id].append(output["stage_logits"][idx].cpu().numpy())
            patient_labels[case_id] = {
                "T": int(label_dict["T"][idx]),
                "N": int(label_dict["N"][idx]),
                "M": int(label_dict["M"][idx]),
                "stage": int(label_dict["stage"][idx]),
            }
            test_info[file_id] = {
                "risk": float(risks[idx]),
                "case_id": case_id,
                "time": float(label_dict["times"][idx]),
                "censor": int(label_dict["censor_status"][idx]),
            }

    patient_ids = list(patient_risks.keys())
    final_risks = [np.mean(patient_risks[patient_id]) for patient_id in patient_ids]
    final_times = [patient_meta[patient_id][0] for patient_id in patient_ids]
    final_censors = [patient_meta[patient_id][1] for patient_id in patient_ids]
    c_index = compute_c_index(final_censors, final_times, final_risks)

    cls_metrics = compute_patient_classification_metrics(patient_logits_dict, patient_labels)
    metrics = {"c_index": c_index}
    metrics.update(cls_metrics)
    print(f"\n[Summary Fold {args.split}] C-Index: {c_index:.4f}, Stage AUC: {metrics['auc_stage']:.4f}")
    return metrics, test_info


def process_training(args):
    args.fold_save = os.path.join(args.save_dir, f"fold_{args.split}")
    os.makedirs(args.fold_save, exist_ok=True)
    with open(os.path.join(args.fold_save, "log.txt"), "w") as f:
        f.write("Starting training...\n")

    train_dataset = WSIDataset(args, mode="train")
    val_dataset = WSIDataset(args, mode="val")
    print(f"Number of training samples: {len(train_dataset)}")
    print(f"Number of validation samples: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        collate_fn=collate_fn_map,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        collate_fn=collate_fn_map,
    )
    print("Data loaders created.")

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    model = create_model(args).to(device)
    print("Model architecture loaded.")

    optimizer, _ = get_optimizer(args=args, model=model)
    scheduler = get_scheduler(args=args, optimizer=optimizer)
    loss_fn = build_loss_function(loss_name=args.loss_function)
    early_stopping = EarlyStopping(
        warmup=args.warmup,
        patience=args.patience,
        stop_epoch=args.stop_epoch,
        verbose=True,
        metric=args.monitor,
    )

    for epoch in tqdm(range(args.num_epochs), desc="Epochs"):
        train_loop(epoch, model, train_loader, loss_fn, optimizer, scheduler, args)
        if val_loop(epoch, model, val_loader, loss_fn, early_stopping, args):
            break

    torch.save(model.state_dict(), os.path.join(args.fold_save, "final_checkpoint.pt"))
    print("Training completed.")
    print("Loading best model for validation...")
    model.load_state_dict(torch.load(os.path.join(args.fold_save, "best_checkpoint.pt")))
    best_val_result, _ = test_loop(model, val_loader, args)
    return best_val_result


def process_testing(args):
    args.fold_save = os.path.join(args.save_dir, f"fold_{args.split}")
    os.makedirs(args.fold_save, exist_ok=True)

    test_dataset = WSIDataset(args, mode="test")
    print(f"Number of testing samples: {len(test_dataset)}")

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        collate_fn=collate_fn_map,
    )

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    model = create_model(args).to(device)

    checkpoint_path = os.path.join(args.fold_save, "best_checkpoint.pt")
    print(f"Loading best model from {checkpoint_path}...")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    best_test_result, info = summary_loop(model, test_loader, args)
    pd.DataFrame.from_dict(info, orient="index").to_excel(os.path.join(args.fold_save, f"{args.save_filename}.xlsx"))
    print(f"Test results saved to {args.fold_save}")
    return best_test_result
