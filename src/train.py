import argparse
import os
import sys

import swanlab
import yaml

from src.process.process import process_all
from src.utils.utils import generateSaveFilename, load_yaml, pkl_to_csv, save_pkl, seed_torch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--yaml_path", type=str, default="configs/ClinoMoE.yaml", help="Path to YAML config file")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_yaml(args.yaml_path)
    args.__dict__.update(config)
    seed_torch(args.seed)

    args.model_parameter = {
        "abmil": {"in_dim": 1536, "L": 256, "D": 256, "K": 1, "dropout": 0.5},
        "abmil_cdan": {"in_dim": 1536, "L": 256, "D": 128, "K": 1, "dropout": 0.5},
        "dismil": {"in_dim": 1536, "L": 256, "D": 128, "K": 1, "dropout": 0.5},
        "abmmil": {"in_dim": 1536, "L": 256, "D": 128, "K": 9, "dropout": 0.5},
        "WIKG": {"in_dim": 1536, "L": 256, "dropout": 0.5, "pool": "attn"},
        "RRT": {"input_dim": 1536, "mlp_dim": 256, "D": 128, "K": 1, "dropout": 0.5},
        "MetaMIL": {"in_dim": 1536, "L": 256, "D": 128, "K": 1, "dropout": 0.5},
        "moe_abmil": {"in_dim": 1536, "L": 256, "D": 128, "K": 1, "dropout": 0.5},
        "moe_abmil_clinic": {"in_dim": 1536, "L": 256, "D": 128, "K": 3, "dropout": 0.5},
        "moe_abmil_clinic_dg": {"in_dim": 1536, "L": 256, "D": 128, "K": 3, "dropout": 0.5},
        "ClinoMoE": {"in_dim": 1536, "L": 256, "D": 128, "K": 3, "dropout": 0.5},
        "moe_abmil_dann": {"in_dim": 1536, "L": 256, "D": 128, "K": 1, "dropout": 0.5},
        "moe_abmil_cdann": {"in_dim": 1536, "L": 256, "D": 128, "K": 1, "dropout": 0.5},
        "moe_abmil_dann_sam": {"in_dim": 1536, "L": 256, "D": 128, "K": 1, "dropout": 0.5},
        "moe_abmil_dg": {"in_dim": 1536, "L": 256, "D": 128, "K": 1, "dropout": 0.5},
        "moe_HE_mIF_dann": {"in_dim": 1536, "L": 256, "D": 128, "K": 1, "dropout": 0.5},
        "MetaProtoMIL": {"in_dim": 1536, "L": 256, "n_prototypes": 16, "n_domains": 3, "dropout": 0.5},
        "TransMIL": {"in_dim": 1536, "L": 256},
    }

    print("Training Configuration:")
    for key, value in args.__dict__.items():
        print(f"{key}: {value}")

    run_name = generateSaveFilename(args)
    run_dir = os.path.join(args.save_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(vars(args), f, allow_unicode=True, sort_keys=False)

    args.save_dir = run_dir
    if os.path.exists(os.path.join(args.save_dir, "val.pkl")) and not args.overwrite:
        print(f"Results already exist in {args.save_dir}. Exiting to avoid overwriting.")
        sys.exit()

    swanlab.init(
        project="ClinoMoE",
        config=vars(args),
        mode=args.swanlab_mode,
        dir=args.save_dir,
        name=run_name,
    )

    all_folds_results = []
    for fold_idx in range(args.n_folds):
        print(f"Starting fold {fold_idx}/{args.n_folds}")
        args.split = fold_idx
        best_val_result = process_all(args)
        all_folds_results.append(best_val_result)
        print(f"Completed fold {fold_idx}/{args.n_folds} with best validation result: {best_val_result}")

    swanlab.finish()
    save_pkl(os.path.join(args.save_dir, "val.pkl"), all_folds_results)
    pkl_to_csv(os.path.join(args.save_dir, "val.pkl"))
    print("All folds completed. Results saved.")


if __name__ == "__main__":
    main()
