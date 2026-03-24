import argparse
import os
import warnings

import yaml

from src.process.process import process_all
from src.utils.utils import generateSaveFilename, pkl_to_csv, save_pkl

warnings.filterwarnings("ignore")


def get_args_parser():
    parser = argparse.ArgumentParser(description="Survival Analysis Testing Script", add_help=True)
    parser.add_argument(
        "--config",
        type=str,
        default="log_new/Multicenter/wsi_ClinoMoE_gc_32_lr_1e-4_lambda_clinic1.0_lambda_domain1.0/config.yaml",
        help="Path to config file",
    )
    parser.add_argument("--info", type=str, default="info/metadata.xlsx", help="Path to metadata file")
    parser.add_argument("--wsi_dir", type=str, default="data/features", help="Path to feature directory")
    parser.add_argument("--device", type=int, default=0, help="Device ID to use for testing")
    parser.add_argument("--save_filename", type=str, default="results", help="Output filename prefix")
    parser.add_argument("--fold_csv", type=str, default="data/splits/YS04", help="Path to split directory")
    parser.add_argument("--return_atten", type=bool, default=True, help="Whether to export attention weights")
    return parser


def main():
    parser = get_args_parser()
    cli_args = parser.parse_args()

    with open(cli_args.config, "r") as f:
        config_dict = yaml.safe_load(f)

    args = argparse.Namespace(**config_dict)
    for key, value in vars(cli_args).items():
        if value is not None:
            setattr(args, key, value)

    args.mode = "test"
    print(f"Arguments after merging config + CLI: {args}")

    args.save_dir = os.path.join(args.save_dir, generateSaveFilename(args))
    all_metrics = []
    for fold_idx in range(args.n_folds):
        args.split = fold_idx
        args.fold_save = os.path.join(args.save_dir, f"fold_{args.split}")
        metrics = process_all(args)
        all_metrics.append(metrics)

    combined = {}
    for key in all_metrics[0].keys():
        combined[key] = [metric[key] for metric in all_metrics]

    save_path = os.path.join(args.save_dir, f"{args.save_filename}.pkl")
    save_pkl(save_path, combined)
    pkl_to_csv(save_path)


if __name__ == "__main__":
    main()
