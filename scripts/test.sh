#!/bin/bash

CONFIG="log_new/Multicenter/wsi_ClinoMoE_gc_32_lr_1e-4_lambda_clinic1.0_lambda_domain1.0/config.yaml"
INFO_ROOT="info"
FEATURE_ROOT="data/features"
DEVICE=0

python -m src.test \
  --config "$CONFIG" \
  --info "$INFO_ROOT/YS04.xlsx" \
  --wsi_dir "$FEATURE_ROOT" \
  --device $DEVICE \
  --save_filename YS04 \
  --fold_csv data/splits/YS04

python -m src.test \
  --config "$CONFIG" \
  --info "$INFO_ROOT/HMU_1.xlsx" \
  --wsi_dir "$FEATURE_ROOT" \
  --device $DEVICE \
  --save_filename HMU_1 \
  --fold_csv data/splits/HMU_1
