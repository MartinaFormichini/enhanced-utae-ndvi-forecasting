# Enhanced U-TAE for multi-step NDVI and vegetation-condition forecasting

Code, cloud-detection data and trained models accompanying the article:

> M. Formichini, C. A. Avizzano. *Enhanced U-Temporal Attention Encoder for Multi-Step NDVI and Vegetation-Condition Forecasting from Sentinel-2 Time Series.* Sensors, 2026 (under review).

The model adapts the U-TAE architecture (Sainte Fare Garnot & Landrieu, ICCV 2021), originally developed for semantic and panoptic segmentation of Sentinel-2 image time series, to spatially explicit multi-step NDVI forecasting on the PASTIS dataset. It adds:

- a **Minimal Spatial Attention (MSA)** module, applied after the U-TAE spatial decoder on downsampled (32 × 32) feature maps;
- a **multi-task forecasting head** with four branches: pixel-wise NDVI maps, patch-level mean NDVI, a patch-level three-class vegetation-condition class and a pixel-wise three-class vegetation-condition map.

One model is trained for each forecasting horizon FS1–FS8 (lead times of 7–56 days). The vegetation-condition classes are derived from fixed NDVI thresholds (0.1 and 0.4). They describe NDVI-based canopy condition and are **not** validated measurements of physiological stress.

---

## Repository structure

| Folder | Content |
|---|---|
| `full_utae/` | **Full UTAE** (Multi-task + MSA), the proposed model, and `eval_persistence_samewindows.py` (persistence baseline evaluated on the same windows and pixels) |
| `base_utae/` | Base UTAE (NDVI map and mean NDVI outputs only) |
| `utae_msa/` | UTAE + MSA, without classification heads |
| `multitask_no_msa/` | UTAE + Multi-task heads, without MSA |
| `convlstm/` | ConvLSTM baseline |
| `pastis-rgb-cloud-detection/` | PASTIS-RGB cloud annotations, fold-specific U-Net cloud detectors (`cloud_detector/Fold_k/model.pth.tar`), `train_unet_pastis_rgb.py` and `test_cloud_detector.py` |

Each model folder has the same layout:

```
<model>/
├── train_ndvi_forecasting.py                               # training (use --mode forecasting)
├── test_optimized_with_cloud_classifier_with_cnn-Copia.py  # test, including the cloud-aware evaluation
└── src/
    ├── dataset.py         # PASTIS loader, NDVI computation, forecasting windows and targets
    ├── model_utils_*.py   # model definitions (Full UTAE: model_utils_minimal.py)
    ├── utils.py
    ├── backbones/         # U-TAE, L-TAE, ConvLSTM and other backbones (from the original U-TAE code)
    ├── learning/          # metrics and weight initialisation
    └── panoptic/          # PaPs code inherited from the original repository (not used for forecasting)
```

All options of a script are listed with `python <script>.py --help`.

### Correspondence between the code and the article (Full UTAE)

| Article | Code |
|---|---|
| U-TAE backbone (encoder widths 64-64-64-128, decoder widths 32-32-64-128, L-TAE with 16 heads) | `src/backbones/utae.py`, `src/backbones/ltae.py` |
| Minimal Spatial Attention (Section 2.4) | class `MinimalSpatialAttention` in `src/model_utils_minimal.py` (4 heads, d_model = 64, downsampling 128 → 32). In the model it is stored in the attribute `head.temporal_attention`; the name is kept for compatibility with the saved checkpoints. |
| Forecasting head with four branches (Section 2.5) | class `OptimizedForecastingHead` in `src/model_utils_minimal.py` |
| NDVI computation and forecasting targets (Section 2.1) | `src/dataset.py` |
| Loss weights (Section 2.6) | `--weight_ndvi_map`, `--weight_ndvi_mean`, `--weight_stress` (one value for both classification terms) |

### NDVI and labels

- **Bands.** PASTIS provides 10 Sentinel-2 bands in the order B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12.
- **NDVI.** NDVI is computed from the un-normalised reflectance as (B8A − B4) / (B8A + B4 + ε), i.e. channels 7 and 2. The z-score normalisation with the per-fold PASTIS statistics is applied afterwards, and only to the 10 input channels; NDVI targets stay in physical units.
- **Targets.** The target at t₀ + 7k days is linearly interpolated per pixel between the two acquisitions that bracket that date.
- **Classes.** 0 = healthy (NDVI ≥ 0.4), 1 = warning (0.1 ≤ NDVI < 0.4), 2 = critical (NDVI < 0.1). The patch-level class applies the same thresholds to the patch-mean NDVI.

---

## Requirements

Python 3.10 or later with a CUDA-capable GPU. Main packages:

```
torch
torchnet
numpy
pandas
geopandas
scikit-learn
joblib
matplotlib
```

## Data

Download PASTIS from the official repository (https://github.com/VSainteuf/pastis-benchmark) or Zenodo (https://zenodo.org/records/5012942) and pass its path with `--dataset_folder`. The official five-fold split is used: for each test fold, three folds are used for training and one for validation.

---

## Training

One model is trained for each forecasting horizon k = 1, …, 8 (`--forecast_steps k`, lead time 7k days) and each test fold f = 1, …, 5 (`--fold f`). Each run writes its checkpoints to `RES_DIR/Fold_f/`; the checkpoint selected on validation is `model_best_so_far.pth.tar`.

### Full UTAE (two stages, Section 2.6)

**Stage 1 – regression only (NDVI map and mean NDVI).** This stage trains the UTAE + MSA network without classification heads (folder `utae_msa/`), with the default loss weights λ₁ = 1.5 and λ₂ = 0.8 of that script. The same checkpoints are the UTAE + MSA configuration of the ablation study.

```bash
cd utae_msa
python train_ndvi_forecasting.py --mode forecasting --device cuda \
  --dataset_folder /path/to/PASTIS --res_dir ./results/utae_msa_fs<k> --fold <f> \
  --input_steps 4 --forecast_steps <k> --forecast_lag_days 7 \
  --batch_size 8 --epochs 150 --lr 0.00005 --lr_scheduler step --lr_step_size 15 --lr_gamma 0.3 \
  --ndvi_loss_type mae --ndvi_stress_threshold 0.4 \
  --warmup 0 --val_every 1 --val_after 0
```

**Stage 2 – multi-task fine-tuning with the four losses.** The Full UTAE (folder `full_utae/`) is initialised from the stage-1 checkpoint of the same horizon and fold, with the default loss weights λ₁ = 1.0, λ₂ = 0.5, λ₃ = λ₄ = 0.3 of that script. The vegetation-condition losses use a focal cross-entropy (γ = 2) with label smoothing 0.03.

```bash
cd full_utae
python train_ndvi_forecasting.py --mode forecasting --device cuda \
  --dataset_folder /path/to/PASTIS --res_dir ./results/full_utae_fs<k> --fold <f> \
  --input_steps 4 --forecast_steps <k> --forecast_lag_days 7 \
  --batch_size 8 --epochs 150 --lr 0.0001 --lr_scheduler step --lr_step_size 35 --lr_gamma 0.5 \
  --ndvi_loss_type mae --ndvi_stress_threshold 0.4 \
  --use_focal_stress --focal_gamma 2 --stress_label_smoothing 0.03 \
  --warmup 0 --val_every 1 --val_after 0 \
  --resume_path ./../utae_msa/results/utae_msa_fs<k>/Fold_<f>/model_best_so_far.pth.tar
```

### Other configurations of the ablation study

- `base_utae/`: Base UTAE, regression only (NDVI map and mean NDVI, λ₁ = 1.5, λ₂ = 0.8), with the same options as stage 1 of the Full UTAE:
  ```bash
  cd base_utae
  python train_ndvi_forecasting.py --mode forecasting --device cuda \
    --dataset_folder /path/to/PASTIS --res_dir ./results/base_utae_fs<k> --fold <f> \
    --input_steps 4 --forecast_steps <k> --forecast_lag_days 7 \
    --batch_size 8 --epochs 150 --lr 0.00005 --lr_scheduler step --lr_step_size 15 --lr_gamma 0.3 \
    --ndvi_loss_type mae --ndvi_stress_threshold 0.4 \
    --warmup 0 --val_every 1 --val_after 0
  ```
- `multitask_no_msa/`: multi-task heads without MSA, fine-tuned with the four losses from the Base UTAE checkpoint of the same horizon and fold, with the same options as stage 2 of the Full UTAE:
  ```bash
  cd multitask_no_msa
  python train_ndvi_forecasting.py --mode forecasting --device cuda --forecasting_head multitask_no_msa \
    --dataset_folder /path/to/PASTIS --res_dir ./results/multitask_no_msa_fs<k> --fold <f> \
    --input_steps 4 --forecast_steps <k> --forecast_lag_days 7 \
    --batch_size 8 --epochs 150 --lr 0.0001 --lr_scheduler step --lr_step_size 35 --lr_gamma 0.5 \
    --ndvi_loss_type mae --ndvi_stress_threshold 0.4 \
    --use_focal_stress --focal_gamma 2 --stress_label_smoothing 0.03 \
    --warmup 0 --val_every 1 --val_after 0 \
    --resume_path ./../base_utae/results/base_utae_fs<k>/Fold_<f>/model_best_so_far.pth.tar
  ```
- `convlstm/`: ConvLSTM baseline (`--forecasting_backbone convlstm`), trained in two stages with the same options as the Full UTAE: a regression stage (λ₁ = 1.5, λ₂ = 0.8) followed by multi-task fine-tuning with the four losses, initialised from the stage-1 checkpoint:
  ```bash
  cd convlstm
  # stage 1: regression only
  python train_ndvi_forecasting.py --mode forecasting --device cuda --forecasting_backbone convlstm --ndvi_only_loss \
    --dataset_folder /path/to/PASTIS --res_dir ./results/convlstm_stage1_fs<k> --fold <f> \
    --input_steps 4 --forecast_steps <k> --forecast_lag_days 7 \
    --batch_size 8 --epochs 150 --lr 0.00005 --lr_scheduler step --lr_step_size 15 --lr_gamma 0.3 \
    --ndvi_loss_type mae --ndvi_stress_threshold 0.4 \
    --warmup 0 --val_every 1 --val_after 0
  # stage 2: multi-task fine-tuning
  python train_ndvi_forecasting.py --mode forecasting --device cuda --forecasting_backbone convlstm \
    --dataset_folder /path/to/PASTIS --res_dir ./results/convlstm_fs<k> --fold <f> \
    --input_steps 4 --forecast_steps <k> --forecast_lag_days 7 \
    --batch_size 8 --epochs 150 --lr 0.0001 --lr_scheduler step --lr_step_size 35 --lr_gamma 0.5 \
    --weight_ndvi_map 1.0 --weight_ndvi_mean 0.5 --weight_stress 0.3 \
    --ndvi_loss_type mae --ndvi_stress_threshold 0.4 \
    --use_focal_stress --focal_gamma 2 --stress_label_smoothing 0.03 \
    --warmup 0 --val_every 1 --val_after 0 \
    --resume_path ./results/convlstm_stage1_fs<k>/Fold_<f>/model_best_so_far.pth.tar
  ```

See `python train_ndvi_forecasting.py --help` in each folder for the remaining options.

Gradient clipping (maximum norm 1.0) is applied inside the training loop.

## Evaluation

The same test script is used for all models. Run it from the folder of the model to be evaluated (so that the matching `src/` is used), pointing `--model_path` to the checkpoint of the corresponding horizon k and fold f, e.g. from the extracted trained models (see below):

```bash
cd full_utae      # or base_utae, utae_msa, multitask_no_msa, convlstm
python test_optimized_with_cloud_classifier_with_cnn-Copia.py \
  --mode forecasting --device cuda \
  --model_path /path/to/models/full_utae_fs<k>/Fold_<f>/model_best_so_far.pth.tar \
  --dataset_folder /path/to/PASTIS \
  --res_dir ./test_results/full_utae_fs<k> \
  --fold <f> \
  --input_steps 4 --forecast_steps <k> --forecast_lag_days 7 \
  --ndvi_stress_threshold 0.4 \
  --use_cloud_mask_test \
  --cloud_detector_weights ../pastis-rgb-cloud-detection/cloud_detector/Fold_<f>/model.pth.tar \
  --cloud_threshold 0.25 --min_valid_ratio 0.6
```

With `--use_cloud_mask_test`, the fold-specific U-Net cloud detector screens the acquisition closest to each target date; pixels with cloud probability above `--cloud_threshold` are excluded, and windows with fewer than `--min_valid_ratio` valid pixels are discarded (0.25 and 0.60, both selected on validation data, as in the article). Omit these three cloud options for the unfiltered evaluation. Use the cloud detector of the same fold as the test fold. All models and the persistence baseline are compared on identical windows and pixels.

---

## Trained models

The trained weights of all evaluated models are available in the
[**v1.0-models release**](https://github.com/MartinaFormichini/enhanced-utae-ndvi-forecasting/releases/tag/v1.0-models).

| Archive | Model |
|---|---|
| `full_utae_fs1` … `full_utae_fs8` | Full UTAE (Multi-task + MSA), horizons FS1–FS8 |
| `baseutae_fs1`, `baseutae_fs8` | Base UTAE |
| `msa_nomultitask_fs1`, `msa_nomultitask_fs8` | UTAE + MSA |
| `multitask_nomsa_fs1`, `multitask_nomsa_fs8` | UTAE + Multi-task (No MSA) |
| `convlstm_fs1`, `convlstm_fs8` | ConvLSTM |

Each archive contains `Fold_1` … `Fold_5`. The weights used for the results of the article are `MODEL/Fold_k/model_best_so_far.pth.tar`. `convlstm_fs1` is split by fold (`convlstm_fs1_Fold_1.zip` … `_Fold_5.zip`) because of the 2 GB file limit; extracting all archives into the same folder reconstructs the `models/` directory.

## Citation

If you use this code or the trained models, please cite the article above (full reference to be added after publication) and the original U-TAE paper:

```
@inproceedings{garnot2021panoptic,
  title     = {Panoptic Segmentation of Satellite Image Time Series with Convolutional Temporal Attention Networks},
  author    = {Sainte Fare Garnot, Vivien and Landrieu, Loic},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages     = {4852--4861},
  year      = {2021},
  doi       = {10.1109/ICCV48922.2021.00483}
}
```

## Acknowledgements

This code builds on the U-TAE / PaPs implementation by V. Sainte Fare Garnot and L. Landrieu (https://github.com/VSainteuf/utae-paps). This work was funded by the European Union – NextGenerationEU under the project "Centro Nazionale di Ricerca per le Tecnologie dell'Agricoltura" – Agritech.

## Contact

Martina Formichini – Institute of Intelligent Mechanics, Sant'Anna School of Advanced Studies, Pisa, Italy – martina.formichini@santannapisa.it
