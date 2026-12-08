#!/usr/bin/env python3
"""
Persistence baseline evaluated with the SAME protocol as the Full UTAE test.

Forecast: NDVI of the last input acquisition (origin t0), repeated for each horizon.

Why this script and not eval_persistence_baseline.py:
  - that script always picks the FIRST valid window of each patch (window_strategy='first'),
    whereas the models use a randomly drawn window with a fixed seed -> different windows;
  - computes the NDVI with the old heuristic (separate division by 10 of NIR and red),
    i.e. with the NON-corrected targets of Section 2.1;
  - with --fold 1 it evaluates PASTIS fold 5 (uses PASTIS_FOLD_SEQUENCE[fold-1]);
  - with the filter it keeps/discards the window looking at all steps, not only t+K.

This script:
  - must be placed and run in the Full UTAE folder (uses src/dataset.py of that folder,
    with corrected NDVI, and imports from test_optimized_with_cloud_classifier_with_cnn-Copia.py
    the same cloud-mask, filter and metric functions);
  - reproduces the random window draws of the Full UTAE test: same seed (1),
    same test fold, and - like the Full model script - two passes over the dataset
    (the first for analysis only, the second for evaluation);
  - writes test_forecasting_results.json in the same format as the models
    (per_forecast_step block with forecast_step = K), read by tabelle_test_modelli.py;
  - with --reference_json it compares windows and pixels with the Full UTAE result:
    if they match, the persistence is evaluated on the same windows and the same pixels.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.utils.data as data

from src.dataset import PASTIS_Dataset
from src.utils import pad_collate

try:
    from src.dataset import compute_ndvi  # corrected version (Full UTAE)
except ImportError:  # fallback: same formula
    def compute_ndvi(x, eps=1e-6):
        nir, red = x[:, 7], x[:, 2]
        return torch.clamp((nir - red) / (nir + red + eps), -1.0, 1.0)


def load_test_module(script_name):
    path = Path.cwd() / script_name
    if not path.exists():
        raise FileNotFoundError(f"Test script not found: {path} (run from the Full UTAE folder)")
    spec = importlib.util.spec_from_file_location("forecast_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def persistence_map(dt, item, dates_in, K):
    """NDVI (corrected) at the last input acquisition, repeated K times: (K, H, W)."""
    id_patch = dt.id_patches[item]
    sat = dt.sats[0]
    x_raw = torch.from_numpy(
        np.load(os.path.join(dt.folder, f"DATA_{sat}", f"{sat}_{id_patch}.npy")).astype(np.float32)
    )
    dates = dt.get_dates(id_patch, sat).astype(np.float32)
    last_date = float(dates_in[-1])
    idx = np.where(np.isclose(dates, last_date))[0]
    if len(idx) != 1:
        raise RuntimeError(f"Patch {id_patch}: date of the last input {last_date} not found")
    ndvi_last = compute_ndvi(x_raw[int(idx[0]):int(idx[0]) + 1])[0]
    return ndvi_last.unsqueeze(0).expand(K, -1, -1).clone()


def main():
    ap = argparse.ArgumentParser(description="Persistence baseline with the Full UTAE protocol")
    ap.add_argument("--dataset_folder", required=True)
    ap.add_argument("--res_dir", required=True)
    ap.add_argument("--fold", required=True, type=int, help="PASTIS TEST fold (1..5), as in the --fold of the models")
    ap.add_argument("--forecast_steps", required=True, type=int)
    ap.add_argument("--input_steps", default=4, type=int)
    ap.add_argument("--forecast_lag_days", default=7.0, type=float)
    ap.add_argument("--ndvi_stress_threshold", default=0.4, type=float)
    ap.add_argument("--ref_date", default="2018-09-01")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--use_cloud_mask_test", action="store_true")
    ap.add_argument("--cloud_detector_weights", default="")
    ap.add_argument("--cloud_threshold", default=0.25, type=float)
    ap.add_argument("--min_valid_ratio", default=0.6, type=float)
    ap.add_argument("--cloud_mask_timesteps", default="forecast_target")
    ap.add_argument("--rdm_seed", default=1, type=int, help="seed of the model test (default 1)")
    ap.add_argument("--test_script", default="test_optimized_with_cloud_classifier_with_cnn-Copia.py")
    ap.add_argument("--reference_json", default="", help="test_forecasting_results.json of the Full UTAE (same fold/FS/condition)")
    cfg = ap.parse_args()

    ft = load_test_module(cfg.test_script)
    K = int(cfg.forecast_steps)
    ts = K - 1
    device = torch.device(cfg.device if (not cfg.device.startswith("cuda") or torch.cuda.is_available()) else "cpu")

    # same seed and same order of operations as the Full UTAE test
    np.random.seed(cfg.rdm_seed)
    torch.manual_seed(cfg.rdm_seed)

    out_dir = os.path.join(cfg.res_dir, f"Fold_{cfg.fold}")
    os.makedirs(out_dir, exist_ok=True)
    dt = PASTIS_Dataset(
        folder=cfg.dataset_folder, norm=True, reference_date=cfg.ref_date, mono_date=None,
        input_steps=cfg.input_steps, forecast_steps=K, forecast_lag_days=cfg.forecast_lag_days,
        ndvi_stress_threshold=cfg.ndvi_stress_threshold, target="forecasting", folds=[cfg.fold],
    )
    print(f"[PERSISTENCE] PASTIS test fold {cfg.fold} | patch: {len(dt)} | t+{K}")

    def loader():
        return data.DataLoader(dt, batch_size=1, shuffle=False, collate_fn=pad_collate, num_workers=0)

    # pass 1: as in the Full model script (preliminary analysis), consumes the same draws
    for _ in loader():
        pass

    cloud_model = None
    norm_mean = norm_std = None
    if isinstance(dt.norm, dict):
        norm_mean, norm_std = dt.norm[dt.sats[0]]
    if cfg.use_cloud_mask_test:
        if not cfg.cloud_detector_weights:
            raise ValueError("--use_cloud_mask_test richiede --cloud_detector_weights")
        cloud_model = ft.load_cloud_detector(cfg.cloud_detector_weights, device)
        print(f"[CLOUD MASK] threshold={cfg.cloud_threshold} min_valid_ratio={cfg.min_valid_ratio}")

    acc = ft.make_per_step_forecast_accumulator(K)
    n_orig = n_kept = 0
    valid_ratios = []

    # pass 2: evaluation
    with torch.no_grad():
        for item, batch in enumerate(loader()):
            (x, dates), targets = batch
            n_orig += 1
            ndvi_target = targets["ndvi_target"][0].to(device)
            pred = persistence_map(dt, item, dates[0].numpy(), K).to(device)
            mask = None
            if cloud_model is not None:
                s2_tgt = targets.get("s2_target_steps")
                s2_tgt = s2_tgt[0] if s2_tgt is not None else None
                vm = ft.build_cloud_valid_mask(
                    cloud_model, device, float(cfg.cloud_threshold), mode=cfg.cloud_mask_timesteps,
                    sample_x_normed=x[0].to(device), s2_target_steps_raw=s2_tgt,
                    norm_mean=norm_mean, norm_std=norm_std,
                )
                mask = vm.to(device)
                m = ft.compute_masked_ndvi_metrics(
                    pred, ndvi_target, mask, min_valid_ratio=float(cfg.min_valid_ratio),
                    ndvi_loss_type="mse", target_step=ts,
                )
                valid_ratios.append(m["valid_ratio"])
                if not m["keep_sample"]:
                    continue
            n_kept += 1
            ft.accumulate_per_step_ndvi_metrics(
                pred, ndvi_target, mask, acc,
                min_valid_ratio_step=float(cfg.min_valid_ratio) if cloud_model is not None else 0.0,
                target_step=ts,
            )

    per_step = ft.finalize_per_step_forecast_metrics(acc)
    top = ft.top_level_from_target_forecast_step(per_step, K)
    res = {
        "model": "persistence_last_input_ndvi",
        "num_samples": n_kept,
        "num_samples_original": n_orig,
        "num_samples_after_cloud_filter": n_kept,
        "mean_valid_ratio": float(np.mean(valid_ratios)) if valid_ratios else 1.0,
        "cloud_threshold": cfg.cloud_threshold if cloud_model is not None else None,
        "min_valid_ratio": cfg.min_valid_ratio if cloud_model is not None else None,
        "masked_evaluation": cloud_model is not None,
        "rdm_seed": cfg.rdm_seed,
        "top_level_aggregation": f"single_horizon_t_plus_{K}_only",
        **top,
        "per_forecast_step_metrics": per_step,
    }
    out = os.path.join(out_dir, "test_forecasting_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=4)

    blk = next(s for s in per_step["per_forecast_step"] if s["forecast_step"] == K)
    print(f"\n=== PERSISTENCE t+{K} | fold {cfg.fold} | {'with' if cloud_model else 'without'} filter ===")
    print(f"Windows: {blk['num_samples']}/{n_orig} | pixels: {blk['num_pixels']}")
    print(f"RMSE={top['ndvi_rmse']:.4f} MAE={top['ndvi_mae']:.4f} R2={top['ndvi_r2']:.4f} "
          f"MAPE={top['ndvi_mape']:.2f} F1 stress={top['stress_f1']:.4f}")
    print(f"[OK] {out}")

    if cfg.reference_json:
        with open(cfg.reference_json, encoding="utf-8") as f:
            ref = json.load(f)
        rb = next((s for s in ref["per_forecast_step_metrics"]["per_forecast_step"] if s["forecast_step"] == K), None)
        if rb is None:
            print("[COMPARISON] t+K block not found in the reference JSON")
        else:
            same = rb["num_samples"] == blk["num_samples"] and rb["num_pixels"] == blk["num_pixels"]
            print(f"[COMPARISON] Full UTAE: {rb['num_samples']} windows, {rb['num_pixels']} pixels | "
                  f"persistence: {blk['num_samples']} windows, {blk['num_pixels']} pixels -> "
                  f"{'SAME WINDOWS AND PIXELS' if same else 'DIFFERENT'}")


if __name__ == "__main__":
    main()
