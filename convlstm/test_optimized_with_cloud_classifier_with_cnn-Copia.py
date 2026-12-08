"""
Main script for panoptic experiments
Author: Vivien Sainte Fare Garnot (github/VSainteuf)
License: MIT
"""
# Build marker: ConvLSTM test without importing UTAE at start-up (per-step metrics included).
TEST_SCRIPT_BUILD_ID = "convlstm-test-2026-05-per-step-v3"

import argparse
import json
import os
import pprint
import sys
import traceback
from pathlib import Path

# Encoding fix for Windows (avoids errors with Unicode characters)
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data

assert "per-step-v3" in TEST_SCRIPT_BUILD_ID, "Updated copy of the test script required"

from src.dataset import PASTIS_Dataset
from src.utils import pad_collate
from sklearn.metrics import f1_score, accuracy_score
from sklearn.linear_model import LinearRegression
import joblib
import pickle

# Import ResNet for cloud detection
# Look for the resnet module in several possible paths
RESNET_AVAILABLE = False
current_path = Path(__file__).resolve()

# List of possible paths for resnet.py
possible_paths = [
    current_path.parent / "domain-adaptation-cloud-detection-main",
    current_path.parent.parent / "domain-adaptation-cloud-detection-main",
    current_path.parent.parent.parent / "domain-adaptation-cloud-detection-main",
    current_path.parent / "domain-adaptation-cloud-detection-main" / "domain-adaptation-cloud-detection-main",
    current_path.parent.parent / "domain-adaptation-cloud-detection-main" / "domain-adaptation-cloud-detection-main",
    current_path.parent.parent.parent / "domain-adaptation-cloud-detection-main" / "domain-adaptation-cloud-detection-main",
]

# Look for resnet.py in the possible paths
resnet_path = None
for path in possible_paths:
    resnet_file = path / "resnet.py"
    if resnet_file.exists():
        resnet_path = path
        sys.path.insert(0, str(path))
        print(f"[OK] Found resnet.py in: {path}")
        break

# Try to import
if resnet_path is not None:
    try:
        from resnet import ResNet18, ResNet34, ResNet50
        RESNET_AVAILABLE = True
        print(f"[OK] resnet module imported successfully (ResNet18, ResNet34, ResNet50 available)")
    except ImportError as e:
        RESNET_AVAILABLE = False
        print(f"[WARNING] Error importing resnet: {e}")
else:
    RESNET_AVAILABLE = False
    print("[WARNING] resnet module not found. Cloud filter disabled.")
    print(f"   Paths searched:")
    for path in possible_paths:
        print(f"     - {path}")


# ===============================
# "SAFE" METRIC FUNCTIONS
# ===============================
def safe_r2_score(y_true, y_pred):
    """Computes R² safely"""
    try:
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        
        # Remove NaN and Inf values
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        
        if len(y_true) == 0:
            return 0.0
            
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        
        if ss_tot == 0:
            return 0.0
            
        r2 = 1 - (ss_res / ss_tot)
        return max(-1.0, min(1.0, r2))  # Clamp between -1 and 1
    except Exception as e:
        print(f"Error computing R²: {e}")
        return 0.0


def safe_explained_variance(y_true, y_pred):
    """Computes Explained Variance safely"""
    try:
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        
        # Remove NaN and Inf values
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        
        if len(y_true) == 0:
            return 0.0
            
        numerator = np.sum((y_true - y_pred) ** 2)
        denominator = np.sum((y_true - np.mean(y_true)) ** 2)
        
        if denominator == 0:
            return 0.0
            
        explained_var = 1 - (numerator / denominator)
        return max(-1.0, min(1.0, explained_var))
    except Exception as e:
        print(f"Error computing explained variance: {e}")
        return 0.0


def safe_correlation(y_true, y_pred):
    """Computes correlation safely"""
    try:
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        
        # Remove NaN and Inf values
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        
        if len(y_true) < 2:
            return 0.0
            
        corr = np.corrcoef(y_true, y_pred)[0, 1]
        return 0.0 if np.isnan(corr) else corr
    except Exception as e:
        print(f"Error computing correlation: {e}")
        return 0.0


def safe_mape(y_true, y_pred, epsilon=1e-8, max_mape=None):
    """
    Symmetric-max variant of MAPE, identical to the one used in
    `ndvi_gridcell_forecast_stats.py` (`_per_cell_mape_percent`,
    `mae_rmse_mape_cells`, `error_grid_stats`).

    Formula:
        MAPE = (1/|S|) * Σ_{i in S} |y_i - ŷ_i| / max(|y_i|, |ŷ_i|) * 100%
        S    = { i : y_i, ŷ_i finiti AND max(|y_i|,|ŷ_i|) > epsilon }

    Differences with respect to the classic MAPE:
    - denominator = max(|y|, |ŷ|) instead of |y| -> symmetric and naturally
      bounded (per cell ≤ 100% if sign(y)=sign(ŷ), ≤ 200% otherwise);
    - no artificial clipping at 100% is needed;
    - the filter is on the denominator (max(|y|,|ŷ|) > epsilon) instead of on |y|>0.01,
      so almost all pixels are included in the computation.

    Args:
        y_true: NumPy array (float) - reference values (target).
        y_pred: NumPy array (float) - predicted values.
        epsilon: minimum threshold on the denominator max(|y|,|ŷ|) to avoid 0/0
                 (default 1e-8, as in `ndvi_gridcell_forecast_stats.py`).
        max_mape: ignored; kept only for signature compatibility.

    Returns:
        MAPE as a percentage (float). 0.0 if there is no valid pair.
    """
    try:
        y_true = np.asarray(y_true, dtype=np.float64).flatten()
        y_pred = np.asarray(y_pred, dtype=np.float64).flatten()

        diff = y_true - y_pred
        den = np.maximum(np.abs(y_true), np.abs(y_pred))
        mask = np.isfinite(diff) & np.isfinite(den) & (den > float(epsilon))

        if not np.any(mask):
            return 0.0

        mape = float(np.mean(np.abs(diff[mask]) / den[mask]) * 100.0)
        return mape if np.isfinite(mape) else 0.0
    except Exception as e:
        print(f"Error computing MAPE: {e}")
        return 0.0


def safe_smape(y_true, y_pred):
    """
    Computes sMAPE (Symmetric Mean Absolute Percentage Error) safely.
    
    Formula: sMAPE = (1/n) * Σ |yi - ŷi| / ((|yi| + |ŷi|) / 2) * 100%
    
    The sMAPE is more stable than the MAPE when the target values are small or close to zero.
    The sMAPE is always bounded between 0% and 200%, but typically stays below 100%.
    
    Args:
        y_true: true values
        y_pred: predicted values
    
    Returns:
        sMAPE as a percentage (float), always <= 200%
    """
    try:
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        
        # Remove NaN and Inf values
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        
        if len(y_true) == 0:
            return 0.0
        
        # Compute sMAPE: |yi - ŷi| / ((|yi| + |ŷi|) / 2) * 100%
        numerator = np.abs(y_true - y_pred)
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
        
        # Avoid division by zero (when both are zero, the error is zero)
        valid_mask = denominator > 1e-8
        if valid_mask.sum() == 0:
            return 0.0
        
        numerator_valid = numerator[valid_mask]
        denominator_valid = denominator[valid_mask]
        
        percentage_errors = (numerator_valid / denominator_valid) * 100.0
        
        # Remove any remaining NaN or Inf
        percentage_errors = percentage_errors[np.isfinite(percentage_errors)]
        
        if len(percentage_errors) == 0:
            return 0.0
        
        smape = np.mean(percentage_errors)
        # Clamp at 200% (theoretical upper bound of sMAPE)
        smape = min(smape, 200.0) if np.isfinite(smape) else 0.0
        return smape
    except Exception as e:
        print(f"Error computing sMAPE: {e}")
        return 0.0


def calculate_error_percentages(y_true, y_pred, thresholds=[0.1, 0.2]):
    """Compute the percentage of predictions within error thresholds"""
    try:
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        
        # Remove NaN and Inf values
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        
        if len(y_true) == 0:
            return {f'within_{int(t*100)}pct': 0.0 for t in thresholds}
        
        results = {}
        for threshold in thresholds:
            # Compute the percentage error with protection against division by zero
            denominator = np.abs(y_true) + 1e-8  # Avoid division by zero
            error_pct = np.abs((y_pred - y_true) / denominator)
            within_threshold = np.mean(error_pct <= threshold)
            results[f'within_{int(threshold*100)}pct'] = within_threshold
            
        return results
    except Exception as e:
        print(f"Error computing error percentages: {e}")
        return {f'within_{int(t*100)}pct': 0.0 for t in thresholds}


def compute_stress_ternary_iou_from_ndvi(ndvi_true, ndvi_pred):
    """
    Compute IoU for ternary stress derived from NDVI:
      - class_healthy: NDVI >= 0.4
      - class_warning: 0.1 <= NDVI < 0.4
      - class_critical: NDVI < 0.1
    """
    def _safe_iou(mask_true, mask_pred):
        inter = np.logical_and(mask_true, mask_pred).sum()
        union = np.logical_or(mask_true, mask_pred).sum()
        if union == 0:
            return 1.0
        return float(inter / union)

    true_healthy = ndvi_true >= 0.4
    pred_healthy = ndvi_pred >= 0.4

    true_warning = (ndvi_true >= 0.1) & (ndvi_true < 0.4)
    pred_warning = (ndvi_pred >= 0.1) & (ndvi_pred < 0.4)

    true_critical = ndvi_true < 0.1
    pred_critical = ndvi_pred < 0.1

    iou_healthy = _safe_iou(true_healthy, pred_healthy)
    iou_warning = _safe_iou(true_warning, pred_warning)
    iou_critical = _safe_iou(true_critical, pred_critical)

    return {
        "stress_iou_healthy_ge_0_4": iou_healthy,
        "stress_iou_warning_0_1_0_4": iou_warning,
        "stress_iou_critical_lt_0_1": iou_critical,
        "stress_iou_macro": float((iou_healthy + iou_warning + iou_critical) / 3.0),
    }


def compute_stress_ternary_classes_from_ndvi(ndvi_values):
    """0=healthy (>=0.4), 1=warning ([0.1,0.4)), 2=critical (<0.1)."""
    cls = np.zeros_like(ndvi_values, dtype=np.int64)
    cls[(ndvi_values >= 0.1) & (ndvi_values < 0.4)] = 1
    cls[ndvi_values < 0.1] = 2
    return cls


def compute_stress_ternary_metrics_from_classes(y_true_cls, y_pred_cls):
    """Accuracy + macro precision/recall/f1 + per-class and macro IoU."""
    num_classes = 3
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true_cls.reshape(-1), y_pred_cls.reshape(-1)):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1

    total = cm.sum()
    acc = float(np.trace(cm) / total) if total > 0 else 0.0

    precisions, recalls, f1s, ious = [], [], [], []
    per_class = {}
    class_names = ["healthy_ge_0_4", "warning_0_1_0_4", "critical_lt_0_1"]
    for i, name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        ious.append(iou)
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou,
            "support": int(cm[i, :].sum()),
        }

    return {
        "accuracy": acc,
        "precision_macro": float(np.mean(precisions)),
        "recall_macro": float(np.mean(recalls)),
        "f1_macro": float(np.mean(f1s)),
        "iou_macro": float(np.mean(ious)),
        "per_class": per_class,
    }


def calculate_step_metrics(
    ndvi_pred, ndvi_target, stress_pred, stress_target, forecast_steps, stress_prob_threshold=0.4
):
    """Compute metrics for each time step"""
    step_metrics = {
        'ndvi_rmse': [],
        'ndvi_r2': [],
        'ndvi_corr': [],
        'stress_f1': [],
        'stress_acc': []
    }
    
    for step in range(forecast_steps):
        # NDVI metrics for this step
        ndvi_step_pred = ndvi_pred[:, step, :, :].flatten()
        ndvi_step_target = ndvi_target[:, step, :, :].flatten()
        
        rmse = np.sqrt(np.mean((ndvi_step_pred - ndvi_step_target) ** 2))
        r2 = safe_r2_score(ndvi_step_target, ndvi_step_pred)
        corr = safe_correlation(ndvi_step_target, ndvi_step_pred)
        
        step_metrics['ndvi_rmse'].append(rmse)
        step_metrics['ndvi_r2'].append(r2)
        step_metrics['ndvi_corr'].append(corr)
        
        # Stress metrics for this step
        stress_step_pred = stress_pred[:, step, :].flatten()
        stress_step_target = stress_target[:, step, :].flatten()
        
        # Convert to binary for the metrics
        stress_pred_binary = (stress_step_pred > stress_prob_threshold).astype(int)
        stress_target_binary = stress_step_target.astype(int)
        
        f1 = f1_score(stress_target_binary, stress_pred_binary, average='binary')
        acc = accuracy_score(stress_target_binary, stress_pred_binary)
        
        step_metrics['stress_f1'].append(f1)
        step_metrics['stress_acc'].append(acc)
    
    return step_metrics


# ===============================
# FUNCTIONS FOR THE LEGACY CLOUD FILTER (ResNet50)
# ===============================
def load_resnet_cloud_detector(checkpoint_path, device, backbone='resnet50'):
    """
    Load the ResNet cloud-detector model from the checkpoint.
    
    Args:
        checkpoint_path: path to the cloud-detector checkpoint
        device: device on which to load the model
        backbone: backbone name ('resnet50', 'resnet18', 'resnet34', etc.)
    
    Returns:
        ResNet model in eval mode
    """
    if not RESNET_AVAILABLE:
        raise ImportError("resnet module not available. Install the required dependencies.")
    
    print(f"Loading cloud detector from: {checkpoint_path}")
    
    # Build the ResNet model for cloud detection (2 classes: clear/cloudy, 3 RGB bands)
    backbone_lower = backbone.lower()
    if backbone_lower == 'resnet50':
        cloud_model = ResNet50(num_classes=2, num_bands=3)
    elif backbone_lower == 'resnet18':
        cloud_model = ResNet18(num_classes=2, num_bands=3)
    elif backbone_lower == 'resnet34':
        cloud_model = ResNet34(num_classes=2, num_bands=3)
    else:
        raise ValueError(f"Backbone {backbone} not supported. Use 'resnet18', 'resnet34' or 'resnet50'.")
    
    # Load checkpoint
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Extract state_dict
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # Load weights
    cloud_model.load_state_dict(state_dict, strict=False)
    cloud_model = cloud_model.to(device)
    cloud_model.eval()
    
    print("[OK] Cloud detector loaded successfully")
    return cloud_model


class _CloudDoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _CloudUNet(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 2, base_channels: int = 32) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 16

        self.enc1 = _CloudDoubleConv(in_channels, c1)
        self.enc2 = _CloudDoubleConv(c1, c2)
        self.enc3 = _CloudDoubleConv(c2, c3)
        self.enc4 = _CloudDoubleConv(c3, c4)
        self.bottleneck = _CloudDoubleConv(c4, c5)

        self.pool = nn.MaxPool2d(2)

        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.dec4 = _CloudDoubleConv(c4 + c4, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = _CloudDoubleConv(c3 + c3, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = _CloudDoubleConv(c2 + c2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = _CloudDoubleConv(c1 + c1, c1)

        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        return self.head(d1)


def _infer_cloud_detector_spec(state_dict):
    first_weight = state_dict.get("enc1.block.0.weight")
    head_weight = state_dict.get("head.weight")
    if first_weight is None or head_weight is None:
        raise KeyError(
            "Cloud-detector checkpoint not compatible with the expected RGB U-Net "
            "(missing keys: 'enc1.block.0.weight' and/or 'head.weight')."
        )
    in_channels = int(first_weight.shape[1])
    base_channels = int(first_weight.shape[0])
    num_classes = int(head_weight.shape[0])
    return in_channels, num_classes, base_channels


def load_cloud_detector(checkpoint_path, device):
    """
    Loads the RGB U-Net cloud detector used for the masked test-time evaluation.
    The checkpoint is compatible with the `train_unet_pastis_rgb.py` script.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Cloud-detector checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("model_state_dict") or checkpoint.get("state_dict") or checkpoint
    else:
        state_dict = checkpoint

    in_channels, num_classes, base_channels = _infer_cloud_detector_spec(state_dict)
    cloud_model = _CloudUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        base_channels=base_channels,
    ).to(device)
    missing, unexpected = cloud_model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[CLOUD MASK TEST] Missing U-Net keys: {missing}")
    if unexpected:
        print(f"[CLOUD MASK TEST] Unexpected U-Net keys: {unexpected}")
    cloud_model.eval()
    print(
        f"[CLOUD MASK TEST] U-Net cloud detector loaded from: {checkpoint_path} "
        f"(in_channels={in_channels}, num_classes={num_classes}, base_channels={base_channels})"
    )
    return cloud_model


def _arg_was_provided(flag_name: str) -> bool:
    return any(arg == flag_name or arg.startswith(f"{flag_name}=") for arg in sys.argv[1:])


def _get_effective_cloud_threshold(config):
    if getattr(config, "use_cloud_mask_test", False):
        return float(getattr(config, "cloud_threshold", 0.4))
    if _arg_was_provided("--cloud_threshold"):
        return float(config.cloud_threshold)
    return 0.5


def extract_cloud_input_rgb(sample_x, norm_mean=None, norm_std=None):
    """
    Last input time step (legacy). Prefer build_cloud_valid_mask with forecast_target.
    """
    return s2_frame_to_cloud_rgb(
        sample_x[-1],
        norm_mean=norm_mean,
        norm_std=norm_std,
        denormalize=True,
    )


def s2_frame_to_cloud_rgb(s2_frame, norm_mean=None, norm_std=None, denormalize=False):
    """Convert an S2 frame (C,H,W) to RGB for the cloud U-Net."""
    frame = s2_frame.detach().cpu().to(torch.float32)
    if denormalize and norm_mean is not None and norm_std is not None:
        mean_t = norm_mean.detach().cpu().to(torch.float32).view(-1, 1, 1)
        std_t = norm_std.detach().cpu().to(torch.float32).view(-1, 1, 1)
        frame = frame * (std_t + 1e-6) + mean_t
    return convert_pastis_to_rgb(frame, normalize=True)


def build_cloud_valid_mask(
    cloud_model,
    device,
    threshold,
    *,
    mode,
    sample_x_normed=None,
    s2_target_steps_raw=None,
    norm_mean=None,
    norm_std=None,
):
    """
    Build pixel-wise masks for cloud filtering.

    Returns:
        valid_mask: (H,W) if mode=='last_input', otherwise (T,H,W) with T = input_steps or forecast_steps.

    mode:
        - last_input: last input frame only (previous behaviour)
        - input_all: one frame per input timestep
        - forecast_target: one frame per forecast step (S2 at the date closest to the NDVI target)
    """
    masks = []
    if mode == "last_input":
        if sample_x_normed is None:
            raise ValueError("sample_x_normed required for mode=last_input")
        rgb = extract_cloud_input_rgb(sample_x_normed, norm_mean=norm_mean, norm_std=norm_std)
        prob = predict_cloud_mask(cloud_model, rgb, device)
        return prob < float(threshold)

    if mode == "input_all":
        if sample_x_normed is None:
            raise ValueError("sample_x_normed required for mode=input_all")
        for t in range(sample_x_normed.shape[0]):
            rgb = s2_frame_to_cloud_rgb(
                sample_x_normed[t],
                norm_mean=norm_mean,
                norm_std=norm_std,
                denormalize=True,
            )
            prob = predict_cloud_mask(cloud_model, rgb, device)
            masks.append(prob < float(threshold))
        return torch.stack(masks, dim=0)

    if mode == "forecast_target":
        if s2_target_steps_raw is None:
            raise ValueError("s2_target_steps required for mode=forecast_target (from the dataset)")
        for s in range(s2_target_steps_raw.shape[0]):
            rgb = convert_pastis_to_rgb(s2_target_steps_raw[s].cpu().float(), normalize=True)
            prob = predict_cloud_mask(cloud_model, rgb, device)
            masks.append(prob < float(threshold))
        return torch.stack(masks, dim=0)

    raise ValueError(f"cloud_mask_timesteps not supported: {mode}")


def align_mask_to_forecast_steps(valid_mask, forecast_steps):
    """Porta (H,W) o (T,H,W) a (forecast_steps,H,W)."""
    if valid_mask.ndim == 2:
        return valid_mask.unsqueeze(0).expand(forecast_steps, -1, -1)
    if valid_mask.ndim != 3:
        raise ValueError(f"valid_mask attesa 2D o 3D, ricevuto {tuple(valid_mask.shape)}")
    t_masks = valid_mask.shape[0]
    if t_masks == forecast_steps:
        return valid_mask
    if t_masks > forecast_steps:
        return valid_mask[:forecast_steps]
    # Fewer masks than forecast steps: repeat the last one
    pad = valid_mask[-1:].expand(forecast_steps - t_masks, -1, -1)
    return torch.cat([valid_mask, pad], dim=0)


def predict_cloud_mask(cloud_model, rgb_image, device):
    """
    Produce a 128x128 cloud probability map aligned with pred_ndvi and target_ndvi.
    """
    if rgb_image.dim() != 3:
        raise ValueError(f"RGB image expected with shape (3,H,W), received {tuple(rgb_image.shape)}")
    with torch.no_grad():
        logits = cloud_model(rgb_image.unsqueeze(0).to(device))
        if logits.shape[-2:] != rgb_image.shape[-2:]:
            logits = F.interpolate(logits, size=rgb_image.shape[-2:], mode="bilinear", align_corners=False)
        if logits.shape[1] == 1:
            cloud_prob = torch.sigmoid(logits[:, 0])
        else:
            probs = torch.softmax(logits, dim=1)
            if logits.shape[1] == 2:
                cloud_prob = probs[:, 1]
            else:
                cloud_prob = 1.0 - probs[:, 0]
    return cloud_prob.squeeze(0).detach().cpu()


def _masked_ndvi_loss(pred, target, ndvi_loss_type):
    if ndvi_loss_type == "mse":
        return F.mse_loss(pred, target)
    if ndvi_loss_type == "mse_mae":
        return 0.7 * F.mse_loss(pred, target) + 0.3 * F.l1_loss(pred, target)
    if ndvi_loss_type == "mae":
        return F.l1_loss(pred, target)
    if ndvi_loss_type == "huber":
        return F.huber_loss(pred, target, delta=0.1)
    return F.mse_loss(pred, target)


def compute_masked_ndvi_metrics(pred_ndvi, target_ndvi, valid_mask, *, min_valid_ratio=0.3, ndvi_loss_type="mse"):
    valid_mask = valid_mask.to(dtype=torch.bool, device=pred_ndvi.device)
    valid_mask = align_mask_to_forecast_steps(valid_mask, pred_ndvi.shape[0])
    valid_ratio = float(valid_mask.float().mean().item())
    if valid_ratio < float(min_valid_ratio) or not torch.any(valid_mask):
        return {"keep_sample": False, "valid_ratio": valid_ratio}

    pred_values = []
    target_values = []
    map_losses = []
    mean_losses = []
    for step in range(pred_ndvi.shape[0]):
        mask_step = valid_mask[step]
        if not torch.any(mask_step):
            continue
        pred_valid = pred_ndvi[step][mask_step]
        target_valid = target_ndvi[step][mask_step]
        if pred_valid.numel() == 0:
            continue
        pred_values.append(pred_valid.detach().cpu().numpy())
        target_values.append(target_valid.detach().cpu().numpy())
        map_losses.append(float(_masked_ndvi_loss(pred_valid, target_valid, ndvi_loss_type).item()))
        pred_mean = pred_valid.mean().view(1)
        target_mean = target_valid.mean().view(1)
        mean_losses.append(float(_masked_ndvi_loss(pred_mean, target_mean, ndvi_loss_type).item()))

    if not pred_values:
        return {"keep_sample": False, "valid_ratio": valid_ratio}

    ndvi_pred_flat = np.concatenate(pred_values, axis=0)
    ndvi_target_flat = np.concatenate(target_values, axis=0)
    error_pct = calculate_error_percentages(ndvi_target_flat, ndvi_pred_flat)
    return {
        "keep_sample": True,
        "valid_ratio": valid_ratio,
        "ndvi_pred_flat": ndvi_pred_flat,
        "ndvi_target_flat": ndvi_target_flat,
        "ndvi_map_loss": float(np.mean(map_losses)) if map_losses else 0.0,
        "ndvi_mean_loss": float(np.mean(mean_losses)) if mean_losses else 0.0,
        "rmse": float(np.sqrt(np.mean((ndvi_pred_flat - ndvi_target_flat) ** 2))),
        "mae": float(np.mean(np.abs(ndvi_pred_flat - ndvi_target_flat))),
        "mape": safe_mape(ndvi_target_flat, ndvi_pred_flat),
        "corr": safe_correlation(ndvi_target_flat, ndvi_pred_flat),
        "r2": safe_r2_score(ndvi_target_flat, ndvi_pred_flat),
        "explained_var": safe_explained_variance(ndvi_target_flat, ndvi_pred_flat),
        "within_10pct": error_pct["within_10pct"],
        "within_20pct": error_pct["within_20pct"],
    }


def make_per_step_forecast_accumulator(n_steps: int) -> dict:
    """Buffer for NDVI/stress metrics computed separately for each horizon."""
    return {
        "ndvi_pred": [[] for _ in range(n_steps)],
        "ndvi_target": [[] for _ in range(n_steps)],
        "valid_ratios": [[] for _ in range(n_steps)],
        "samples_with_step": [0] * n_steps,
    }


def accumulate_per_step_ndvi_metrics(
    pred_ndvi: torch.Tensor,
    target_ndvi: torch.Tensor,
    valid_mask: torch.Tensor | None,
    accumulator: dict,
    *,
    min_valid_ratio_step: float = 0.0,
) -> None:
    """
    Accumulates NDVI pixels per single forecast step (different steps are not concatenated).

    Each step k uses only the mask valid_mask[k]. If min_valid_ratio_step > 0,
    the step is included only if the fraction of clear pixels on that step is sufficient.
    """
    n_steps = pred_ndvi.shape[0]
    if valid_mask is None:
        valid_mask = torch.ones(
            n_steps,
            *pred_ndvi.shape[1:],
            dtype=torch.bool,
            device=pred_ndvi.device,
        )
    else:
        valid_mask = align_mask_to_forecast_steps(valid_mask, n_steps).to(
            dtype=torch.bool, device=pred_ndvi.device
        )

    for step in range(n_steps):
        mask_step = valid_mask[step]
        if not torch.any(mask_step):
            continue
        ratio = float(mask_step.float().mean().item())
        if ratio < float(min_valid_ratio_step):
            continue
        pred_valid = pred_ndvi[step][mask_step].detach().cpu().numpy()
        tgt_valid = target_ndvi[step][mask_step].detach().cpu().numpy()
        if pred_valid.size == 0:
            continue
        accumulator["ndvi_pred"][step].append(pred_valid)
        accumulator["ndvi_target"][step].append(tgt_valid)
        accumulator["valid_ratios"][step].append(ratio)
        accumulator["samples_with_step"][step] += 1


def clear_mask_to_pixel_mask(clear_mask: np.ndarray, height: int, width: int) -> torch.Tensor:
    """From (T,) boolean (clear/cloudy timestep) to (T, H, W) for accumulate_per_step."""
    t = int(clear_mask.shape[0])
    mask = torch.zeros(t, height, width, dtype=torch.bool)
    for step in range(t):
        if bool(clear_mask[step]):
            mask[step] = True
    return mask


def finalize_per_step_forecast_metrics(accumulator: dict) -> dict:
    """NDVI/stress metrics for each forecast step (1-based in the output)."""
    n_steps = len(accumulator["ndvi_pred"])
    steps_out = []
    for step in range(n_steps):
        preds = accumulator["ndvi_pred"][step]
        tgts = accumulator["ndvi_target"][step]
        entry = {
            "forecast_step": step + 1,
            "horizon_index": step,
            "num_pixels": 0,
            "num_samples": int(accumulator["samples_with_step"][step]),
            "mean_valid_ratio": None,
            "ndvi_rmse": None,
            "ndvi_mae": None,
            "ndvi_mape": None,
            "ndvi_r2": None,
            "ndvi_correlation": None,
            "stress_accuracy": None,
            "stress_precision_macro": None,
            "stress_recall_macro": None,
            "stress_f1_macro": None,
            "stress_iou_macro": None,
        }
        if not preds:
            steps_out.append(entry)
            continue

        pred_flat = np.concatenate(preds, axis=0)
        tgt_flat = np.concatenate(tgts, axis=0)
        stress_true = compute_stress_ternary_classes_from_ndvi(tgt_flat)
        stress_pred = compute_stress_ternary_classes_from_ndvi(pred_flat)
        stress_m = compute_stress_ternary_metrics_from_classes(stress_true, stress_pred)
        error_pct = calculate_error_percentages(tgt_flat, pred_flat)

        entry.update(
            {
                "num_pixels": int(pred_flat.size),
                "mean_valid_ratio": float(np.mean(accumulator["valid_ratios"][step])),
                "ndvi_rmse": float(np.sqrt(np.mean((pred_flat - tgt_flat) ** 2))),
                "ndvi_mae": float(np.mean(np.abs(pred_flat - tgt_flat))),
                "ndvi_mape": float(safe_mape(tgt_flat, pred_flat)),
                "ndvi_r2": float(safe_r2_score(tgt_flat, pred_flat)),
                "ndvi_correlation": float(safe_correlation(tgt_flat, pred_flat)),
                "ndvi_within_10pct": float(error_pct["within_10pct"]),
                "ndvi_within_20pct": float(error_pct["within_20pct"]),
                "stress_accuracy": float(stress_m["accuracy"]),
                "stress_precision_macro": float(stress_m["precision_macro"]),
                "stress_recall_macro": float(stress_m["recall_macro"]),
                "stress_f1_macro": float(stress_m["f1_macro"]),
                "stress_iou_macro": float(stress_m["iou_macro"]),
            }
        )
        steps_out.append(entry)

    return {
        "num_forecast_steps": n_steps,
        "per_forecast_step": steps_out,
        "note": (
            "Each forecast_step k uses only pixels from horizon k (not concatenated "
            "with steps 1..k-1). Compare horizons across runs with the same trained "
            "forecast_steps (e.g. fs=8 model, read entry forecast_step=8 for t+8)."
        ),
    }


def print_per_step_forecast_summary(per_step_results: dict) -> None:
    """Compact table for log/console."""
    steps = per_step_results.get("per_forecast_step", [])
    if not steps:
        return
    print("\n=== METRICS PER FORECAST STEP (horizon k only, not concatenated) ===")
    print(
        f"{'Step':>4} | {'N pix':>10} | {'N samp':>6} | {'valid%':>7} | "
        f"{'RMSE':>7} | {'R²':>7} | {'Str Acc':>7} | {'Str P':>7}"
    )
    for s in steps:
        vr = s["mean_valid_ratio"]
        vr_s = f"{vr:.3f}" if vr is not None else "  n/a"
        rmse = s["ndvi_rmse"]
        rmse_s = f"{rmse:.4f}" if rmse is not None else "   n/a"
        r2 = s["ndvi_r2"]
        r2_s = f"{r2:.4f}" if r2 is not None else "   n/a"
        acc = s["stress_accuracy"]
        acc_s = f"{acc:.4f}" if acc is not None else "   n/a"
        prec = s["stress_precision_macro"]
        prec_s = f"{prec:.4f}" if prec is not None else "   n/a"
        print(
            f"{s['forecast_step']:>4} | {s['num_pixels']:>10} | {s['num_samples']:>6} | "
            f"{vr_s:>7} | {rmse_s:>7} | {r2_s:>7} | {acc_s:>7} | {prec_s:>7}"
        )


def ndvi_values_to_stress_class_tensor(ndvi_values: torch.Tensor) -> torch.Tensor:
    """0=healthy, 1=warning, 2=critical — same thresholds as the ternary metrics."""
    cls = torch.zeros_like(ndvi_values, dtype=torch.long)
    cls[(ndvi_values >= 0.1) & (ndvi_values < 0.4)] = 1
    cls[ndvi_values < 0.1] = 2
    return cls


def compute_masked_stress_losses(
    stress_global_pred: torch.Tensor,
    stress_map_pred: torch.Tensor,
    ndvi_target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[float, float]:
    """
    Stress loss on clear pixels/steps only (same valid_mask as the NDVI masked eval).

    - stress_map: pixel-wise CE on the pixels with valid_mask=True only
    - stress_global: CE per step with at least one clear pixel; target = class
      from the mean NDVI over the clear pixels (consistent with the mask)
    """
    valid_mask = valid_mask.to(dtype=torch.bool, device=ndvi_target.device)
    valid_mask = align_mask_to_forecast_steps(valid_mask, ndvi_target.shape[0])

    map_losses: list[torch.Tensor] = []
    global_losses: list[torch.Tensor] = []

    n_steps = ndvi_target.shape[0]
    for step in range(n_steps):
        mask_step = valid_mask[step]
        if not torch.any(mask_step):
            continue

        tgt_ndvi_clear = ndvi_target[step][mask_step]
        tgt_cls_step = ndvi_values_to_stress_class_tensor(tgt_ndvi_clear.mean().view(1))
        global_losses.append(
            F.cross_entropy(stress_global_pred[step].unsqueeze(0), tgt_cls_step)
        )

        stress_map_target = torch.zeros_like(ndvi_target[step], dtype=torch.long)
        stress_map_target[(ndvi_target[step] >= 0.1) & (ndvi_target[step] < 0.4)] = 1
        stress_map_target[ndvi_target[step] < 0.1] = 2

        logits_hwc = stress_map_pred[step]
        if logits_hwc.shape[-1] != 3:
            raise ValueError(f"stress_map_pred atteso (H,W,3), ricevuto {tuple(logits_hwc.shape)}")
        logits_chw = logits_hwc.permute(2, 0, 1)
        logits_clear = logits_chw[:, mask_step].transpose(0, 1)
        tgt_clear = stress_map_target[mask_step]
        if logits_clear.numel() > 0:
            map_losses.append(F.cross_entropy(logits_clear, tgt_clear))

    loss_global = float(torch.stack(global_losses).mean().item()) if global_losses else 0.0
    loss_map = float(torch.stack(map_losses).mean().item()) if map_losses else 0.0
    return loss_global, loss_map


def compute_rf_features_exact(s2_image):
    """
    Computes the SAME 27 exact features used by the Random Forest in the notebook.
    This function is identical to compute_features_from_xt in the notebook.
    
    Args:
        s2_image: tensor (C, H, W) with 10 Sentinel-2 bands
    
    Returns:
        numpy array of 27 features (same order as the Random Forest)
    """
    # Convert to numpy if needed
    if isinstance(s2_image, torch.Tensor):
        x_t = s2_image.detach().cpu().numpy()
    else:
        x_t = s2_image
    
    C, H, W = x_t.shape
    
    feats = []
    
    # 1) mean/std for each band (10 bands = 20 features)
    for c in range(C):
        band = x_t[c]
        feats.append(band.mean())
        feats.append(band.std())
    
    # 2) NDVI: (NIR - RED) / (NIR + RED)
    red = x_t[3]  # B04
    nir = x_t[7]  # B08
    ndvi = (nir - red) / (nir + red + 1e-6)
    
    feats.append(ndvi.mean())
    feats.append(ndvi.std())
    
    # fractions of NDVI in particular ranges
    feats.append((ndvi < 0).mean())     # fraction of negative NDVI
    feats.append((ndvi > 0.7).mean())   # fraction of very high NDVI
    
    # 3) indicators on the Blue band (B02)
    blue = x_t[1]
    feats.append(blue.mean())
    feats.append(blue.std())
    feats.append((blue > 0.25).mean())  # rough threshold for "very bright"
    
    return np.array(feats, dtype=np.float32)


def compute_rgb_quality_features(s2_image, rgb_image):
    """
    Computes statistical features related to the quality of the RGB/Sentinel-2 signal.
    Now uses the SAME features as the Random Forest + some additional ones for RGB.
    
    Args:
        s2_image: tensor (C, H, W) with 10 Sentinel-2 bands
        rgb_image: tensor (3, H, W) with converted RGB
    
    Returns:
        dict of statistical features (includes the 27 RF features + extra ones)
    """
    # Convert to numpy if needed
    if isinstance(s2_image, torch.Tensor):
        s2_np = s2_image.detach().cpu().numpy()
    else:
        s2_np = s2_image
    
    if isinstance(rgb_image, torch.Tensor):
        rgb_np = rgb_image.detach().cpu().numpy()
    else:
        rgb_np = rgb_image
    
    features = {}
    
    # Compute the exact 27 Random Forest features
    rf_feats = compute_rf_features_exact(s2_image)
    
    # Add the RF features with explicit names
    C = s2_np.shape[0]
    idx = 0
    for c in range(C):
        features[f'band{c}_mean'] = float(rf_feats[idx])
        features[f'band{c}_std'] = float(rf_feats[idx+1])
        idx += 2
    
    features['ndvi_mean'] = float(rf_feats[idx])
    features['ndvi_std'] = float(rf_feats[idx+1])
    features['ndvi_negative_ratio'] = float(rf_feats[idx+2])
    features['ndvi_high_ratio'] = float(rf_feats[idx+3])
    idx += 4
    
    features['blue_mean'] = float(rf_feats[idx])
    features['blue_std'] = float(rf_feats[idx+1])
    features['blue_high_ratio'] = float(rf_feats[idx+2])
    
    # Add extra RGB features (optional, for improvement)
    rgb_std_per_pixel = rgb_np.std(axis=0)
    features['rgb_saturation_mean'] = float(rgb_std_per_pixel.mean())
    features['rgb_low_variance'] = float((rgb_std_per_pixel < 0.1).mean())
    
    # Compute RGB contrast (difference between max and min per pixel)
    rgb_max = rgb_np.max(axis=0)
    rgb_min = rgb_np.min(axis=0)
    rgb_contrast_per_pixel = rgb_max - rgb_min
    features['rgb_contrast'] = float(rgb_contrast_per_pixel.mean())
    
    # Compute RGB brightness (mean of the 3 channels)
    rgb_brightness_per_pixel = rgb_np.mean(axis=0)
    features['rgb_brightness'] = float(rgb_brightness_per_pixel.mean())
    
    return features


def compute_statistical_quality_score(features):
    """
    Computes a quality score based on the statistical features.
    Higher score = better signal quality for forecasting.
    MORE RESTRICTIVE VERSION, to be more selective like the Random Forest.
    
    Args:
        features: dict with statistical features
    
    Returns:
        score: float between 0 and 1 (1 = high quality, 0 = low quality)
    """
    score = 1.0
    
    # 1) Penalise negative NDVI (stress/cloud) - MUCH MORE RESTRICTIVE
    if features['ndvi_negative_ratio'] > 0.05:  # Was 0.1, now 0.05 (much more selective)
        penalty = min(0.9, features['ndvi_negative_ratio'] * 1.5)  # Even higher penalty
        score *= (1.0 - penalty)
    
    # 2) Penalise high NDVI variance (instability) - MUCH MORE RESTRICTIVE
    if features['ndvi_std'] > 0.25:  # Was 0.3, now 0.25 (more selective)
        penalty = min(0.7, (features['ndvi_std'] - 0.25) * 1.0)  # Higher penalty
        score *= (1.0 - penalty)
    
    # 3) Penalise very high blue (clouds) - MUCH MORE RESTRICTIVE
    if features['blue_high_ratio'] > 0.15:  # Was 0.2, now 0.15 (more selective)
        penalty = min(0.8, features['blue_high_ratio'] * 1.2)  # Higher penalty
        score *= (1.0 - penalty)
    
    # 4) Penalise low RGB variance (flat image, cloud) - MUCH MORE RESTRICTIVE
    if features['rgb_low_variance'] > 0.25:  # Was 0.3, now 0.25 (more selective)
        penalty = min(0.7, features['rgb_low_variance'] * 1.0)  # Higher penalty
        score *= (1.0 - penalty)
    
    # 5) Penalise low RGB contrast - HIGHER THRESHOLD
    if features['rgb_contrast'] < 0.15:  # Was 0.1, now 0.15
        penalty = 0.5 - (features['rgb_contrast'] / 0.15) * 0.3  # Proportional penalty
        score *= (1.0 - penalty)
    
    # 6) Penalise very low mean NDVI (stress/cloud)
    if features['ndvi_mean'] < -0.1:
        penalty = min(0.5, abs(features['ndvi_mean']) * 2.0)
        score *= (1.0 - penalty)
    
    # 7) Penalise high RGB brightness (typical of clouds)
    if features['rgb_brightness'] > 0.6:
        penalty = min(0.4, (features['rgb_brightness'] - 0.6) * 1.0)
        score *= (1.0 - penalty)
    
    # 8) Penalise low RGB saturation (flat image)
    if features['rgb_saturation_mean'] < 0.1:
        penalty = 0.3
        score *= (1.0 - penalty)
    
    # 9) Bonus for high NDVI (healthy vegetation) - REDUCED
    if features['ndvi_mean'] > 0.4:  # Was 0.3, now 0.4
        score *= 1.05  # Was 1.1, now 1.05 (more conservative bonus)
    
    # 10) Penalise very high NDVI variance (extreme instability)
    if features['ndvi_std'] > 0.6:
        penalty = min(0.5, (features['ndvi_std'] - 0.6) * 1.5)
        score *= (1.0 - penalty)
    
    # Clamp between 0 and 1
    score = max(0.0, min(1.0, score))
    
    return score


def convert_pastis_to_rgb(s2_image, normalize=True):
    """
    Convert a PASTIS Sentinel-2 image (10 bands) to RGB.
    
    PASTIS Sentinel-2 bands:
    - Band 0: Blue
    - Band 1: Green
    - Band 2: Red
    - Band 3-6: Red Edge 1-4
    - Band 7: NIR
    - Band 8: SWIR1
    - Band 9: SWIR2
    
    Args:
        s2_image: tensor (C, H, W) or (T, C, H, W) with 10 Sentinel-2 bands
        normalize: if True, normalises the values to [0, 1]
    
    Returns:
        RGB tensor (3, H, W), or (T, 3, H, W) if the input has a time dimension
    """
    if s2_image.dim() == 4:
        # (T, C, H, W) - time series
        T, C, H, W = s2_image.shape
        rgb = s2_image[:, [0, 1, 2], :, :]  # Blue, Green, Red
        if normalize:
            # Normalise each band separately
            for t in range(T):
                for c in range(3):
                    band = rgb[t, c, :, :]
                    min_val = band.min()
                    max_val = band.max()
                    if max_val > min_val:
                        rgb[t, c, :, :] = (band - min_val) / (max_val - min_val)
                    else:
                        rgb[t, c, :, :] = torch.zeros_like(band)
        return rgb
    elif s2_image.dim() == 3:
        # (C, H, W) - single image
        C, H, W = s2_image.shape
        rgb = s2_image[[0, 1, 2], :, :]  # Blue, Green, Red
        if normalize:
            # Normalise each band separately
            for c in range(3):
                band = rgb[c, :, :]
                min_val = band.min()
                max_val = band.max()
                if max_val > min_val:
                    rgb[c, :, :] = (band - min_val) / (max_val - min_val)
                else:
                    rgb[c, :, :] = torch.zeros_like(band)
        return rgb
    else:
        raise ValueError(f"Unsupported image format: {s2_image.shape}")


def detect_clouds_spatial(cloud_model, rgb_image, device, patch_size=128, stride=64, threshold=0.5):
    """
    Detect clouds spatially using a sliding window.
    
    Args:
        cloud_model: ResNet50 cloud-detector model
        rgb_image: Tensor RGB (3, H, W) o (T, 3, H, W)
        device: device for the computations
        patch_size: patch size for classification (default 128, resized to 512)
        stride: stride for the sliding window
        threshold: probability threshold for classifying as cloudy
    
    Returns:
        cloud_mask: binary tensor (H, W) or (T, H, W) - 1 = cloudy, 0 = clear
        cloud_prob: probability tensor (H, W) or (T, H, W)
    """
    cloud_model.eval()
    
    with torch.no_grad():
        if rgb_image.dim() == 4:
            # (T, 3, H, W) - time series
            T, C, H, W = rgb_image.shape
            cloud_masks = []
            cloud_probs = []
            
            for t in range(T):
                mask, prob = detect_clouds_spatial(cloud_model, rgb_image[t], device, patch_size, stride, threshold)
                cloud_masks.append(mask)
                cloud_probs.append(prob)
            
            return torch.stack(cloud_masks, dim=0), torch.stack(cloud_probs, dim=0)
        
        elif rgb_image.dim() == 3:
            # (3, H, W) - single image
            C, H, W = rgb_image.shape
            
            # If the image is already 128x128, use it directly
            if H == 128 and W == 128:
                # Resize to 512x512 for the model (trained on 512x512)
                rgb_resized = F.interpolate(
                    rgb_image.unsqueeze(0), 
                    size=(512, 512), 
                    mode='bilinear', 
                    align_corners=False
                ).squeeze(0)
                
                # Classify the whole image
                rgb_batch = rgb_resized.unsqueeze(0).to(device)  # (1, 3, 512, 512)
                logits = cloud_model(rgb_batch)  # (1, 2)
                probs = F.softmax(logits, dim=1)  # (1, 2)
                cloud_prob_patch = probs[0, 1].item()  # Cloudy probability
                
                # Build a uniform mask for the whole image
                cloud_mask = torch.full((H, W), 1.0 if cloud_prob_patch > threshold else 0.0)
                cloud_prob = torch.full((H, W), cloud_prob_patch)
                
                return cloud_mask, cloud_prob
            else:
                # Sliding window for larger images
                cloud_mask = torch.zeros(H, W)
                cloud_prob = torch.zeros(H, W)
                count = torch.zeros(H, W)
                
                # Sliding window
                for y in range(0, H - patch_size + 1, stride):
                    for x in range(0, W - patch_size + 1, stride):
                        patch = rgb_image[:, y:y+patch_size, x:x+patch_size]  # (3, patch_size, patch_size)
                        
                        # Resize a 512x512
                        patch_resized = F.interpolate(
                            patch.unsqueeze(0), 
                            size=(512, 512), 
                            mode='bilinear', 
                            align_corners=False
                        ).squeeze(0)
                        
                        # Classify
                        patch_batch = patch_resized.unsqueeze(0).to(device)
                        logits = cloud_model(patch_batch)
                        probs = F.softmax(logits, dim=1)
                        cloud_prob_patch = probs[0, 1].item()
                        
                        # Update mask
                        cloud_mask[y:y+patch_size, x:x+patch_size] += (1.0 if cloud_prob_patch > threshold else 0.0)
                        cloud_prob[y:y+patch_size, x:x+patch_size] += cloud_prob_patch
                        count[y:y+patch_size, x:x+patch_size] += 1.0
                
                # Normalise
                cloud_prob = cloud_prob / (count + 1e-8)
                cloud_mask = (cloud_prob > threshold).float()
                
                return cloud_mask, cloud_prob
        else:
            raise ValueError(f"Unsupported image format: {rgb_image.shape}")


def compute_forecast_clear_mask(x_tensor, cloud_model, device, input_steps, forecast_steps, threshold=0.5, 
                                 use_statistical_features=True, statistical_weight=0.5, combination_mode="boosted",
                                 random_forest_clf=None):
    """
    x_tensor: (T, C, H, W), where T should be = input_steps.
    
    Strategia:
      - we look at the LAST 2 input steps (or fewer, if input_steps < 2)
      - we compute P(cloudy) for each one using ResNet50
      - we compute statistical features of the RGB/Sentinel-2 signal
      - we combine ResNet50 probabilities + statistical score
      - if ANY of the last 2 is cloudy (combined score > threshold) → we consider
        the whole sequence as "cloudy" and we discard ALL forecast steps
      - otherwise the sequence is "clear" → we keep ALL forecast steps.
    
    Args:
        use_statistical_features: if True, combines ResNet50 with statistical features
        statistical_weight: weight of the statistical features (0.0-1.0). 
                           ResNet50 weight = 1.0 - statistical_weight
        combination_mode: combination mode: 'linear' (weighted mean), 'max' (maximum, very selective), 'boosted' (compromise)
      
    Output:
      clear_mask: boolean array of shape (forecast_steps,)
                  True  = step tenuto
                  False = step discarded
    """
    T = x_tensor.shape[0]

    # if for some reason there are fewer steps than the required input steps,
    # no filtering applied (we keep everything)
    if T < input_steps:
        print(f"[WARNING] compute_forecast_clear_mask: T={T} < input_steps={input_steps}, treating all as clear.")
        return np.ones(forecast_steps, dtype=bool)

    # pick the last 2 input steps (or 1 if input_steps == 1)
    start_t = max(0, input_steps - 2)
    used_ts = list(range(start_t, input_steps))

    resnet_probs = []
    statistical_scores = []
    combined_scores = []
    flags = []
    
    for t in used_ts:
        # Convert steps to RGB
        step_s2 = x_tensor[t]  # (C, H, W)
        step_rgb = convert_pastis_to_rgb(step_s2, normalize=True)  # (3, H, W)
        
        # 1) Detect clouds using ResNet50 (REQUIRED)
        if cloud_model is None:
            raise ValueError("cloud_model must be provided for the filter")
        
        cloud_mask_step, cloud_prob_step = detect_clouds_spatial(
            cloud_model, step_rgb, device, threshold=threshold
        )
        
        # Use the mean probability as P(cloudy) from ResNet50
        if isinstance(cloud_prob_step, torch.Tensor):
            p_cloudy_resnet = cloud_prob_step.mean().item()
        else:
            p_cloudy_resnet = float(cloud_prob_step)
        
        resnet_probs.append(p_cloudy_resnet)
        
        # 2) Compute statistical features and quality score
        if use_statistical_features:
            features = compute_rgb_quality_features(step_s2, step_rgb)
            quality_score = compute_statistical_quality_score(features)
            statistical_scores.append(quality_score)
            
            # Combine ResNet50 prob (cloudy) with quality score (clear)
            # ResNet50: high = cloudy, low = clear
            # Quality score: high = good quality, low = poor quality
            # Combined score: high = cloudy/poor quality, low = clear/good quality
            
            # Convert quality_score into a problem probability (inverted)
            stat_problem_prob = 1.0 - quality_score
            
            # COMBINATION: choose the mode according to combination_mode
            resnet_weight = 1.0 - statistical_weight
            
            if combination_mode == "linear":
                # Linear weighted average
                combined_score = (resnet_weight * p_cloudy_resnet + 
                                 statistical_weight * stat_problem_prob)
            elif combination_mode == "max":
                # MAX: more conservative, discard if even one of them signals a problem
                combined_score = max(p_cloudy_resnet, stat_problem_prob)
            elif combination_mode == "boosted":
                # BOOSTED: compromise - if both signal a problem, increase the weight
                combined_linear = (resnet_weight * p_cloudy_resnet + 
                                  statistical_weight * stat_problem_prob)
                if p_cloudy_resnet > 0.3 and stat_problem_prob > 0.3:
                    # If both > 0.3, increase the weight of the higher one
                    combined_score = 0.6 * max(p_cloudy_resnet, stat_problem_prob) + 0.4 * combined_linear
                else:
                    combined_score = combined_linear
            else:
                # Default: linear
                combined_score = (resnet_weight * p_cloudy_resnet + 
                                 statistical_weight * stat_problem_prob)
            
            combined_scores.append(combined_score)
            
            # Use the combined score for the decision
            final_score = combined_score
        else:
            # Use ResNet50 only
            final_score = p_cloudy_resnet
            statistical_scores.append(None)
            combined_scores.append(None)
        
        flags.append(final_score > threshold)

    # rule: if AT LEAST ONE of the last steps is cloudy → cloudy sequence
    is_cloudy_seq = any(flags)

    if is_cloudy_seq:
        clear_mask = np.zeros(forecast_steps, dtype=bool)
    else:
        clear_mask = np.ones(forecast_steps, dtype=bool)

    # Reduced debug (only for the first batches or when needed)
    # Remove these prints to improve performance in production
    # resnet_str = ", ".join([f"{p:.3f}" for p in resnet_probs])
    # print(f"[DEBUG] Input steps used = {used_ts}")
    # print(f"[DEBUG] ResNet50 P(cloudy) = [{resnet_str}]")
    # if use_statistical_features:
    #     stat_str = ", ".join([f"{s:.3f}" if s is not None else "N/A" for s in statistical_scores])
    #     comb_str = ", ".join([f"{c:.3f}" if c is not None else "N/A" for c in combined_scores])
    #     print(f"[DEBUG] Statistical quality = [{stat_str}]")
    #     print(f"[DEBUG] Combined score = [{comb_str}] (mode: {combination_mode}, weight: ResNet={1.0-statistical_weight:.2f}, Stat={statistical_weight:.2f})")
    # flags_str = ", ".join(["CLOUDY" if f else "CLEAR" for f in flags])
    # print(f"[DEBUG] Decision = [{flags_str}] -> Sequence {'CLOUDY' if is_cloudy_seq else 'CLEAR'} -> clear_mask = {clear_mask}")

    return clear_mask



def calibrate_ndvi_predictions(model, val_loader, device, cloud_model=None, config=None):
    """
    Calibrates the NDVI predictions using linear regression on the validation set.
    
    Args:
        model: forecasting model
        val_loader: DataLoader for the validation set
        device: device for the computations
        cloud_model: optional, cloud-detector model
        config: configuration
    
    Returns:
        calibrator: trained LinearRegression model
    """
    print("\n=== NDVI POST-PROCESSING CALIBRATION ===")
    print("Training the calibrator on the validation set...")
    
    model.eval()
    val_preds = []
    val_targets = []
    
    mse_loss = torch.nn.MSELoss()
    bce_loss = torch.nn.BCELoss()
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            (x, dates), targets = batch
            x = x.to(device)
            dates = dates.to(device)
            ndvi_target = targets['ndvi_target'].to(device)
            stress_target = targets['stress_target'].to(device)
            ndvi_mean_target = targets['ndvi_mean_target'].to(device)
            
            # Forward pass
            ndvi_map_pred, ndvi_mean_pred, stress_global_pred, stress_map_pred = model(x, batch_positions=dates, forecast=True)
            
            # Apply the cloud filter if available
            skip_sample = False
            if cloud_model is not None:
                x_cpu = x[0].cpu()
                clear_mask = compute_forecast_clear_mask(
                    x_cpu,
                    cloud_model,
                    device,
                    config.input_steps,
                    config.forecast_steps,
                    threshold=getattr(config, "cloud_threshold", 0.5),
                    use_statistical_features=getattr(config, "use_statistical_features", False),
                    statistical_weight=getattr(config, "statistical_weight", 0.5),
                    combination_mode=getattr(config, "combination_mode", "boosted")
                )
                
                if clear_mask.sum() == 0:
                    skip_sample = True
                else:
                    ndvi_pred_sel = ndvi_map_pred[:, clear_mask, :, :].contiguous()
                    ndvi_target_sel = ndvi_target[:, clear_mask, :, :].contiguous()
                    ndvi_pred_flat = ndvi_pred_sel.view(-1).cpu().numpy()
                    ndvi_target_flat = ndvi_target_sel.view(-1).cpu().numpy()
            else:
                ndvi_pred_flat = ndvi_map_pred.view(-1).cpu().numpy()
                ndvi_target_flat = ndvi_target.view(-1).cpu().numpy()
            
            if skip_sample:
                continue
            
            val_preds.append(ndvi_pred_flat)
            val_targets.append(ndvi_target_flat)
            
            if batch_idx % 50 == 0:
                print(f"  Processed {batch_idx+1}/{len(val_loader)} calibration batches...")
    
    # Concatenate all validation data
    if len(val_preds) > 0:
        val_preds_all = np.concatenate(val_preds, axis=0)
        val_targets_all = np.concatenate(val_targets, axis=0)
        
        print(f"  Total calibration samples: {len(val_preds_all)}")
        
        # Train linear calibrator
        calibrator = LinearRegression()
        calibrator.fit(val_preds_all.reshape(-1, 1), val_targets_all)
        
        # Evaluate calibration on the validation set
        val_preds_calibrated = calibrator.predict(val_preds_all.reshape(-1, 1))
        val_rmse_before = np.sqrt(np.mean((val_preds_all - val_targets_all) ** 2))
        val_rmse_after = np.sqrt(np.mean((val_preds_calibrated - val_targets_all) ** 2))
        val_r2_before = safe_r2_score(val_targets_all, val_preds_all)
        val_r2_after = safe_r2_score(val_targets_all, val_preds_calibrated)
        
        print(f"  RMSE before calibration: {val_rmse_before:.4f}")
        print(f"  RMSE after calibration: {val_rmse_after:.4f} (miglioramento: {((val_rmse_before - val_rmse_after) / val_rmse_before * 100):.2f}%)")
        print(f"  R² before calibration: {val_r2_before:.4f}")
        print(f"  R² after calibration: {val_r2_after:.4f} (miglioramento: {((val_r2_after - val_r2_before) / abs(val_r2_before) * 100):.2f}%)")
        print(f"  Calibrator coefficients: slope={calibrator.coef_[0]:.4f}, intercept={calibrator.intercept_:.4f}")
        print("✅ Calibrator trained successfully\n")
        
        return calibrator
    else:
        print("⚠️  No valid sample for calibration, calibration disabled\n")
        return None


def save_specific_predictions(model, test_loader, config, output_dir):
    """Save specific predictions for each patch"""
    
    model.eval()
    predictions = {}
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            # The forecasting batch format is: ((x, dates), targets_dict)
            # where targets_dict contains: ndvi_target, ndvi_mean_target, stress_target, dates_target
            try:
                (x, dates), targets = batch
                x = x.to(config.device)
                dates = dates.to(config.device)
                
                # Extract the targets from the dictionary
                ndvi_target = targets['ndvi_target'].to(config.device)
                ndvi_mean_target = targets['ndvi_mean_target'].to(config.device)
                stress_target = targets['stress_target'].to(config.device)
                dates_target = targets['dates_target'].to(config.device)
                
            except Exception as e:
                print(f"ERROR: error parsing batch {batch_idx}: {e}")
                print(f"Tipo batch: {type(batch)}")
                if isinstance(batch, tuple):
                    print(f"Batch length: {len(batch)}")
                    if len(batch) > 0:
                        print(f"Tipo batch[0]: {type(batch[0])}")
                        if isinstance(batch[0], tuple):
                            print(f"Length of batch[0]: {len(batch[0])}")
                continue
            
            # Forward pass
            ndvi_map_pred, ndvi_mean_pred, stress_global_pred, stress_map_pred = model(x, batch_positions=dates, forecast=True)
            
            # For each patch in the batch
            for i in range(x.shape[0]):
                patch_id = f"patch_{batch_idx}_{i}"
                
                # Compute metrics for each time step
                step_predictions = {}
                for step in range(config.forecast_steps):
                    step_key = f"t+{step+1}"
                    
                    # NDVI predictions
                    ndvi_map_pred_step = ndvi_map_pred[i, step]  # (H, W)
                    ndvi_mean_pred_step = ndvi_mean_pred[i, step]  # (1,)
                    stress_global_pred_step = stress_global_pred[i, step]  # (3,) logits
                    stress_map_pred_step = stress_map_pred[i, step]  # (H, W, 3) logits
                    
                    # NDVI targets
                    ndvi_target_step = ndvi_target[i, step]  # (H, W)
                    ndvi_mean_target_step = ndvi_mean_target[i, step]  # (1,)
                    stress_target_step = stress_target[i, step]  # (1,) class {0,1,2}
                    
                    stress_global_prob_step = torch.softmax(stress_global_pred_step, dim=-1)
                    stress_map_prob_step = torch.softmax(stress_map_pred_step, dim=-1)
                    pred_global_cls = int(torch.argmax(stress_global_prob_step).item())
                    tgt_global_cls = int(stress_target_step.view(-1)[0].item())
                    pred_map_cls = torch.argmax(stress_map_prob_step, dim=-1).float().mean().item()
                    tgt_map_cls = compute_stress_ternary_classes_from_ndvi(
                        ndvi_target_step.detach().cpu().numpy()
                    ).astype(np.float32).mean()

                    step_predictions[step_key] = {
                        'ndvi_map_prediction': ndvi_map_pred_step.cpu().numpy().tolist(),
                        'ndvi_mean_prediction': float(ndvi_mean_pred_step.cpu().numpy().item()),
                        'stress_global_logits': stress_global_pred_step.detach().cpu().numpy().tolist(),
                        'stress_global_prob': stress_global_prob_step.detach().cpu().numpy().tolist(),
                        'stress_global_pred_class': pred_global_cls,
                        'stress_map_pred_class_mean': float(pred_map_cls),
                        'stress_map_prob_mean': stress_map_prob_step.mean(dim=(0, 1)).detach().cpu().numpy().tolist(),
                        'ndvi_target': float(ndvi_target_step.mean().cpu().numpy()),
                        'ndvi_mean_target': float(ndvi_mean_target_step.cpu().numpy().item()),
                        'stress_target': float(stress_target_step.cpu().numpy().item()),
                        'ndvi_map_error': float(abs(ndvi_map_pred_step.mean() - ndvi_target_step.mean()).cpu().numpy()),
                        'ndvi_mean_error': float(abs(ndvi_mean_pred_step - ndvi_mean_target_step).cpu().numpy().item()),
                        'stress_global_class_error': float(abs(pred_global_cls - tgt_global_cls)),
                        'stress_map_class_mean_error': float(abs(pred_map_cls - tgt_map_cls)),
                    }
                
                predictions[patch_id] = {
                    'input_dates': dates[i, :config.input_steps].cpu().numpy().tolist(),
                    'forecast_dates': dates_target[i, :config.forecast_steps].cpu().numpy().tolist(),
                    'predictions': step_predictions
                }
    
    # Save to JSON
    output_file = os.path.join(output_dir, f"specific_predictions_fold{config.fold}_t+{config.forecast_steps}.json")
    with open(output_file, 'w') as f:
        json.dump(predictions, f, indent=2)
    
    print(f"[OK] Specific predictions saved in: {output_file}")
    return predictions


# ===============================
# ARGPARSE
# ===============================
parser = argparse.ArgumentParser()
parser.add_argument(
    "--weight_folder",
    type=str,
    default="",
    help="Path to the main folder containing the pre-trained weights",
)
parser.add_argument(
    "--model_path",
    type=str,
    default="",
    help="Direct path to the forecasting checkpoint (.pth.tar). If specified, it takes priority over weight_folder/Fold_x/model.pth.tar",
)
parser.add_argument(
    "--dataset_folder",
    default="",
    type=str,
    help="Path to the folder where the results are saved.",
)
parser.add_argument(
    "--res_dir",
    default="./inference_paps",
    type=str,
    help="Base results directory. In forecasting mode writes to res_dir/Fold_{n}/ "
    "(test_forecasting_results.json, specific_predictions_*.json).",
)
parser.add_argument(
    "--num_workers", default=8, type=int, help="Number of data loading workers"
)
parser.add_argument(
    "--fold",
    default=None,
    type=int,
    help="Do only one of the five fold (between 1 and 5)",
)
parser.add_argument(
    "--device",
    default="cuda",
    type=str,
    help="Name of device to use for tensor computations (cuda/cpu)",
)
parser.add_argument(
    "--display_step",
    default=50,
    type=int,
    help="Interval in batches between display of training metrics",
)
parser.add_argument(
    "--mode", 
    default="panoptic", 
    type=str, 
    help="Test mode: panoptic, semantic, forecasting"
)
parser.add_argument(
    "--forecasting_backbone",
    default="utae",
    type=str,
    choices=["utae", "convlstm"],
    help="Forecasting backbone: utae or convlstm (must match the training).",
)
parser.add_argument("--convlstm_hidden_dim", default=160, type=int)
parser.add_argument(
    "--convlstm_head_channels",
    default=128,
    type=int,
    help="Input channels of the ConvLSTM multi-task head (default 128, as in training).",
)
parser.add_argument(
    "--convlstm_bidirectional",
    default=True,
    action=argparse.BooleanOptionalAction,
)
parser.add_argument(
    "--input_steps", 
    default=4, 
    type=int, 
    help="Number of input time steps for forecasting"
)
parser.add_argument(
    "--forecast_steps", 
    default=2, 
    type=int, 
    help="Number of time steps to predict"
)
parser.add_argument(
    "--forecast_lag_days",
    default=7.0,
    type=float,
    help="Time lag in days for each forecast step (default: 7)",
)
parser.add_argument(
    "--ndvi_stress_threshold", 
    default=0.4, 
    type=float, 
    help="NDVI threshold for binary stress"
)
parser.add_argument(
    "--use_cloud_mask_test",
    action="store_true",
    help="Enables masked evaluation (test) of NDVI and stress on the same clear pixels "
    "(U-Net cloud detector). Training is not modified.",
)
parser.add_argument(
    "--cloud_detector_weights",
    default="",
    type=str,
    help="Path to the cloud-detector checkpoint. With --use_cloud_mask_test uses the RGB U-Net; otherwise uses the legacy ResNet branch."
)
parser.add_argument(
    "--cloud_detector_backbone",
    default="resnet50",
    type=str,
    choices=["resnet18", "resnet34", "resnet50"],
    help="Cloud-detector backbone (default: resnet50)"
)
parser.add_argument(
    "--cloud_threshold",
    default=0.4,
    type=float,
    help="Cloud probability threshold for masking/filtering. Default 0.4 for the U-Net masked evaluation."
)
parser.add_argument(
    "--min_valid_ratio",
    default=0.3,
    type=float,
    help="Minimum ratio of valid pixels required to keep a sample in the masked evaluation (default: 0.3)."
)
parser.add_argument(
    "--cloud_mask_timesteps",
    default="forecast_target",
    type=str,
    choices=["last_input", "input_all", "forecast_target"],
    help="How to build the cloud mask: "
    "forecast_target=one mask per forecast step (S2 at the NDVI target date, recommended); "
    "input_all=one mask per input timestep; "
    "last_input=last input only (legacy).",
)
parser.add_argument(
    "--use_statistical_features",
    action="store_true",
    help="Combine ResNet50 with statistical features of the RGB/Sentinel-2 signal to improve the filter"
)
parser.add_argument(
    "--statistical_weight",
    default=0.5,
    type=float,
    help="Weight of the statistical features when combined with ResNet50 (default: 0.5, range: 0.0-1.0). ResNet50 weight = 1.0 - statistical_weight. Higher values (0.5-0.7) make the filter as selective as the Random Forest"
)
parser.add_argument(
    "--combination_mode",
    default="boosted",
    type=str,
    choices=["linear", "max", "boosted"],
    help="ResNet50 + statistics combination mode: 'linear' (weighted mean), 'max' (maximum, very selective), 'boosted' (compromise, default)"
)
parser.add_argument(
    "--random_forest_path",
    default="",
    type=str,
    help="Path to the trained Random Forest (.pkl or .joblib). If given, RF is used for the statistics instead of the manual score. Combines ResNet50 + RF."
)
parser.add_argument(
    "--enable_calibration",
    action="store_true",
    help="NDVI calibration (regression on val): validation fold = PASTIS split consistent with the test --fold",
)
parser.add_argument(
    "--confiltro_auto_paths",
    action="store_true",
    help="With --use_cloud_mask_test, automatically sets res_dir, model_path and cloud_detector: "
    "modelloultimo_perpaper_confiltro_{ct}_{mvr}_fs{forecast_steps}/Fold_{fold}/ "
    "(es. ..._confiltro_0.40_0.30_fs1/Fold_2). Richiede --fold, --forecast_steps, "
    "--cloud_threshold, --min_valid_ratio e --confiltro_base_dir.",
)
parser.add_argument(
    "--confiltro_sweep",
    action="store_true",
    help="Runs 8 forecast_steps x 5 folds; saves each run in "
    "modelloultimo_perpaper_confiltro_{ct}_{mvr}_fs{m}/Fold_{n} "
    "(m=forecast 1..8, n=fold 1..5). Richiede --cloud_threshold, --min_valid_ratio, "
    "--use_cloud_mask_test, --confiltro_base_dir.",
)
parser.add_argument(
    "--confiltro_base_dir",
    default="/home/agritech/Documents/segmentazione_panottica",
    type=str,
    help="Base directory for models, cloud detector and result folders of the confiltro sweep.",
)
parser.add_argument(
    "--confiltro_sweep_forecast_min",
    default=1,
    type=int,
    help="First forecast step included in the confiltro sweep (default: 1).",
)
parser.add_argument(
    "--confiltro_sweep_forecast_max",
    default=8,
    type=int,
    help="Last forecast step included in the confiltro sweep (default: 8).",
)
parser.add_argument(
    "--confiltro_sweep_fold_min",
    default=1,
    type=int,
    help="First PASTIS fold included in the confiltro sweep (default: 1).",
)
parser.add_argument(
    "--confiltro_sweep_fold_max",
    default=5,
    type=int,
    help="Last PASTIS fold included in the confiltro sweep (default: 5).",
)
parser.add_argument(
    "--confiltro_dry_run",
    action="store_true",
    help="With --confiltro_sweep, prints only the commands/paths without running the tests.",
)


def _get_utae_model_utils():
    """Lazy import: avoids loading UTAE/backbones at start-up (ConvLSTM-only test)."""
    import src.model_utils_optimized as model_utils_utae
    return model_utils_utae


def _normalize_state_dict_keys(state_dict: dict) -> dict:
    """Removes the 'module.' prefix if present (DataParallel)."""
    if not state_dict:
        return state_dict
    if any(k.startswith("module.") for k in state_dict):
        return {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    return state_dict


def infer_forecasting_backbone_from_state_dict(state_dict: dict) -> tuple[str, int | None]:
    """
    Infers backbone and convlstm_head_channels from the checkpoint.

    ConvLSTM: keys encoder.temporal_encoder / feat_proj; head Conv2d(128,64,...).
    UTAE: keys backbone.*; head Conv2d(32,64,...).
    """
    sd = _normalize_state_dict_keys(state_dict)
    keys = list(sd.keys())

    head_w = sd.get("head.ndvi_map_backbone.0.weight")
    if head_w is None:
        for k, v in sd.items():
            if k.endswith("head.ndvi_map_backbone.0.weight"):
                head_w = v
                break

    head_in = int(head_w.shape[1]) if head_w is not None else None

    if any(k.startswith("encoder.temporal_encoder") or k.startswith("feat_proj.") for k in keys):
        return "convlstm", head_in or 128
    if any(k.startswith("backbone.") for k in keys):
        return "utae", head_in

    if head_in == 128:
        return "convlstm", 128
    if head_in == 32:
        return "utae", 32
    return "utae", head_in


# Official PASTIS split (train / val / test) as in panoptic; also used for forecasting.
PASTIS_FOLD_SEQUENCE: list[tuple[list[int], list[int], list[int]]] = [
    ([1, 2, 3], [4], [5]),
    ([2, 3, 4], [5], [1]),
    ([3, 4, 5], [1], [2]),
    ([4, 5, 1], [2], [3]),
    ([5, 1, 2], [3], [4]),
]


def _fmt_confiltro_param(value: float) -> str:
    """E.g. 0.4 -> '0.40' for folder names."""
    return f"{float(value):.2f}"


def _build_confiltro_paths(
    base_dir: str,
    cloud_threshold: float,
    min_valid_ratio: float,
    forecast_step: int,
    fold_id: int,
) -> dict[str, str]:
    """
    Results folder (e.g. ct=0.4, mvr=0.3, forecast=1, fold=2):
      {base}/modelloultimo_perpaper_confiltro_0.40_0.30_fs1/Fold_2/
        test_forecasting_results.json
    """
    ct = _fmt_confiltro_param(cloud_threshold)
    mvr = _fmt_confiltro_param(min_valid_ratio)
    base_dir = base_dir.rstrip("/\\")
    res_root = (
        f"{base_dir}/modelloultimo_perpaper_confiltro_{ct}_{mvr}_fs{int(forecast_step)}"
    )
    return {
        "res_dir": res_root,
        "fold_out_dir": os.path.join(res_root, f"Fold_{int(fold_id)}"),
        "model_path": (
            f"{base_dir}/modelloultimo_perpaper_fs{int(forecast_step)}"
            f"/Fold_{int(fold_id)}/model_best_so_far.pth.tar"
        ),
        "cloud_detector_weights": (
            f"{base_dir}/cloud_detector/Fold_{int(fold_id)}/model.pth.tar"
        ),
    }


def apply_confiltro_paths(config) -> str:
    """Set res_dir / model_path / cloud_detector to the standard 'confiltro' pattern."""
    if config.fold is None:
        raise ValueError("--confiltro_auto_paths richiede --fold (1..5)")
    if not getattr(config, "confiltro_base_dir", ""):
        raise ValueError("--confiltro_auto_paths richiede --confiltro_base_dir")
    paths = _build_confiltro_paths(
        config.confiltro_base_dir,
        float(config.cloud_threshold),
        float(config.min_valid_ratio),
        int(config.forecast_steps),
        int(config.fold),
    )
    config.res_dir = paths["res_dir"]
    config.model_path = paths["model_path"]
    config.cloud_detector_weights = paths["cloud_detector_weights"]
    print(f"[CONFILTRO] Results -> {paths['fold_out_dir']}")
    return paths["fold_out_dir"]


def run_confiltro_sweep(base_config) -> None:
    """
    Automatic loop: 8 forecast_steps x 5 folds for one (cloud_threshold, min_valid_ratio) pair.
    """
    if not bool(getattr(base_config, "use_cloud_mask_test", False)):
        raise ValueError("--confiltro_sweep richiede --use_cloud_mask_test")
    if not getattr(base_config, "confiltro_base_dir", ""):
        raise ValueError("--confiltro_sweep richiede --confiltro_base_dir")

    fs_min = int(getattr(base_config, "confiltro_sweep_forecast_min", 1))
    fs_max = int(getattr(base_config, "confiltro_sweep_forecast_max", 8))
    fold_min = int(getattr(base_config, "confiltro_sweep_fold_min", 1))
    fold_max = int(getattr(base_config, "confiltro_sweep_fold_max", 5))
    cloud_threshold = float(base_config.cloud_threshold)
    min_valid_ratio = float(base_config.min_valid_ratio)
    dry_run = bool(getattr(base_config, "confiltro_dry_run", False))

    ct_tag = _fmt_confiltro_param(cloud_threshold)
    mvr_tag = _fmt_confiltro_param(min_valid_ratio)
    sweep_summary = {
        "cloud_threshold": cloud_threshold,
        "min_valid_ratio": min_valid_ratio,
        "forecast_steps_range": [fs_min, fs_max],
        "fold_range": [fold_min, fold_max],
        "runs": [],
        "errors": [],
    }

    total = (fs_max - fs_min + 1) * (fold_max - fold_min + 1)
    run_idx = 0
    print("\n=== CONFILTRO SWEEP ===")
    print(f"cloud_threshold={cloud_threshold} | min_valid_ratio={min_valid_ratio}")
    print(f"forecast_steps (fs): {fs_min}..{fs_max} | folds (Fold): {fold_min}..{fold_max} | total: {total}")
    print(
        f"pattern: modelloultimo_perpaper_confiltro_{ct_tag}_{mvr_tag}_fs"
        f"{{m}}/Fold_{{n}}\n"
    )

    for forecast_step in range(fs_min, fs_max + 1):
        for fold_id in range(fold_min, fold_max + 1):
            run_idx += 1
            paths = _build_confiltro_paths(
                base_config.confiltro_base_dir,
                cloud_threshold,
                min_valid_ratio,
                forecast_step,
                fold_id,
            )
            run_entry = {
                "run": run_idx,
                "forecast_steps": forecast_step,
                "fold": fold_id,
                **paths,
                "status": "pending",
            }
            print(
                f"[{run_idx}/{total}] fs={forecast_step} fold={fold_id} -> {paths['fold_out_dir']}"
            )

            if dry_run:
                run_entry["status"] = "dry_run"
                sweep_summary["runs"].append(run_entry)
                continue

            # Only the input checkpoints must exist; fold_out_dir is created in main().
            _required_inputs = ("model_path", "cloud_detector_weights")
            missing = [paths[k] for k in _required_inputs if not os.path.exists(paths[k])]
            if missing:
                msg = f"Missing files for fs={forecast_step} fold={fold_id}: {missing}"
                print(f"[SKIP] {msg}")
                run_entry["status"] = "skipped_missing_files"
                run_entry["missing"] = missing
                sweep_summary["runs"].append(run_entry)
                sweep_summary["errors"].append(msg)
                continue

            run_config = argparse.Namespace(**vars(base_config))
            run_config.fold = fold_id
            run_config.forecast_steps = forecast_step
            run_config.res_dir = paths["res_dir"]
            run_config.model_path = paths["model_path"]
            run_config.cloud_detector_weights = paths["cloud_detector_weights"]
            run_config.confiltro_sweep = False

            try:
                main(run_config)
                run_entry["status"] = "ok"
                results_path = os.path.join(paths["fold_out_dir"], "test_forecasting_results.json")
                if os.path.exists(results_path):
                    with open(results_path, encoding="utf-8") as f:
                        run_entry["metrics"] = json.load(f)
            except Exception as exc:
                run_entry["status"] = "error"
                run_entry["error"] = str(exc)
                sweep_summary["errors"].append(
                    f"fs={forecast_step} fold={fold_id}: {exc}"
                )
                print(f"[ERROR] fs={forecast_step} fold={fold_id}: {exc}")
                traceback.print_exc()

            sweep_summary["runs"].append(run_entry)

    summary_path = os.path.join(
        base_config.confiltro_base_dir.rstrip("/\\"),
        f"modelloultimo_perpaper_confiltro_{ct_tag}_{mvr_tag}_sweep_summary.json",
    )
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(sweep_summary, f, indent=2)
    print(f"\n[OK] Sweep summary saved in: {summary_path}")
    if sweep_summary["errors"]:
        print(f"[WARNING] Errori/skip: {len(sweep_summary['errors'])}")


def pastis_fold_split_for_test(test_fold_id: int) -> tuple[list[int], list[int], list[int]]:
    """
    For a given TEST fold (1..5), returns (train_folds, val_fold, test_fold)
    in the same order as the PASTIS_FOLD_SEQUENCE constant.

    Example: test on fold 5 → train [1,2,3], val [4], test [5].
    """
    if test_fold_id not in (1, 2, 3, 4, 5):
        raise ValueError(f"test_fold_id must be between 1 and 5, received {test_fold_id}")
    for train_folds, val_fold, test_fold in PASTIS_FOLD_SEQUENCE:
        if test_fold[0] == test_fold_id:
            return train_folds, val_fold, test_fold
    raise RuntimeError(f"No PASTIS split for test_fold_id={test_fold_id}")


def main(config):
    np.random.seed(config.rdm_seed)
    torch.manual_seed(config.rdm_seed)

    device = torch.device(config.device)

    if config.mode == "forecasting":
        # Test forecasting mode
        print(f"=== TEST OPTIMIZED MODEL ({TEST_SCRIPT_BUILD_ID}) ===")

        if bool(getattr(config, "confiltro_auto_paths", False)):
            if not bool(getattr(config, "use_cloud_mask_test", False)):
                raise ValueError("--confiltro_auto_paths richiede --use_cloud_mask_test")
            apply_confiltro_paths(config)

        # PASTIS test fold and output folder: res_dir/Fold_{n}/
        if config.fold is None:
            print("[WARNING] --fold not set: using fold 1 for the test set and res_dir/Fold_1.")
            fold_id = 1
            config.fold = 1
        else:
            fold_id = int(config.fold)
        test_fold = [fold_id]
        fold_out_dir = os.path.join(config.res_dir, f"Fold_{fold_id}")
        os.makedirs(fold_out_dir, exist_ok=True)
        train_folds_pastis, val_fold_pastis, test_fold_pastis = pastis_fold_split_for_test(fold_id)
        if test_fold_pastis != test_fold:
            raise RuntimeError(
                f"Inconsistenza split PASTIS: test_fold_pastis={test_fold_pastis}, test_fold={test_fold}"
            )
        print(
            f"[INFO] Schema PASTIS (train / val / test): {train_folds_pastis} / "
            f"{val_fold_pastis} / {test_fold_pastis}"
        )
        print(f"[INFO] Test set: fold {test_fold} → results in: {fold_out_dir}")

        # Load the test dataset
        dt_args = dict(
            folder=config.dataset_folder,
            norm=True,
            reference_date=config.ref_date,
            mono_date=config.mono_date,
            input_steps=config.input_steps,
            forecast_steps=config.forecast_steps,
            forecast_lag_days=config.forecast_lag_days,
            ndvi_stress_threshold=config.ndvi_stress_threshold,
            target="forecasting",
        )
        
        dt_test = PASTIS_Dataset(**dt_args, folds=test_fold)
        print(f"Test dataset: {len(dt_test)} samples")
        
        test_loader = data.DataLoader(
            dt_test,
            batch_size=1,
            shuffle=False,
            collate_fn=pad_collate,
            num_workers=0,
        )
        
        # Load trained weights (optional direct path via --model_path)
        if getattr(config, "model_path", ""):
            model_path = config.model_path
        else:
            model_path = os.path.join(config.weight_folder, f"Fold_{config.fold}", "model.pth.tar")
        print(f"Loading weights from: {model_path}")
        
        # Check that the file exists
        if not os.path.exists(model_path):
            print(f"\n[ERROR] Model file not found: {model_path}")
            print(f"  weight_folder: {config.weight_folder}")
            print(f"  fold: {config.fold}")
            print(f"  Full path searched: {model_path}")
            print(f"\n  Suggestions:")
            print(f"  1. Check that the weight_folder path is correct")
            print(f"  2. Check that the folder Fold_{config.fold} dentro weight_folder")
            print(f"  3. Check that model.pth.tar exists in that folder")
            print(f"  4. Check for spaces in the path (e.g. 'panottica /results' -> 'panottica/results')")
            raise FileNotFoundError(f"Model not found: {model_path}")

        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        ckpt_sd = checkpoint.get("state_dict", checkpoint)
        inferred_backbone, inferred_head_ch = infer_forecasting_backbone_from_state_dict(ckpt_sd)
        cli_backbone = getattr(config, "forecasting_backbone", "utae")
        if cli_backbone != inferred_backbone:
            print(
                f"[WARN] --forecasting_backbone={cli_backbone} but the checkpoint is "
                f"'{inferred_backbone}' → uso '{inferred_backbone}'."
            )
        config.forecasting_backbone = inferred_backbone
        if inferred_backbone == "convlstm" and inferred_head_ch is not None:
            config.convlstm_head_channels = inferred_head_ch
            print(f"[MODEL] convlstm_head_channels={inferred_head_ch} (from the checkpoint)")

        backbone = config.forecasting_backbone
        if backbone == "convlstm":
            import src.model_utils_convlstm as model_utils
            print("[MODEL] ConvLSTM + multitask head (NDVI + stress)")
        else:
            model_utils = _get_utae_model_utils()
            print("[MODEL] UTAE + multitask head")
        model = model_utils.get_model(config, mode="forecasting")
        model = model.to(device)
        print("Forecasting model loaded")

        missing, unexpected = model.load_state_dict(_normalize_state_dict_keys(ckpt_sd), strict=False)
        print('Missing keys:', missing)
        print('Unexpected keys:', unexpected)
        model.eval()

        # Optionally load the cloud detector.
        # - use_cloud_mask_test=True  -> U-Net for pixel-wise masked NDVI evaluation
        # - use_cloud_mask_test=False -> ramo legacy ResNet/sequence filter
        cloud_model = None
        cloud_mask_test_enabled = bool(getattr(config, "use_cloud_mask_test", False))
        use_cloud_filter = (
            bool(getattr(config, "cloud_detector_weights", ""))
            and RESNET_AVAILABLE
            and not cloud_mask_test_enabled
        )
        use_statistical_features = getattr(config, "use_statistical_features", False)
        statistical_weight = getattr(config, "statistical_weight", 0.5)
        effective_cloud_threshold = _get_effective_cloud_threshold(config)
        
        if cloud_mask_test_enabled:
            if not getattr(config, "cloud_detector_weights", ""):
                raise ValueError("--use_cloud_mask_test richiede --cloud_detector_weights")
            cloud_model = load_cloud_detector(config.cloud_detector_weights, device)
            print("[CLOUD MASK TEST] enabled")
            print(f"[CLOUD MASK TEST] threshold = {effective_cloud_threshold:.4f}")
            print(f"[CLOUD MASK TEST] min_valid_ratio = {float(getattr(config, 'min_valid_ratio', 0.3)):.4f}")
            print(f"[CLOUD MASK TEST] timesteps mode = {getattr(config, 'cloud_mask_timesteps', 'forecast_target')}")
        elif use_cloud_filter:
            try:
                cloud_model = load_resnet_cloud_detector(
                    config.cloud_detector_weights,
                    device,
                    backbone=getattr(config, "cloud_detector_backbone", "resnet50")
                )
                print(f"[OK] Cloud detector loaded from: {config.cloud_detector_weights}")
                
                # Filter information
                combination_mode = getattr(config, "combination_mode", "boosted")
                if use_statistical_features:
                    print(f"[OK] Cloud filter: ResNet50 + RGB/Sentinel-2 statistical features")
                    print(f"   - Combination mode: {combination_mode} (linear/weighted mean, max/maximum, boosted/compromise)")
                    print(f"   - ResNet50 weight: {1.0 - statistical_weight:.2f}")
                    print(f"   - Statistical features weight: {statistical_weight:.2f}")
                    print(f"   - Included features: RGB (mean/std/contrast), NDVI, quality indicators")
                else:
                    print(f"[OK] Cloud filter: ResNet50 only (statistical features disabled)")
            except Exception as e:
                print(f"[WARNING] Unable to load the cloud detector: {e}")
                cloud_model = None
                use_cloud_filter = False
        else:
            if cloud_mask_test_enabled:
                print("[WARNING] Cloud masked evaluation requested but cloud detector not available.")
            elif not RESNET_AVAILABLE:
                print("[WARNING] resnet module not available. Cloud filter disabled.")
            else:
                print("[INFO] Cloud detector not specified. Cloud filter disabled.")
        
        # Initialise the calibrator (None if calibration is disabled)
        calibrator = None
        
        # Load the validation set for calibration (if enabled), following the same PASTIS split
        if getattr(config, 'enable_calibration', False):
            val_fold = list(val_fold_pastis)
            print(
                f"[INFO] NDVI calibration on PASTIS validation: fold {val_fold} "
                f"(consistent with test fold {fold_id})"
            )
            dt_val = PASTIS_Dataset(**dt_args, folds=val_fold)
            print(f"Validation dataset for calibration: {len(dt_val)} samples")
            
            val_loader = data.DataLoader(
                dt_val,
                batch_size=1,
                shuffle=False,
                collate_fn=pad_collate,
                num_workers=0,
            )
            
            # Train calibrator on the validation set
            calibrator = calibrate_ndvi_predictions(
                model, val_loader, device, 
                cloud_model=cloud_model if use_cloud_filter else None,
                config=config
            )
        
        # Test metrics for each time step
        forecast_steps = config.forecast_steps
        
        # Metrics for each time step
        step_metrics = {
            'ndvi_loss': [0] * forecast_steps,
            'ndvi_mean_loss': [0] * forecast_steps,
            'stress_loss': [0] * forecast_steps,
            'rmse_ndvi': [0] * forecast_steps,
            'mae_ndvi': [0] * forecast_steps,
            'corr_ndvi': [0] * forecast_steps,
            'r2_ndvi': [0] * forecast_steps,
            'explained_var_ndvi': [0] * forecast_steps,
            'within_10pct_ndvi': [0] * forecast_steps,
            'within_20pct_ndvi': [0] * forecast_steps,
            'stress_accuracy': [0] * forecast_steps,
            'stress_precision': [0] * forecast_steps,
            'stress_recall': [0] * forecast_steps,
            'stress_f1': [0] * forecast_steps,
        }
        per_step_accumulator = make_per_step_forecast_accumulator(forecast_steps)
        min_valid_ratio_step = float(getattr(config, "min_valid_ratio", 0.3))
        
        # Overall metrics (mean over all steps)
        total_ndvi_loss = 0
        total_stress_loss = 0
        total_stress_map_loss = 0
        total_ndvi_mean_loss = 0
        num_samples = 0
        num_samples_original = 0
        num_samples_after_cloud_filter = 0
        valid_ratios = []
        
        # Accumulate ALL data to compute global metrics (better for R², correlation, etc.)
        all_ndvi_pred = []
        all_ndvi_target = []
        all_stress_pred = []
        all_stress_target = []
        
        # Additional overall metrics (for backward compatibility; the global ones are used)
        total_rmse_ndvi = 0
        total_mae_ndvi = 0
        total_mape_ndvi = 0
        total_corr_ndvi = 0
        total_r2_ndvi = 0
        total_explained_var_ndvi = 0
        total_within_10pct_ndvi = 0
        total_within_20pct_ndvi = 0
        total_stress_accuracy = 0
        total_stress_precision = 0
        total_stress_recall = 0
        total_stress_f1 = 0

        sat_name = dt_test.sats[0] if len(dt_test.sats) > 0 else None
        norm_mean = None
        norm_std = None
        if sat_name is not None and isinstance(dt_test.norm, dict) and sat_name in dt_test.norm:
            norm_mean, norm_std = dt_test.norm[sat_name]

        # 🔢 Count of clear/cloudy sequences according to the cloud classifier
        total_cloudy_sequences = 0
        total_clear_sequences = 0
        
        mse_loss = torch.nn.MSELoss()
        bce_loss = torch.nn.BCELoss()
        
        print("\n=== INIZIO TEST FORECASTING ===")
        stress_prob_threshold = float(getattr(config, "ndvi_stress_threshold", 0.4))
        print(f"[INFO] Stress probability threshold for metrics: {stress_prob_threshold:.3f}")
        
        # Preliminary data analysis
        print("=== ANALISI DATASET ===")
        print("DEBUG: Inizio analisi dataset...")
        stress_counts = 0
        total_stress_samples = 0
        
        # Analysis of different stress definitions
        ndvi_stress_counts = 0
        ndvi_low_counts = 0
        ndvi_high_counts = 0
        ndvi_var_counts = 0
        
        # NDVI distribution analysis
        all_ndvi_values = []
        all_ndvi_means = []
        all_ndvi_stds = []
        
        # Detailed analysis of the stress distribution
        stress_distribution = {0: 0, 1: 0}
        ndvi_mean_distribution = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                (x, dates), targets = batch
                stress_target = targets['stress_target']
                ndvi_target = targets['ndvi_target']
                
                # Count stress cases with different definitions
                stress_binary = (stress_target > stress_prob_threshold).float()
                stress_counts += stress_binary.sum().item()
                total_stress_samples += stress_target.numel()
                
                # Detailed analysis of the stress distribution
                stress_binary_np = stress_binary.cpu().numpy()
                for val in stress_binary_np.flatten():
                    stress_distribution[int(val)] += 1
                
                # NDVI analysis for different thresholds
                ndvi_mean = ndvi_target.mean()
                ndvi_std = ndvi_target.std()
                
                # Collect all NDVI values for analysis
                all_ndvi_values.extend(ndvi_target.view(-1).cpu().numpy())
                all_ndvi_means.append(ndvi_mean.item())
                all_ndvi_stds.append(ndvi_std.item())
                ndvi_mean_distribution.append(ndvi_mean.item())
                
                # Stress based on different NDVI thresholds
                ndvi_stress = (ndvi_mean < 0.0).float()  # Negative NDVI (stress)
                ndvi_low = (ndvi_mean < -0.5).float()    # Very low NDVI
                ndvi_high = (ndvi_mean > 0.5).float()    # Very high NDVI
                ndvi_var = (ndvi_std > 0.3).float()      # High NDVI variability
                
                ndvi_stress_counts += ndvi_stress.sum().item()
                ndvi_low_counts += ndvi_low.sum().item()
                ndvi_high_counts += ndvi_high.sum().item()
                ndvi_var_counts += ndvi_var.sum().item()
                
                if batch_idx < 5:  # Analyse only the first 5 batches
                    print(f"Batch {batch_idx+1}:")
                    print(f"  - Stress target range: [{stress_target.min():.4f}, {stress_target.max():.4f}]")
                    print(f"  - Stress binary sum: {stress_binary.sum().item()}")
                    print(f"  - NDVI target range: [{ndvi_target.min():.4f}, {ndvi_target.max():.4f}]")
                    print(f"  - NDVI mean: {ndvi_mean:.4f}, std: {ndvi_std:.4f}")
                    print(f"  - NDVI stress (mean < 0): {ndvi_stress.sum().item()}")
                    print(f"  - NDVI low (mean < -0.5): {ndvi_low.sum().item()}")
                    print(f"  - NDVI high (mean > 0.5): {ndvi_high.sum().item()}")
                    print(f"  - NDVI var (std > 0.3): {ndvi_var.sum().item()}")
                    
                    # Spectral band analysis for stress
                    if 'x' in batch[0]:
                        x_tmp = batch[0][0]  # Input data
                        print(f"  - Spectral band range:")
                        for i, band_name in enumerate(['Blue', 'Green', 'Red', 'Red Edge 1', 'Red Edge 2', 'Red Edge 3', 'NIR', 'Red Edge 4', 'SWIR1', 'SWIR2']):
                            band_data = x_tmp[:, i, :, :]
                            print(f"    {band_name}: [{band_data.min():.4f}, {band_data.max():.4f}]")
        
        # NDVI distribution analysis
        print("DEBUG: Creo array numpy...")
        all_ndvi_values = np.array(all_ndvi_values)
        all_ndvi_means = np.array(all_ndvi_means)
        all_ndvi_stds = np.array(all_ndvi_stds)
        
        print("DEBUG: printing distribution analysis...")
        print(f"\n=== NDVI DISTRIBUTION ANALYSIS ===")
        print(f"NDVI values - Min: {all_ndvi_values.min():.4f}, Max: {all_ndvi_values.max():.4f}")
        print(f"NDVI values - Mean: {all_ndvi_values.mean():.4f}, Std: {all_ndvi_values.std():.4f}")
        print(f"NDVI values - Percentiles: 10%={np.percentile(all_ndvi_values, 10):.4f}, 25%={np.percentile(all_ndvi_values, 25):.4f}, 50%={np.percentile(all_ndvi_values, 50):.4f}, 75%={np.percentile(all_ndvi_values, 75):.4f}, 90%={np.percentile(all_ndvi_values, 90):.4f}")
        
        print(f"\nNDVI medie - Min: {all_ndvi_means.min():.4f}, Max: {all_ndvi_means.max():.4f}")
        print(f"NDVI medie - Mean: {all_ndvi_means.mean():.4f}, Std: {all_ndvi_means.std():.4f}")
        print(f"NDVI medie - Percentili: 10%={np.percentile(all_ndvi_means, 10):.4f}, 25%={np.percentile(all_ndvi_means, 25):.4f}, 50%={np.percentile(all_ndvi_means, 50):.4f}, 75%={np.percentile(all_ndvi_means, 75):.4f}, 90%={np.percentile(all_ndvi_means, 90):.4f}")
        
        # Test different stress thresholds
        thresholds = [-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8]
        print(f"\n=== TESTING DIFFERENT STRESS THRESHOLDS ===")
        for threshold in thresholds:
            stress_count = (all_ndvi_means < threshold).sum()
            stress_percent = stress_count / len(all_ndvi_means) * 100
            print(f"NDVI threshold < {threshold:.1f}: {stress_count} cases ({stress_percent:.1f}%)")
        
        print(f"\n=== STRESS STATISTICS ===")
        print(f"Total stress cases (original): {stress_counts}")
        print(f"Total samples: {total_stress_samples}")
        print(f"Original stress percentage: {stress_counts/total_stress_samples*100:.2f}%")
        
        print(f"\n=== DETAILED STRESS DISTRIBUTION ===")
        print(f"Class 0 (No Stress): {stress_distribution[0]} ({stress_distribution[0]/total_stress_samples*100:.2f}%)")
        print(f"Class 1 (Stress): {stress_distribution[1]} ({stress_distribution[1]/total_stress_samples*100:.2f}%)")
        print(f"Ratio Stress/No-Stress: {stress_distribution[1]/max(stress_distribution[0], 1):.3f}")
        
        print(f"\n=== NDVI MEAN DISTRIBUTION ANALYSIS ===")
        ndvi_mean_distribution = np.array(ndvi_mean_distribution)
        print(f"NDVI Mean - Min: {ndvi_mean_distribution.min():.4f}, Max: {ndvi_mean_distribution.max():.4f}")
        print(f"NDVI Mean - Mean: {ndvi_mean_distribution.mean():.4f}, Std: {ndvi_mean_distribution.std():.4f}")
        print(f"NDVI Mean - Percentili: 5%={np.percentile(ndvi_mean_distribution, 5):.4f}, 10%={np.percentile(ndvi_mean_distribution, 10):.4f}, 25%={np.percentile(ndvi_mean_distribution, 25):.4f}, 50%={np.percentile(ndvi_mean_distribution, 50):.4f}, 75%={np.percentile(ndvi_mean_distribution, 75):.4f}, 90%={np.percentile(ndvi_mean_distribution, 90):.4f}, 95%={np.percentile(ndvi_mean_distribution, 95):.4f}")
        
        print(f"\n=== NEW STRESS DEFINITIONS ===")
        print(f"NDVI stress (mean < 0): {ndvi_stress_counts}")
        print(f"NDVI low (mean < -0.5): {ndvi_low_counts}")
        print(f"NDVI high (mean > 0.5): {ndvi_high_counts}")
        print(f"NDVI var (std > 0.3): {ndvi_var_counts}")
        print(f"NDVI stress percentage: {ndvi_stress_counts/total_stress_samples*100:.2f}%")
        print(f"NDVI low percentage: {ndvi_low_counts/total_stress_samples*100:.2f}%")
        print(f"NDVI high percentage: {ndvi_high_counts/total_stress_samples*100:.2f}%")
        print(f"NDVI var percentage: {ndvi_var_counts/total_stress_samples*100:.2f}%")
        
        # Reset the dataloader for the full test
        test_loader = data.DataLoader(
            dt_test,
            batch_size=1,
            shuffle=False,
            collate_fn=pad_collate,
            num_workers=0,
        )
        
        print("\n=== INIZIO TEST COMPLETO ===")
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                (x, dates), targets = batch
                x = x.to(device)
                dates = dates.to(device)
                ndvi_target = targets['ndvi_target'].to(device)
                stress_target = targets['stress_target'].to(device)
                ndvi_mean_target = targets['ndvi_mean_target'].to(device)
                
                # Forward pass
                ndvi_map_pred, ndvi_mean_pred, stress_global_pred, stress_map_pred = model(x, batch_positions=dates, forecast=True)
                num_samples_original += 1
                
                # ============================
                # NDVI + STRESS with CLOUD FILTER / MASKED EVAL
                # ============================
                skip_sample = False
                per_step_valid_mask = None
                if cloud_mask_test_enabled:
                    mask_mode = getattr(config, "cloud_mask_timesteps", "forecast_target")
                    s2_tgt = targets.get("s2_target_steps")
                    if s2_tgt is not None:
                        s2_tgt = s2_tgt[0]
                    valid_mask = build_cloud_valid_mask(
                        cloud_model,
                        device,
                        effective_cloud_threshold,
                        mode=mask_mode,
                        sample_x_normed=x[0],
                        s2_target_steps_raw=s2_tgt,
                        norm_mean=norm_mean,
                        norm_std=norm_std,
                    )
                    per_step_valid_mask = valid_mask.to(device=ndvi_map_pred.device)
                    masked_metrics = compute_masked_ndvi_metrics(
                        ndvi_map_pred[0],
                        ndvi_target[0],
                        valid_mask.to(device=ndvi_map_pred.device),
                        min_valid_ratio=float(getattr(config, "min_valid_ratio", 0.3)),
                        ndvi_loss_type=getattr(config, "ndvi_loss_type", "mse"),
                    )
                    valid_ratios.append(masked_metrics["valid_ratio"])
                    if not masked_metrics["keep_sample"]:
                        skip_sample = True
                    else:
                        ndvi_pred_flat = masked_metrics["ndvi_pred_flat"]
                        ndvi_target_flat = masked_metrics["ndvi_target_flat"]
                        loss_ndvi = masked_metrics["ndvi_map_loss"]
                        loss_ndvi_mean = masked_metrics["ndvi_mean_loss"]
                        num_samples_after_cloud_filter += 1
                elif cloud_model is not None:
                    # x ha shape (1, T, C, H, W)
                    x_cpu = x[0].cpu()  # (T,C,H,W)
                    clear_mask = compute_forecast_clear_mask(
                        x_cpu,
                        cloud_model,
                        device,
                        config.input_steps,
                        config.forecast_steps,
                        threshold=effective_cloud_threshold,
                        use_statistical_features=getattr(config, "use_statistical_features", False),
                        statistical_weight=getattr(config, "statistical_weight", 0.5),
                        combination_mode=getattr(config, "combination_mode", "boosted")
                    )
                    per_step_valid_mask = clear_mask_to_pixel_mask(
                        clear_mask,
                        ndvi_map_pred.shape[-2],
                        ndvi_map_pred.shape[-1],
                    ).to(device=ndvi_map_pred.device)

                    if clear_mask.sum() == 0:
                        # the whole sequence is considered cloudy → this patch is NOT used
                        total_cloudy_sequences += 1
                        skip_sample = True
                    else:
                        # sequence considered usable (clear) → we apply the mask
                        total_clear_sequences += 1

                        ndvi_pred_sel = ndvi_map_pred[:, clear_mask, :, :].contiguous()
                        ndvi_target_sel = ndvi_target[:, clear_mask, :, :].contiguous()
                        ndvi_mean_pred_sel = ndvi_mean_pred[:, clear_mask].contiguous()
                        ndvi_mean_target_sel = ndvi_mean_target[:, clear_mask].contiguous()
                        ndvi_pred_flat = ndvi_pred_sel.view(-1).cpu().numpy()
                        ndvi_target_flat = ndvi_target_sel.view(-1).cpu().numpy()

                        # Compute the loss ONLY on the filtered steps (consistent with the metrics)
                        loss_ndvi = mse_loss(ndvi_pred_sel, ndvi_target_sel)
                        loss_ndvi_mean = mse_loss(ndvi_mean_pred_sel, ndvi_mean_target_sel)
                else:
                    # No cloud detector: use all steps as before
                    ndvi_pred_flat = ndvi_map_pred.view(-1).cpu().numpy()
                    ndvi_target_flat = ndvi_target.view(-1).cpu().numpy()
                    # Compute the loss on all steps
                    loss_ndvi = mse_loss(ndvi_map_pred, ndvi_target)
                    loss_ndvi_mean = mse_loss(ndvi_mean_pred, ndvi_mean_target)

                # Metrics per horizon k (independent; steps 1..k are not concatenated)
                accumulate_per_step_ndvi_metrics(
                    ndvi_map_pred[0],
                    ndvi_target[0],
                    per_step_valid_mask,
                    per_step_accumulator,
                    min_valid_ratio_step=min_valid_ratio_step,
                )
                    
                # If the sequence is completely cloudy → skip the patch
                if skip_sample:
                    continue

                if cloud_mask_test_enabled:
                    loss_stress_global, loss_stress_map = compute_masked_stress_losses(
                        stress_global_pred[0],
                        stress_map_pred[0],
                        ndvi_target[0],
                        valid_mask.to(device=ndvi_target.device),
                    )
                else:
                    stress_target_global = stress_target.squeeze(-1).long()
                    sg_logits = stress_global_pred.reshape(-1, 3)
                    sg_tgt = stress_target_global.reshape(-1)
                    loss_stress_global = float(F.cross_entropy(sg_logits, sg_tgt).item())

                    stress_map_target = torch.zeros_like(ndvi_target, dtype=torch.long)
                    stress_map_target[(ndvi_target >= 0.1) & (ndvi_target < 0.4)] = 1
                    stress_map_target[ndvi_target < 0.1] = 2
                    Bm, Sm, Hm, Wm, Cm = stress_map_pred.shape
                    sm_logits = stress_map_pred.permute(0, 1, 4, 2, 3).contiguous().reshape(-1, Cm, Hm, Wm)
                    sm_tgt = stress_map_target.reshape(-1, Hm, Wm)
                    loss_stress_map = float(F.cross_entropy(sm_logits, sm_tgt).item())

                # Ternary stress from NDVI: same clear pixels used for the NDVI metrics
                stress_true_cls = compute_stress_ternary_classes_from_ndvi(ndvi_target_flat)
                stress_pred_cls = compute_stress_ternary_classes_from_ndvi(ndvi_pred_flat)
                all_stress_pred.append(stress_pred_cls)
                all_stress_target.append(stress_true_cls)
                batch_stress_metrics = compute_stress_ternary_metrics_from_classes(
                    stress_true_cls, stress_pred_cls
                )
                total_stress_loss += loss_stress_global
                total_stress_map_loss += loss_stress_map
                total_stress_accuracy += batch_stress_metrics["accuracy"]
                total_stress_precision += batch_stress_metrics["precision_macro"]
                total_stress_recall += batch_stress_metrics["recall_macro"]
                total_stress_f1 += batch_stress_metrics["f1_macro"]

                # Accumulate data for the global metrics (BETTER for R², correlation, etc.)
                all_ndvi_pred.append(ndvi_pred_flat)
                all_ndvi_target.append(ndvi_target_flat)
                
                # Compute per-batch metrics (for backward compatibility and debugging)
                if cloud_mask_test_enabled:
                    rmse_ndvi = masked_metrics["rmse"]
                    mae_ndvi = masked_metrics["mae"]
                    mape_ndvi = masked_metrics["mape"]
                    corr_ndvi = masked_metrics["corr"]
                    r2_ndvi = masked_metrics["r2"]
                    explained_var_ndvi = masked_metrics["explained_var"]
                    error_pct_ndvi = {
                        "within_10pct": masked_metrics["within_10pct"],
                        "within_20pct": masked_metrics["within_20pct"],
                    }
                else:
                    rmse_ndvi = np.sqrt(np.mean((ndvi_pred_flat - ndvi_target_flat) ** 2))
                    mae_ndvi = np.mean(np.abs(ndvi_pred_flat - ndvi_target_flat))
                    mape_ndvi = safe_mape(ndvi_target_flat, ndvi_pred_flat)
                    corr_ndvi = safe_correlation(ndvi_target_flat, ndvi_pred_flat)
                    r2_ndvi = safe_r2_score(ndvi_target_flat, ndvi_pred_flat)
                    explained_var_ndvi = safe_explained_variance(ndvi_target_flat, ndvi_pred_flat)
                    error_pct_ndvi = calculate_error_percentages(ndvi_target_flat, ndvi_pred_flat)
                
                # Accumulate per-batch losses and metrics (the global ones are used at the end)
                total_ndvi_loss += float(loss_ndvi if cloud_mask_test_enabled else loss_ndvi.item())
                total_ndvi_mean_loss += float(loss_ndvi_mean if cloud_mask_test_enabled else loss_ndvi_mean.item())
                total_rmse_ndvi += rmse_ndvi
                total_mae_ndvi += mae_ndvi
                total_mape_ndvi += mape_ndvi
                total_corr_ndvi += corr_ndvi
                total_r2_ndvi += r2_ndvi
                total_explained_var_ndvi += explained_var_ndvi
                total_within_10pct_ndvi += error_pct_ndvi['within_10pct']
                total_within_20pct_ndvi += error_pct_ndvi['within_20pct']
                num_samples += 1
                
                # Debug only every 50 batches
                if batch_idx % 50 == 0:
                    print(f"Batch {batch_idx} - NDVI Target mean: {ndvi_target_flat.mean():.4f}, Pred mean: {ndvi_pred_flat.mean():.4f}, R² batch: {r2_ndvi:.4f}")
                
                if batch_idx % 10 == 0:
                    print(f"Batch {batch_idx+1}/{len(test_loader)} - "
                          f"NDVI Loss: {float(loss_ndvi if cloud_mask_test_enabled else loss_ndvi.item()):.4f}, "
                          f"NDVI Mean Loss: {float(loss_ndvi_mean if cloud_mask_test_enabled else loss_ndvi_mean.item()):.4f}, "
                          f"Stress Global Loss: {float(loss_stress_global):.4f}, "
                          f"Stress Map Loss: {float(loss_stress_map):.4f}")
        
        # ===============================
        #   CLOUD FILTERING SUMMARY
        # ===============================
        if cloud_mask_test_enabled:
            mean_valid_ratio = float(np.mean(valid_ratios)) if valid_ratios else 0.0
            print("\n[CLOUD MASK TEST] summary")
            print(f"[CLOUD MASK TEST] samples kept = {num_samples_after_cloud_filter} / {num_samples_original}")
            print(f"[CLOUD MASK TEST] mean valid ratio = {mean_valid_ratio:.4f}")
            print(f"[CLOUD MASK TEST] threshold = {effective_cloud_threshold:.4f}")
            print(f"[CLOUD MASK TEST] min_valid_ratio = {float(getattr(config, 'min_valid_ratio', 0.3)):.4f}")
            print("[CLOUD MASK TEST] stress metrics/losses use the same clear pixels as NDVI\n")
        else:
            mean_valid_ratio = 1.0
            print("\n=== CLOUDY SUMMARY ===")
            print("Num cloudy forecast sequences:", total_cloudy_sequences)
            print("Num clear  forecast sequences:", total_clear_sequences)
            print("================================\n")
        
        # Compute final GLOBAL metrics (on all concatenated data) - BETTER for R², correlation, etc.
        if len(all_ndvi_pred) > 0:
            # Concatenate all data
            all_ndvi_pred_global = np.concatenate(all_ndvi_pred, axis=0)
            all_ndvi_target_global = np.concatenate(all_ndvi_target, axis=0)
            all_stress_pred_global = np.concatenate(all_stress_pred, axis=0)
            all_stress_target_global = np.concatenate(all_stress_target, axis=0)
            
            print(f"\n[INFO] Computing GLOBAL (corrected) metrics on {len(all_ndvi_pred_global)} aggregated values")
            print(f"  (Before: per-batch computation and averaging -> wrong!)")
            print(f"  (Now: full aggregation and global computation -> correct!)")
            
            # Apply post-processing calibration if available
            if calibrator is not None:
                print("\n=== APPLYING POST-PROCESSING CALIBRATION ===")
                all_ndvi_pred_global_before = all_ndvi_pred_global.copy()
                
                # Apply calibration
                all_ndvi_pred_global = calibrator.predict(all_ndvi_pred_global.reshape(-1, 1)).flatten()
                
                # Compute the improvement
                rmse_before = np.sqrt(np.mean((all_ndvi_pred_global_before - all_ndvi_target_global) ** 2))
                rmse_after = np.sqrt(np.mean((all_ndvi_pred_global - all_ndvi_target_global) ** 2))
                r2_before = safe_r2_score(all_ndvi_target_global, all_ndvi_pred_global_before)
                r2_after = safe_r2_score(all_ndvi_target_global, all_ndvi_pred_global)
                mape_before = safe_mape(all_ndvi_target_global, all_ndvi_pred_global_before)
                mape_after = safe_mape(all_ndvi_target_global, all_ndvi_pred_global)
                
                print(f"  RMSE: {rmse_before:.4f} → {rmse_after:.4f} (miglioramento: {((rmse_before - rmse_after) / rmse_before * 100):.2f}%)")
                print(f"  R²: {r2_before:.4f} → {r2_after:.4f} (miglioramento: {((r2_after - r2_before) / abs(r2_before) * 100):.2f}%)")
                print(f"  MAPE: {mape_before:.2f}% → {mape_after:.2f}% (miglioramento: {((mape_before - mape_after) / mape_before * 100):.2f}%)")
                print("✅ Calibration applied\n")
            
            # Compute global metrics (more accurate)
            avg_rmse_ndvi = np.sqrt(np.mean((all_ndvi_pred_global - all_ndvi_target_global) ** 2))
            avg_mae_ndvi = np.mean(np.abs(all_ndvi_pred_global - all_ndvi_target_global))
            avg_mape_ndvi = safe_mape(all_ndvi_target_global, all_ndvi_pred_global)
            avg_corr_ndvi = safe_correlation(all_ndvi_target_global, all_ndvi_pred_global)
            avg_r2_ndvi = safe_r2_score(all_ndvi_target_global, all_ndvi_pred_global)
            avg_explained_var_ndvi = safe_explained_variance(all_ndvi_target_global, all_ndvi_pred_global)
            error_pct_ndvi_global = calculate_error_percentages(all_ndvi_target_global, all_ndvi_pred_global)
            avg_within_10pct_ndvi = error_pct_ndvi_global['within_10pct']
            avg_within_20pct_ndvi = error_pct_ndvi_global['within_20pct']
            
            print(f"  Global R² (corrected): {avg_r2_ndvi:.4f}")
            print(f"  Global correlation (corrected): {avg_corr_ndvi:.4f}")
            print(f"  Global explained variance (corrected): {avg_explained_var_ndvi:.4f}")
            print(f"  Global MAPE (corrected): {avg_mape_ndvi:.4f}%\n")
            
            # Global ternary stress metrics
            stress_metrics_global = compute_stress_ternary_metrics_from_classes(
                all_stress_target_global, all_stress_pred_global
            )
            avg_stress_accuracy = stress_metrics_global["accuracy"]
            avg_stress_precision = stress_metrics_global["precision_macro"]
            avg_stress_recall = stress_metrics_global["recall_macro"]
            avg_stress_f1 = stress_metrics_global["f1_macro"]

            # Ternary stress metrics from NDVI (required for the stress analysis)
            stress_ternary_iou = compute_stress_ternary_iou_from_ndvi(
                all_ndvi_target_global, all_ndvi_pred_global
            )
        else:
            # Fallback (should not happen)
            avg_rmse_ndvi = 0.0
            avg_mae_ndvi = 0.0
            avg_mape_ndvi = 0.0
            avg_corr_ndvi = 0.0
            avg_r2_ndvi = 0.0
            avg_explained_var_ndvi = 0.0
            avg_within_10pct_ndvi = 0.0
            avg_within_20pct_ndvi = 0.0
            avg_stress_accuracy = 0.0
            avg_stress_precision = 0.0
            avg_stress_recall = 0.0
            avg_stress_f1 = 0.0
            stress_ternary_iou = {
                "stress_iou_healthy_ge_0_4": 0.0,
                "stress_iou_warning_0_1_0_4": 0.0,
                "stress_iou_critical_lt_0_1": 0.0,
                "stress_iou_macro": 0.0,
            }

        per_step_results = finalize_per_step_forecast_metrics(per_step_accumulator)
        print_per_step_forecast_summary(per_step_results)
        
        # Mean losses (computed per batch, fine as is)
        ndvi_den = num_samples_after_cloud_filter if cloud_mask_test_enabled else num_samples
        stress_den = num_samples_after_cloud_filter if cloud_mask_test_enabled else num_samples
        avg_ndvi_loss = total_ndvi_loss / ndvi_den if ndvi_den > 0 else 0.0
        avg_ndvi_mean_loss = total_ndvi_mean_loss / ndvi_den if ndvi_den > 0 else 0.0
        avg_stress_loss = total_stress_loss / stress_den if stress_den > 0 else 0.0
        avg_stress_map_loss = total_stress_map_loss / stress_den if stress_den > 0 else 0.0
        
        print("\n=== FORECASTING TEST RESULTS ===")
        if cloud_mask_test_enabled:
            print(f"Number of original samples: {num_samples_original}")
            print(f"Number of samples after cloud filter: {num_samples_after_cloud_filter}")
            print(f"Mean valid ratio: {mean_valid_ratio:.4f}")
        else:
            print(f"Number of tested samples: {num_samples}")
        print(f"\n--- NDVI metrics (regression) ---")
        print(f"Mean NDVI Map Loss: {avg_ndvi_loss:.4f}")
        print(f"Mean NDVI Mean Loss: {avg_ndvi_mean_loss:.4f}")
        print(f"Mean NDVI RMSE: {avg_rmse_ndvi:.4f}")
        print(f"Mean NDVI MAE: {avg_mae_ndvi:.4f}")
        print(f"Mean NDVI MAPE: {avg_mape_ndvi:.4f}%")
        print(f"NDVI global correlation (corrected): {avg_corr_ndvi:.4f}")
        print(f"NDVI global R² (corrected): {avg_r2_ndvi:.4f}")
        print(f"NDVI global explained variance (corrected): {avg_explained_var_ndvi:.4f}")
        print(f"NDVI predictions within 10% error: {avg_within_10pct_ndvi:.2%}")
        print(f"NDVI predictions within 20% error: {avg_within_20pct_ndvi:.2%}")
        print(f"\n--- Stress metrics (classification) ---")
        print(f"Mean Stress Global Loss: {avg_stress_loss:.4f}")
        print(f"Mean Stress Map Loss: {avg_stress_map_loss:.4f}")
        print(f"Mean Stress Accuracy: {avg_stress_accuracy:.4f}")
        print(f"Mean Stress Precision: {avg_stress_precision:.4f}")
        print(f"Mean Stress Recall: {avg_stress_recall:.4f}")
        print(f"Mean Stress F1-Score: {avg_stress_f1:.4f}")
        print(f"\n--- Ternary Stress from NDVI (IoU) ---")
        print(f"IoU healthy (NDVI >= 0.4): {stress_ternary_iou['stress_iou_healthy_ge_0_4']:.4f}")
        print(f"IoU warning (0.1 <= NDVI < 0.4): {stress_ternary_iou['stress_iou_warning_0_1_0_4']:.4f}")
        print(f"IoU critical (NDVI < 0.1): {stress_ternary_iou['stress_iou_critical_lt_0_1']:.4f}")
        print(f"Macro IoU (3 classes): {stress_ternary_iou['stress_iou_macro']:.4f}")
        print(f"\n--- Overall metrics ---")
        print(f"Mean total loss: {avg_ndvi_loss + avg_ndvi_mean_loss + avg_stress_loss + avg_stress_map_loss:.4f}")
        
        # Save results
        def convert_numpy_to_python(obj):
            """Converts numpy objects into standard Python types for JSON"""
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_numpy_to_python(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_to_python(item) for item in obj]
            else:
                return obj

        results = {
            "num_samples": num_samples_after_cloud_filter if cloud_mask_test_enabled else num_samples,
            "num_samples_original": num_samples_original if cloud_mask_test_enabled else num_samples,
            "num_samples_after_cloud_filter": num_samples_after_cloud_filter if cloud_mask_test_enabled else num_samples,
            "mean_valid_ratio": mean_valid_ratio,
            "cloud_threshold": float(effective_cloud_threshold),
            "min_valid_ratio": float(getattr(config, "min_valid_ratio", 0.3)),
            "cloud_mask_timesteps": str(getattr(config, "cloud_mask_timesteps", "forecast_target")),
            "masked_evaluation": bool(cloud_mask_test_enabled),
            "stress_masked_like_ndvi": bool(cloud_mask_test_enabled),
            "ndvi_map_loss": avg_ndvi_loss,
            "ndvi_mean_loss": avg_ndvi_mean_loss,
            "stress_global_loss": avg_stress_loss,
            "stress_map_loss": avg_stress_map_loss,
            "total_loss": avg_ndvi_loss + avg_ndvi_mean_loss + avg_stress_loss + avg_stress_map_loss,
            "ndvi_rmse": avg_rmse_ndvi,
            "ndvi_mae": avg_mae_ndvi,
            "ndvi_mape": avg_mape_ndvi,
            "ndvi_correlation": avg_corr_ndvi,
            "ndvi_r2": avg_r2_ndvi,
            "ndvi_explained_variance": avg_explained_var_ndvi,
            "ndvi_within_10pct": avg_within_10pct_ndvi,
            "ndvi_within_20pct": avg_within_20pct_ndvi,
            "stress_accuracy": avg_stress_accuracy,
            "stress_precision": avg_stress_precision,
            "stress_recall": avg_stress_recall,
            "stress_f1": avg_stress_f1,
            "stress_iou_healthy_ge_0_4": stress_ternary_iou["stress_iou_healthy_ge_0_4"],
            "stress_iou_warning_0_1_0_4": stress_ternary_iou["stress_iou_warning_0_1_0_4"],
            "stress_iou_critical_lt_0_1": stress_ternary_iou["stress_iou_critical_lt_0_1"],
            "stress_iou_macro": stress_ternary_iou["stress_iou_macro"],
            "per_forecast_step_metrics": per_step_results,
        }

        # Convert all values
        results = convert_numpy_to_python(results)

        # Save to a JSON file under res_dir/Fold_{n}/ (not in res_dir, to avoid overwriting across folds)
        results_path = os.path.join(fold_out_dir, "test_forecasting_results.json")
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        print(f"[OK] Results saved to: {results_path}")
        
        # After the standard test, save specific predictions
        specific_predictions = save_specific_predictions(model, test_loader, config, fold_out_dir)
        return
        
    # ===============================
    # Original code for panoptic/semantic
    # ===============================
    fold_sequence = [[train, val, test] for train, val, test in PASTIS_FOLD_SEQUENCE]

    fold_sequence = (
        fold_sequence if config.fold is None else [fold_sequence[config.fold - 1]]
    )

    model = _get_utae_model_utils().get_model(config, mode="panoptic")
    model = model.to(device)
    print(model)
    print("TOTAL TRAINABLE PARAMETERS :", config.N_params)

    from src.panoptic.paps_loss import PaPsLoss

    for fold, (train_folds, val_fold, test_fold) in enumerate(fold_sequence):
        if config.fold is not None:
            fold = config.fold - 1
        dt_args = dict(
            folder=config.dataset_folder,
            norm=True,
            reference_date=config.ref_date,
            mono_date=config.mono_date,
            target="instance",
        )

        dt_test = PASTIS_Dataset(**dt_args, folds=test_fold)

        test_loader = data.DataLoader(
            dt_test,
            batch_size=config.batch_size,
            shuffle=True,
            drop_last=True,
            collate_fn=pad_collate,
            num_workers=config.num_workers,
        )

        # Load weights
        sd = torch.load(
            os.path.join(config.weight_folder, "Fold_{}".format(fold+1), "model.pth.tar"),
            map_location=device,
        )
        model.load_state_dict(sd["state_dict"])

        criterion = PaPsLoss(
            l_center=config.l_center,
            l_size=config.l_size,
            l_shape=config.l_shape,
            l_class=config.l_class,
            beta=config.beta,
            void_label=config.void_label,
        )
        print("Testing . . .")
        model.eval()
        test_metrics, tables = iterate(
            model,
            data_loader=test_loader,
            criterion=criterion,
            config=config,
            optimizer=None,
            mode="test",
            device=device,
        )
        save_results(fold + 1, test_metrics, tables, config)


if __name__ == "__main__":
    test_config = parser.parse_args()

    # Clean the paths of any odd characters or quotes
    if hasattr(test_config, 'weight_folder') and test_config.weight_folder:
        # Remove double quotes and leading/trailing spaces, but keep spaces inside the path
        test_config.weight_folder = test_config.weight_folder.strip('"\' ')
    
    if hasattr(test_config, 'dataset_folder') and test_config.dataset_folder:
        # Remove double quotes and leading/trailing spaces, but keep spaces inside the path
        test_config.dataset_folder = test_config.dataset_folder.strip('"\' ')
    
    if hasattr(test_config, 'res_dir') and test_config.res_dir:
        # Remove double quotes and leading/trailing spaces, but keep spaces inside the path
        test_config.res_dir = test_config.res_dir.strip('"\' ')

    # Try to load conf.json, otherwise use default values
    try:
        conf_path = os.path.join(test_config.weight_folder, "conf.json")
        with open(conf_path) as file:
            model_config = json.loads(file.read())
    except FileNotFoundError:
        print("[WARNING] conf.json not found, using default values")
        model_config = {
            "encoder_widths": [64, 64, 64, 128],
            "decoder_widths": [32, 32, 64, 128],
            "out_conv": [32, 20],
            "str_conv_k": 4,
            "str_conv_s": 2,
            "str_conv_p": 1,
            "agg_mode": "att_group",
            "encoder_norm": "group",
            "n_head": 16,
            "d_model": 256,
            "d_k": 4,
            "pad_value": 0,
            "padding_mode": "reflect",
            "ref_date": "2018-09-01",
            "mono_date": None,
            "rdm_seed": 1
        }

    config = {**model_config, **vars(test_config)}
    config = argparse.Namespace(**config)
    config.fold = test_config.fold
    
    # Add missing parameters for forecasting
    if not hasattr(config, 'mode'):
        config.mode = 'panoptic'
    if not hasattr(config, 'input_steps'):
        config.input_steps = 4
    if not hasattr(config, 'forecast_steps'):
        config.forecast_steps = 2
    if not hasattr(config, 'forecast_lag_days'):
        config.forecast_lag_days = 7.0
    if not hasattr(config, 'ndvi_stress_threshold'):
        config.ndvi_stress_threshold = 0.4
    if not hasattr(config, 'encoder_widths'):
        config.encoder_widths = [64, 64, 64, 128]
    if not hasattr(config, 'decoder_widths'):
        config.decoder_widths = [32, 32, 64, 128]
    if not hasattr(config, 'out_conv'):
        config.out_conv = [32, 20]
    if not hasattr(config, 'str_conv_k'):
        config.str_conv_k = 4
    if not hasattr(config, 'str_conv_s'):
        config.str_conv_s = 2
    if not hasattr(config, 'str_conv_p'):
        config.str_conv_p = 1
    if not hasattr(config, 'agg_mode'):
        config.agg_mode = 'att_group'
    if not hasattr(config, 'encoder_norm'):
        config.encoder_norm = 'group'
    if not hasattr(config, 'n_head'):
        config.n_head = 16
    if not hasattr(config, 'd_model'):
        config.d_model = 256
    if not hasattr(config, 'd_k'):
        config.d_k = 4
    if not hasattr(config, 'pad_value'):
        config.pad_value = 0
    if not hasattr(config, 'padding_mode'):
        config.padding_mode = 'reflect'

    pprint.pprint(config)
    if bool(getattr(config, "confiltro_sweep", False)):
        if config.mode != "forecasting":
            raise ValueError("--confiltro_sweep is supported only with --mode forecasting")
        run_confiltro_sweep(config)
    else:
        main(config)
