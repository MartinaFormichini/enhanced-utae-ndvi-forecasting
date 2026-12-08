"""
Cloud / quality mask for forecasting, aligned with test_optimized_with_cloud_classifier_with_cnn-Copia.py.

Uses the last 1–2 input timesteps: ResNet spatial cloud prob + optional statistical score,
combined as in the test script. If any checked step is “bad”, all forecast steps are masked out.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def compute_rf_features_exact(s2_image):
    """
    SAME 27 features as the Random Forest (notebook). s2_image: (C, H, W).
    """
    if isinstance(s2_image, torch.Tensor):
        x_t = s2_image.detach().cpu().numpy()
    else:
        x_t = s2_image

    C, H, W = x_t.shape
    feats = []

    for c in range(C):
        band = x_t[c]
        feats.append(band.mean())
        feats.append(band.std())

    red = x_t[3]
    nir = x_t[7]
    ndvi = (nir - red) / (nir + red + 1e-6)

    feats.append(ndvi.mean())
    feats.append(ndvi.std())
    feats.append((ndvi < 0).mean())
    feats.append((ndvi > 0.7).mean())

    blue = x_t[1]
    feats.append(blue.mean())
    feats.append(blue.std())
    feats.append((blue > 0.25).mean())

    return np.array(feats, dtype=np.float32)


def compute_rgb_quality_features(s2_image, rgb_image):
    if isinstance(s2_image, torch.Tensor):
        s2_np = s2_image.detach().cpu().numpy()
    else:
        s2_np = s2_image

    if isinstance(rgb_image, torch.Tensor):
        rgb_np = rgb_image.detach().cpu().numpy()
    else:
        rgb_np = rgb_image

    features = {}
    rf_feats = compute_rf_features_exact(s2_image)
    C = s2_np.shape[0]
    idx = 0
    for c in range(C):
        features[f"band{c}_mean"] = float(rf_feats[idx])
        features[f"band{c}_std"] = float(rf_feats[idx + 1])
        idx += 2

    features["ndvi_mean"] = float(rf_feats[idx])
    features["ndvi_std"] = float(rf_feats[idx + 1])
    features["ndvi_negative_ratio"] = float(rf_feats[idx + 2])
    features["ndvi_high_ratio"] = float(rf_feats[idx + 3])
    idx += 4

    features["blue_mean"] = float(rf_feats[idx])
    features["blue_std"] = float(rf_feats[idx + 1])
    features["blue_high_ratio"] = float(rf_feats[idx + 2])

    rgb_std_per_pixel = rgb_np.std(axis=0)
    features["rgb_saturation_mean"] = float(rgb_std_per_pixel.mean())
    features["rgb_low_variance"] = float((rgb_std_per_pixel < 0.1).mean())

    rgb_max = rgb_np.max(axis=0)
    rgb_min = rgb_np.min(axis=0)
    rgb_contrast_per_pixel = rgb_max - rgb_min
    features["rgb_contrast"] = float(rgb_contrast_per_pixel.mean())

    rgb_brightness_per_pixel = rgb_np.mean(axis=0)
    features["rgb_brightness"] = float(rgb_brightness_per_pixel.mean())

    return features


def compute_statistical_quality_score(features):
    score = 1.0

    if features["ndvi_negative_ratio"] > 0.05:
        penalty = min(0.9, features["ndvi_negative_ratio"] * 1.5)
        score *= 1.0 - penalty

    if features["ndvi_std"] > 0.25:
        penalty = min(0.7, (features["ndvi_std"] - 0.25) * 1.0)
        score *= 1.0 - penalty

    if features["blue_high_ratio"] > 0.15:
        penalty = min(0.8, features["blue_high_ratio"] * 1.2)
        score *= 1.0 - penalty

    if features["rgb_low_variance"] > 0.25:
        penalty = min(0.7, features["rgb_low_variance"] * 1.0)
        score *= 1.0 - penalty

    if features["rgb_contrast"] < 0.15:
        penalty = 0.5 - (features["rgb_contrast"] / 0.15) * 0.3
        score *= 1.0 - penalty

    if features["ndvi_mean"] < -0.1:
        penalty = min(0.5, abs(features["ndvi_mean"]) * 2.0)
        score *= 1.0 - penalty

    if features["rgb_brightness"] > 0.6:
        penalty = min(0.4, (features["rgb_brightness"] - 0.6) * 1.0)
        score *= 1.0 - penalty

    if features["rgb_saturation_mean"] < 0.1:
        penalty = 0.3
        score *= 1.0 - penalty

    if features["ndvi_mean"] > 0.4:
        score *= 1.05

    if features["ndvi_std"] > 0.6:
        penalty = min(0.5, (features["ndvi_std"] - 0.6) * 1.5)
        score *= 1.0 - penalty

    return max(0.0, min(1.0, score))


def convert_pastis_to_rgb(s2_image, normalize=True):
    if s2_image.dim() == 4:
        T, C, H, W = s2_image.shape
        rgb = s2_image[:, [0, 1, 2], :, :]
        if normalize:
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
    if s2_image.dim() == 3:
        rgb = s2_image[[0, 1, 2], :, :].clone()
        if normalize:
            for c in range(3):
                band = rgb[c, :, :]
                min_val = band.min()
                max_val = band.max()
                if max_val > min_val:
                    rgb[c, :, :] = (band - min_val) / (max_val - min_val)
                else:
                    rgb[c, :, :] = torch.zeros_like(band)
        return rgb
    raise ValueError(f"Unsupported image format: {s2_image.shape}")


def detect_clouds_spatial(cloud_model, rgb_image, device, patch_size=128, stride=64, threshold=0.5):
    cloud_model.eval()

    with torch.no_grad():
        if rgb_image.dim() == 4:
            T, C, H, W = rgb_image.shape
            cloud_masks = []
            cloud_probs = []
            for t in range(T):
                mask, prob = detect_clouds_spatial(
                    cloud_model, rgb_image[t], device, patch_size, stride, threshold
                )
                cloud_masks.append(mask)
                cloud_probs.append(prob)
            return torch.stack(cloud_masks, dim=0), torch.stack(cloud_probs, dim=0)

        if rgb_image.dim() == 3:
            C, H, W = rgb_image.shape
            if H == 128 and W == 128:
                rgb_resized = F.interpolate(
                    rgb_image.unsqueeze(0),
                    size=(512, 512),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
                rgb_batch = rgb_resized.unsqueeze(0).to(device)
                logits = cloud_model(rgb_batch)
                probs = F.softmax(logits, dim=1)
                cloud_prob_patch = probs[0, 1].item()
                cloud_mask = torch.full((H, W), 1.0 if cloud_prob_patch > threshold else 0.0)
                cloud_prob = torch.full((H, W), cloud_prob_patch)
                return cloud_mask, cloud_prob

            cloud_mask = torch.zeros(H, W)
            cloud_prob = torch.zeros(H, W)
            count = torch.zeros(H, W)
            for y in range(0, H - patch_size + 1, stride):
                for x in range(0, W - patch_size + 1, stride):
                    patch = rgb_image[:, y : y + patch_size, x : x + patch_size]
                    patch_resized = F.interpolate(
                        patch.unsqueeze(0),
                        size=(512, 512),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0)
                    patch_batch = patch_resized.unsqueeze(0).to(device)
                    logits = cloud_model(patch_batch)
                    probs = F.softmax(logits, dim=1)
                    cloud_prob_patch = probs[0, 1].item()
                    cloud_mask[y : y + patch_size, x : x + patch_size] += (
                        1.0 if cloud_prob_patch > threshold else 0.0
                    )
                    cloud_prob[y : y + patch_size, x : x + patch_size] += cloud_prob_patch
                    count[y : y + patch_size, x : x + patch_size] += 1.0
            cloud_prob = cloud_prob / (count + 1e-8)
            cloud_mask = (cloud_prob > threshold).float()
            return cloud_mask, cloud_prob

        raise ValueError(f"Unsupported image format: {rgb_image.shape}")


def compute_forecast_clear_mask(
    x_tensor,
    cloud_model,
    device,
    input_steps,
    forecast_steps,
    threshold=0.5,
    use_statistical_features=False,
    statistical_weight=0.5,
    combination_mode="boosted",
    random_forest_clf=None,
):
    """
    x_tensor: (T, C, H, W) with T == input_steps (same input tensor given to the model, as in the test).

    Rule: last 1–2 input steps; if at least one is “cloudy” (combined score > threshold),
    clear_mask is all False for all forecast_steps; otherwise all True.
    """
    _ = random_forest_clf  # API parity with test script
    T = x_tensor.shape[0]

    if T < input_steps:
        print(f"[WARNING] compute_forecast_clear_mask: T={T} < input_steps={input_steps}, treating all as clear.")
        return np.ones(forecast_steps, dtype=bool)

    start_t = max(0, input_steps - 2)
    used_ts = list(range(start_t, input_steps))

    flags = []

    for t in used_ts:
        step_s2 = x_tensor[t]
        step_rgb = convert_pastis_to_rgb(step_s2, normalize=True)

        if cloud_model is None:
            raise ValueError("cloud_model must be provided for the filter")

        _, cloud_prob_step = detect_clouds_spatial(
            cloud_model, step_rgb, device, threshold=threshold
        )

        if isinstance(cloud_prob_step, torch.Tensor):
            p_cloudy_resnet = cloud_prob_step.mean().item()
        else:
            p_cloudy_resnet = float(cloud_prob_step)

        if use_statistical_features:
            features = compute_rgb_quality_features(step_s2, step_rgb)
            quality_score = compute_statistical_quality_score(features)
            stat_problem_prob = 1.0 - quality_score
            resnet_weight = 1.0 - statistical_weight

            if combination_mode == "linear":
                combined_score = resnet_weight * p_cloudy_resnet + statistical_weight * stat_problem_prob
            elif combination_mode == "max":
                combined_score = max(p_cloudy_resnet, stat_problem_prob)
            elif combination_mode == "boosted":
                combined_linear = resnet_weight * p_cloudy_resnet + statistical_weight * stat_problem_prob
                if p_cloudy_resnet > 0.3 and stat_problem_prob > 0.3:
                    combined_score = 0.6 * max(p_cloudy_resnet, stat_problem_prob) + 0.4 * combined_linear
                else:
                    combined_score = combined_linear
            else:
                combined_score = resnet_weight * p_cloudy_resnet + statistical_weight * stat_problem_prob

            final_score = combined_score
        else:
            final_score = p_cloudy_resnet

        flags.append(final_score > threshold)

    is_cloudy_seq = any(flags)

    if is_cloudy_seq:
        clear_mask = np.zeros(forecast_steps, dtype=bool)
    else:
        clear_mask = np.ones(forecast_steps, dtype=bool)

    return clear_mask


def is_sequence_cloudy_from_input_batch(
    x_input_cpu,
    cloud_model,
    device,
    input_steps,
    forecast_steps=1,
    threshold=0.5,
    use_statistical_features=False,
    statistical_weight=0.5,
    combination_mode="boosted",
):
    """True if the sequence must be discarded as in the test (clear_mask all False)."""
    clear_mask = compute_forecast_clear_mask(
        x_input_cpu,
        cloud_model,
        device,
        input_steps,
        forecast_steps,
        threshold=threshold,
        use_statistical_features=use_statistical_features,
        statistical_weight=statistical_weight,
        combination_mode=combination_mode,
    )
    return clear_mask.sum() == 0
