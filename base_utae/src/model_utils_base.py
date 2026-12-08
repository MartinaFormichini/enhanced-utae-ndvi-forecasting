"""
Base U-TAE forecasting: UTAE backbone (L-TAE temporal attention) + lightweight NDVI head.
No MSA in the prediction head, no stress branches (ablation baseline for CEA).
"""
from src.backbones.utae import UTAE
import torch
import torch.nn as nn


class BaseForecastingHead(nn.Module):
    """Decoder features -> NDVI map + patch mean. No spatial attention module, no stress."""

    def __init__(self, in_channels: int, forecast_steps: int):
        super().__init__()
        self.forecast_steps = forecast_steps

        self.ndvi_map_backbone = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, forecast_steps, 1),
            nn.Tanh(),
        )
        self.ndvi_mean_backbone = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, forecast_steps),
            nn.Tanh(),
        )

    def forward(self, x):
        ndvi_map = self.ndvi_map_backbone(x)
        ndvi_mean = self.ndvi_mean_backbone(x).unsqueeze(-1)
        return ndvi_map, ndvi_mean


class BaseUTAEForecastingModel(nn.Module):
    """UTAE encoder-decoder + BaseForecastingHead (NDVI-only)."""

    def __init__(self, config):
        super().__init__()
        self.backbone = UTAE(
            input_dim=10,
            encoder_widths=config.encoder_widths,
            decoder_widths=config.decoder_widths,
            out_conv=config.out_conv,
            str_conv_k=config.str_conv_k,
            str_conv_s=config.str_conv_s,
            str_conv_p=config.str_conv_p,
            agg_mode=config.agg_mode,
            encoder_norm=config.encoder_norm,
            n_head=config.n_head,
            d_model=config.d_model,
            d_k=config.d_k,
            encoder=True,
            return_maps=True,
            pad_value=config.pad_value,
            padding_mode=config.padding_mode,
        )
        in_channels = config.decoder_widths[0]
        self.head = BaseForecastingHead(in_channels, config.forecast_steps)

    def forward(self, x, batch_positions=None, forecast=True):
        backbone_output = self.backbone(
            x, batch_positions=batch_positions, return_att=False
        )
        if isinstance(backbone_output, tuple):
            features = backbone_output[0]
        else:
            features = backbone_output
        return self.head(features)


def get_model(config, mode="forecasting"):
    if mode == "forecasting":
        return BaseUTAEForecastingModel(config)
    raise ValueError(
        f"model_utils_base supports only mode='forecasting', got '{mode}'. "
        "Use model_utils_minimal for panoptic/semantic modes."
    )
