"""
UTAE + multi-task forecasting head (NDVI map/mean + stress global/map) WITHOUT MSA.

Ablation: same multitask branches as model_utils_minimal (Full with MSA), but no
MinimalTemporalAttention in the prediction head. UTAE backbone L-TAE is unchanged.
"""
from src.backbones.utae import UTAE
import torch
import torch.nn as nn


class MultitaskForecastingHeadNoMSA(nn.Module):
    """Decoder features -> NDVI + stress ternario. No spatial/temporal attention module in head."""

    def __init__(self, in_channels: int, forecast_steps: int, ndvi_stress_threshold: float = 0.4):
        super().__init__()
        self.forecast_steps = forecast_steps
        self.num_stress_classes = 3
        self.ndvi_stress_threshold = ndvi_stress_threshold

        self.ndvi_map_backbone = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Dropout2d(0.05),
            nn.Conv2d(32, forecast_steps, 1),
            nn.Tanh(),
        )
        self.ndvi_map_scale = nn.Parameter(torch.tensor(1.0))
        self.ndvi_mean_backbone = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(32, forecast_steps),
            nn.Tanh(),
        )
        self.ndvi_mean_scale = nn.Parameter(torch.tensor(1.0))
        self.stress_global = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, forecast_steps * self.num_stress_classes),
        )
        self.stress_map_head = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, forecast_steps * self.num_stress_classes, 1),
        )

    def forward(self, x: torch.Tensor):
        ndvi_map = self.ndvi_map_backbone(x) * torch.clamp(self.ndvi_map_scale, 0.7, 1.3)
        ndvi_mean = (
            self.ndvi_mean_backbone(x) * torch.clamp(self.ndvi_mean_scale, 0.7, 1.3)
        ).unsqueeze(-1)

        stress_global_logits = self.stress_global(x).view(
            x.shape[0], self.forecast_steps, self.num_stress_classes
        )
        stress_map_logits = self.stress_map_head(x)
        b, _, h, w = stress_map_logits.shape
        stress_map = stress_map_logits.view(
            b, self.forecast_steps, self.num_stress_classes, h, w
        ).permute(0, 1, 3, 4, 2).contiguous()

        return ndvi_map, ndvi_mean, stress_global_logits, stress_map


class UTAEMultitaskNoMSAModel(nn.Module):
    """UTAE encoder-decoder + multitask head without MSA."""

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
        self.head = MultitaskForecastingHeadNoMSA(
            in_channels,
            config.forecast_steps,
            ndvi_stress_threshold=getattr(config, "ndvi_stress_threshold", 0.4),
        )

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
        return UTAEMultitaskNoMSAModel(config)
    raise ValueError(
        f"model_utils_multitask_no_msa supports only mode='forecasting', got '{mode}'. "
        "Use model_utils_minimal for panoptic/semantic modes."
    )
