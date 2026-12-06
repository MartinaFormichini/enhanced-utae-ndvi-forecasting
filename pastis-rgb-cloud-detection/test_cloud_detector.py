"""Re-test of the cloud-detector U-Nets on their respective test folds.

Uses the same functions as train_unet_pastis_rgb.py (dataset, U-Net, evaluate),
so accuracy and mIoU are computed exactly as during training.

cloud_detector Fold_N -> tested on pastis-rgb-foldN.

Usage (from the folder containing train_unet_pastis_rgb.py):
    python test_cloud_detector.py
    python test_cloud_detector.py --device cpu
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from train_unet_pastis_rgb import (
    UNet,
    PastisRgbDataset,
    collect_pairs,
    evaluate,
    load_class_colors,
)

HERE = Path(__file__).resolve().parent

# Values reported in the training logs ([TEST] line) and in Table 2 of the paper.
EXPECTED_FROM_LOGS = {
    1: (0.9571, 0.8998),
    2: (0.9643, 0.9059),
    3: (0.9469, 0.8680),
    4: (0.9463, 0.8709),
    5: (0.9603, 0.9139),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base_dir", default=str(HERE / "PASTIS_RGB"),
                   help="Folder with pastis-rgb-fold1..5 (each with images/ and masks/)")
    p.add_argument("--ckpt_dir", default=str(HERE / "cloud_detector"),
                   help="Folder with Fold_1..Fold_5/model.pth.tar")
    p.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--image_size", type=int, default=128)
    p.add_argument("--base_channels", type=int, default=32)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    print(f"[INFO] Device: {device}")
    base_dir = Path(args.base_dir)
    ckpt_dir = Path(args.ckpt_dir)

    rows = []
    for n in args.folds:
        fold_name = f"pastis-rgb-fold{n}"
        pairs, mapping = collect_pairs(base_dir, [fold_name])
        class_colors = [c for _, c in load_class_colors(mapping[0])]
        num_classes = len(class_colors)

        ds = PastisRgbDataset(pairs, image_size=args.image_size,
                              num_classes=num_classes, class_colors=class_colors)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

        ckpt_path = ckpt_dir / f"Fold_{n}" / "model.pth.tar"
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model = UNet(in_channels=3, num_classes=num_classes, base_channels=args.base_channels).to(device)
        model.load_state_dict(state)
        best_epoch = ckpt.get("epoch", "?") if isinstance(ckpt, dict) else "?"

        criterion = nn.CrossEntropyLoss(ignore_index=255)
        loss, acc, miou = evaluate(model, loader, criterion, device, num_classes)
        acc_log, miou_log = EXPECTED_FROM_LOGS.get(n, (float("nan"), float("nan")))
        print(f"Fold {n}: {len(pairs)} images | best epoch {best_epoch} | "
              f"acc={acc:.4f} (log {acc_log:.4f}) | mIoU={miou:.4f} (log {miou_log:.4f})")
        rows.append((n, len(pairs), acc, miou, acc_log, miou_log))

    if len(rows) > 1:
        acc = np.array([r[2] for r in rows]); miou = np.array([r[3] for r in rows])
        n_img = sum(r[1] for r in rows)
        print("-" * 70)
        print(f"Total test images: {n_img}")
        print(f"Accuracy: {acc.mean():.3f} ± {acc.std(ddof=1):.3f}   (paper: 0.955 ± 0.008)")
        print(f"mIoU:     {miou.mean():.3f} ± {miou.std(ddof=1):.3f}   (paper: 0.892 ± 0.021)")
        diff = max(max(abs(r[2] - r[4]), abs(r[3] - r[5])) for r in rows)
        print(f"Maximum difference from the logs: {diff:.4f}")
        print("SAME PERFORMANCE AS IN THE PAPER" if diff < 5e-4 else "WARNING: values differ from the logs")


if __name__ == "__main__":
    main()
