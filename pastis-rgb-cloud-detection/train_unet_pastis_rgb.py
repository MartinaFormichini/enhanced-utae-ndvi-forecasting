import argparse
import csv
import random
import re
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class _TeeStream:
    def __init__(self, primary, secondary) -> None:
        self._primary = primary
        self._secondary = secondary

    def write(self, data: str) -> int:
        self._primary.write(data)
        self._secondary.write(data)
        return len(data)

    def flush(self) -> None:
        self._primary.flush()
        self._secondary.flush()


@contextmanager
def tee_stdout_stderr(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as fp:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = _TeeStream(old_out, fp)
        sys.stderr = _TeeStream(old_err, fp)
        try:
            yield
        finally:
            sys.stdout = old_out
            sys.stderr = old_err


class DoubleConv(nn.Module):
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


class UNet(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 2, base_channels: int = 32) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 16

        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.bottleneck = DoubleConv(c4, c5)

        self.pool = nn.MaxPool2d(2)

        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(c4 + c4, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c3 + c3, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c2 + c2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c1 + c1, c1)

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


def _parse_color_triplet(s: str) -> Tuple[int, int, int]:
    parts = s.strip().split()
    if len(parts) != 3:
        raise ValueError(f"Invalid color: '{s}'")
    return int(parts[0]), int(parts[1]), int(parts[2])


def load_class_colors(csv_path: Path) -> List[Tuple[str, Tuple[int, int, int]]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"class_mapping.csv not found: {csv_path}")
    classes: List[Tuple[str, Tuple[int, int, int]]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get("class_name", "") or "").strip()
            color = (row.get("class_color", "") or "").strip()
            if not name or not color:
                continue
            if name.startswith("__"):
                continue
            classes.append((name, _parse_color_triplet(color)))
    if not classes:
        raise RuntimeError(f"No valid class found in {csv_path}")
    return classes


def build_image_index(fold_dir: Path) -> Dict[str, Path]:
    image_index: Dict[str, Path] = {}
    for file_path in fold_dir.rglob("*"):
        if not file_path.is_file():
            continue
        if "masks" in {p.lower() for p in file_path.parts}:
            continue
        if file_path.suffix.lower() not in IMG_EXTENSIONS:
            continue
        image_index[file_path.stem] = file_path
    return image_index


def collect_pairs(base_dir: Path, folds: Sequence[str]) -> Tuple[List[Tuple[Path, Path]], List[Path]]:
    pairs: List[Tuple[Path, Path]] = []
    mapping_paths: List[Path] = []

    for fold_name in folds:
        fold_dir = base_dir / fold_name
        masks_dir = fold_dir / "masks"
        mapping_paths.append(fold_dir / "class_mapping.csv")

        if not fold_dir.exists():
            raise FileNotFoundError(f"Fold not found: {fold_dir}")
        if not masks_dir.exists():
            raise FileNotFoundError(f"Mask folder not found: {masks_dir}")

        image_index = build_image_index(fold_dir)
        if not image_index:
            raise RuntimeError(
                f"No image found in {fold_dir}. "
                "Make sure there are RGB files (png/jpg/...) outside 'masks'."
            )

        missing = 0
        for mask_path in masks_dir.glob("*.png"):
            stem = mask_path.stem
            img_path = image_index.get(stem)
            if img_path is None:
                missing += 1
                continue
            pairs.append((img_path, mask_path))

        if missing > 0:
            print(f"[WARN] {fold_name}: {missing} masks without a matching image.")

    if not pairs:
        raise RuntimeError("No image/mask pair found.")

    return pairs, mapping_paths


class PastisRgbDataset(Dataset):
    def __init__(
        self,
        pairs: Sequence[Tuple[Path, Path]],
        image_size: int = 128,
        num_classes: int = 2,
        class_colors: Sequence[Tuple[int, int, int]] | None = None,
        ignore_index: int = 255,
    ) -> None:
        self.pairs = list(pairs)
        self.image_size = image_size
        self.num_classes = num_classes
        self.class_colors = list(class_colors or [])
        self.ignore_index = ignore_index

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.pairs[idx]

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("RGB")

        if self.image_size > 0:
            image = image.resize((self.image_size, self.image_size), resample=Image.BILINEAR)
            mask = mask.resize((self.image_size, self.image_size), resample=Image.NEAREST)

        image_np = np.asarray(image, dtype=np.float32) / 255.0
        mask_rgb = np.asarray(mask, dtype=np.uint8)
        mask_np = np.full(mask_rgb.shape[:2], self.ignore_index, dtype=np.int64)
        if self.class_colors:
            for class_id, rgb in enumerate(self.class_colors):
                color = np.array(rgb, dtype=np.uint8).reshape(1, 1, 3)
                hit = np.all(mask_rgb == color, axis=2)
                mask_np[hit] = class_id
        else:
            mask_np = np.clip(mask_rgb[..., 0].astype(np.int64), 0, self.num_classes - 1)

        image_t = torch.from_numpy(image_np).permute(2, 0, 1).contiguous()
        mask_t = torch.from_numpy(mask_np).contiguous()
        return image_t, mask_t


def split_pairs(
    pairs: Sequence[Tuple[Path, Path]], val_ratio: float, seed: int
) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]]]:
    pairs = list(pairs)
    rng = random.Random(seed)
    rng.shuffle(pairs)
    n_val = int(len(pairs) * val_ratio)
    n_val = max(1, n_val) if len(pairs) > 1 else 0
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]
    return train_pairs, val_pairs


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, num_classes: int
) -> Tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_pixels = 0
    total_correct = 0
    confmat = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)
        logits = model(images)
        loss = criterion(logits, masks)
        total_loss += float(loss.item()) * images.size(0)

        preds = torch.argmax(logits, dim=1)
        total_correct += int((preds == masks).sum().item())
        total_pixels += int(masks.numel())

        valid = (masks >= 0) & (masks < num_classes)
        t = masks[valid].view(-1)
        p = preds[valid].view(-1)
        bincount = torch.bincount(num_classes * t + p, minlength=num_classes * num_classes)
        confmat += bincount.view(num_classes, num_classes)

    ious: List[float] = []
    for cls in range(num_classes):
        tp = confmat[cls, cls].item()
        fp = confmat[:, cls].sum().item() - tp
        fn = confmat[cls, :].sum().item() - tp
        den = tp + fp + fn
        if den > 0:
            ious.append(tp / den)
    miou = float(np.mean(ious)) if ious else 0.0
    avg_loss = total_loss / max(1, len(loader.dataset))
    pixel_acc = total_correct / max(1, total_pixels)
    return avg_loss, pixel_acc, miou


def parse_fold_list(raw: Sequence[str] | None, default: Sequence[str]) -> List[str]:
    if not raw:
        return list(default)
    if len(raw) == 1 and "," in raw[0]:
        return [x.strip() for x in raw[0].split(",") if x.strip()]
    return list(raw)


def infer_test_fold_n(test_folds: Sequence[str]) -> str:
    if not test_folds:
        return "1"
    for fold_name in test_folds:
        m = re.search(r"fold(\d+)", fold_name.lower())
        if m:
            return m.group(1)
    return "1"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train U-Net on concatenated PASTIS RGB folds.")
    parser.add_argument(
        "--base_dir",
        type=str,
        default=r"C:\Users\marti\Documents\Segmentazione panottica\PASTIS_RGB",
        help="Base directory containing pastis-rgb-fold1..5",
    )
    parser.add_argument("--train_folds", nargs="+", default=["pastis-rgb-fold1", "pastis-rgb-fold2", "pastis-rgb-fold3", "pastis-rgb-fold4"])
    parser.add_argument("--val_folds", nargs="+", default=["pastis-rgb-fold5"])
    parser.add_argument("--test_folds", nargs="+", default=[])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip_norm", type=float, default=1.0, help="Gradient clipping max-norm (0 to disable)")
    parser.add_argument("--use_scheduler", action="store_true", help="Enable ReduceLROnPlateau on the validation loss")
    parser.add_argument("--scheduler_factor", type=float, default=0.5, help="LR reduction factor for the scheduler")
    parser.add_argument("--scheduler_patience", type=int, default=4, help="Scheduler patience (epochs)")
    parser.add_argument("--scheduler_min_lr", type=float, default=1e-6, help="Minimum scheduler LR")
    parser.add_argument("--early_stopping_patience", type=int, default=10, help="Early stopping patience (epochs without improvement)")
    parser.add_argument("--early_stopping_min_delta", type=float, default=1e-4, help="Minimum val loss improvement to reset early stopping")
    parser.add_argument("--val_ratio", type=float, default=0.0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--base_channels", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_every", type=int, default=5, help="Save a checkpoint every N epochs")
    parser.add_argument(
        "--out_dir",
        type=str,
        default=r"C:\Users\marti\Documents\Segmentazione panottica\cloud_detector\Fold_{n}",
    )
    parser.add_argument("--log_file_name", type=str, default="train_output.log", help="Name of the full log file inside out_dir")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    seed_everything(args.seed)

    base_dir = Path(args.base_dir)
    train_folds = parse_fold_list(args.train_folds, ["pastis-rgb-fold1", "pastis-rgb-fold2", "pastis-rgb-fold3", "pastis-rgb-fold4"])
    val_folds = parse_fold_list(args.val_folds, ["pastis-rgb-fold5"])
    test_folds = parse_fold_list(args.test_folds, [])
    test_n = infer_test_fold_n(test_folds)
    out_dir = Path(args.out_dir.replace("{n}", test_n))
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / args.log_file_name

    with tee_stdout_stderr(log_path):
        print(f"[INFO] Full log: {log_path}")
        print(f"[INFO] Timestamp start: {datetime.now().isoformat(timespec='seconds')}")
        print(f"[INFO] Output directory: {out_dir}")

        device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
        print(f"[INFO] Device: {device}")

        overlap = (set(train_folds) & set(val_folds)) | (set(train_folds) & set(test_folds)) | (set(val_folds) & set(test_folds))
        if overlap:
            raise ValueError(f"Train/val/test folds must be disjoint. Overlap: {sorted(overlap)}")

        train_pairs, train_mapping = collect_pairs(base_dir, train_folds)
        val_pairs, _val_mapping = collect_pairs(base_dir, val_folds) if val_folds else ([], [])
        test_pairs, _test_mapping = collect_pairs(base_dir, test_folds) if test_folds else ([], [])
        class_defs = load_class_colors(train_mapping[0])
        class_colors = [c for _, c in class_defs]
        num_classes = len(class_colors)
        print(f"[INFO] Train folds: {train_folds}")
        print(f"[INFO] Val folds: {val_folds}")
        print(f"[INFO] Test folds: {test_folds if test_folds else '[]'}")
        print(f"[INFO] Train samples: {len(train_pairs)} | Val samples: {len(val_pairs)} | Test samples: {len(test_pairs)}")
        print(f"[INFO] Num classes: {num_classes}")
        print(f"[INFO] Classes used: {[name for name, _ in class_defs]}")

        if not val_pairs and args.val_ratio > 0.0:
            train_pairs, val_pairs = split_pairs(train_pairs, args.val_ratio, args.seed)
            print(f"[INFO] Val set created from train with val_ratio={args.val_ratio:.3f}")
            print(f"[INFO] Train samples (split): {len(train_pairs)} | Val samples (split): {len(val_pairs)}")
        if not val_pairs:
            raise RuntimeError("Empty validation set. Specify --val_folds or set --val_ratio > 0.")

        train_ds = PastisRgbDataset(
            train_pairs, image_size=args.image_size, num_classes=num_classes, class_colors=class_colors
        )
        val_ds = PastisRgbDataset(
            val_pairs, image_size=args.image_size, num_classes=num_classes, class_colors=class_colors
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        test_loader = None
        if test_pairs:
            test_ds = PastisRgbDataset(
                test_pairs, image_size=args.image_size, num_classes=num_classes, class_colors=class_colors
            )
            test_loader = DataLoader(
                test_ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=(device.type == "cuda"),
            )

        model = UNet(in_channels=3, num_classes=num_classes, base_channels=args.base_channels).to(device)
        criterion = nn.CrossEntropyLoss(ignore_index=255)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = None
        if args.use_scheduler:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=args.scheduler_factor,
                patience=args.scheduler_patience,
                min_lr=args.scheduler_min_lr,
            )

        best_val_loss = float("inf")
        no_improve_epochs = 0
        history: List[dict] = []

        for epoch in range(1, args.epochs + 1):
            model.train()
            running_loss = 0.0
            for images, masks in train_loader:
                images = images.to(device)
                masks = masks.to(device)

                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = criterion(logits, masks)
                loss.backward()
                if args.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
                optimizer.step()
                running_loss += float(loss.item()) * images.size(0)

            train_loss = running_loss / max(1, len(train_loader.dataset))
            val_loss, val_acc, val_miou = evaluate(model, val_loader, criterion, device, num_classes)

            print(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_acc={val_acc:.4f} | val_mIoU={val_miou:.4f} | "
                f"lr={optimizer.param_groups[0]['lr']:.2e}"
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_mIoU": val_miou,
                }
            )

            last_path = out_dir / "unet_last.pt"
            torch.save({"model_state_dict": model.state_dict(), "args": vars(args), "history": history}, last_path)

            if args.save_every > 0 and (epoch % args.save_every == 0):
                ep_path = out_dir / f"checkpoint_epoch_{epoch:03d}.pt"
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "args": vars(args),
                        "history": history,
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                        "val_mIoU": val_miou,
                    },
                    ep_path,
                )
                print(f"[CKPT] Saved checkpoint epoch {epoch}: {ep_path}")

            if (best_val_loss - val_loss) > args.early_stopping_min_delta:
                best_val_loss = val_loss
                no_improve_epochs = 0
                best_path = out_dir / "model.pth.tar"
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "args": vars(args),
                        "history": history,
                        "best_val_loss": best_val_loss,
                        "best_val_acc": val_acc,
                        "best_val_mIoU": val_miou,
                    },
                    best_path,
                )
                print(f"[BEST] New best (val_loss={best_val_loss:.4f}) saved to: {best_path}")
            else:
                no_improve_epochs += 1

            if scheduler is not None:
                scheduler.step(val_loss)

            if args.early_stopping_patience > 0 and no_improve_epochs >= args.early_stopping_patience:
                print(
                    f"[EARLY STOP] No val_loss improvement for {no_improve_epochs} epochs "
                    f"(best={best_val_loss:.4f}). Stop."
                )
                break

        print(f"[DONE] Training completed. Best val loss: {best_val_loss:.4f}")
        print(f"[DONE] Checkpoints in: {out_dir}")
        if test_loader is not None:
            best_path = out_dir / "model.pth.tar"
            if best_path.exists():
                ckpt = torch.load(best_path, map_location=device)
                model.load_state_dict(ckpt["model_state_dict"])
            test_loss, test_acc, test_miou = evaluate(model, test_loader, criterion, device, num_classes)
            print(
                f"[TEST] loss={test_loss:.4f} | acc={test_acc:.4f} | mIoU={test_miou:.4f} "
                f"(folds={test_folds})"
            )

        print(f"[INFO] Timestamp end: {datetime.now().isoformat(timespec='seconds')}")


if __name__ == "__main__":
    main()
