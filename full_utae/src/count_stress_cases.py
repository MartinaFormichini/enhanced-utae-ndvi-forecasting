import os
import sys
import torch
import torch.utils.data as data
import numpy as np
import argparse

# Add the path to import the modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.dataset import PASTIS_Dataset
from src.utils import pad_collate

def count_stress_cases(dataset_folder, fold=1, input_steps=4, forecast_steps=2, ndvi_stress_threshold=0.4):
    """
    Count the stress cases in the test dataset
    """
    print("=== STRESS CASE COUNT ===")
    
    # Load dataset
    dt_test = PASTIS_Dataset(
        folder=dataset_folder,
        norm=True,
        reference_date="2018-09-01",
        input_steps=input_steps,
        forecast_steps=forecast_steps,
        ndvi_stress_threshold=ndvi_stress_threshold,
        target="forecasting",
        folds=[fold]
    )
    
    print(f"Dataset loaded: {len(dt_test)} samples")
    
    test_loader = data.DataLoader(
        dt_test,
        batch_size=1,
        shuffle=False,
        collate_fn=pad_collate,
        num_workers=0,
    )
    
    # Counters
    total_samples = 0
    stress_samples = 0
    all_ndvi_means = []
    
    print("Analysing samples...")
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            (x, dates), targets = batch
            stress_target = targets['stress_target']
            ndvi_target = targets['ndvi_target']
            
            # Count stress cases
            stress_binary = (stress_target > 0.5).float()
            stress_samples += stress_binary.sum().item()
            total_samples += stress_target.numel()
            
            # NDVI analysis
            ndvi_mean = ndvi_target.mean()
            all_ndvi_means.append(ndvi_mean.item())
            
            if batch_idx < 10:  # First 10 batches for debugging
                print(f"Batch {batch_idx+1}:")
                print(f"  - NDVI mean: {ndvi_mean:.4f}")
                print(f"  - Stress target: {stress_target}")
                print(f"  - Stress binary: {stress_binary}")
    
    # Statistics
    all_ndvi_means = np.array(all_ndvi_means)
    
    print(f"\n=== RESULTS ===")
    print(f"Total samples: {total_samples}")
    print(f"Stress cases: {stress_samples}")
    print(f"Stress percentage: {stress_samples/total_samples*100:.2f}%")
    
    print(f"\n=== MEAN NDVI DISTRIBUTION ===")
    print(f"Min: {all_ndvi_means.min():.4f}")
    print(f"Max: {all_ndvi_means.max():.4f}")
    print(f"Mean: {all_ndvi_means.mean():.4f}")
    print(f"Std: {all_ndvi_means.std():.4f}")
    
    # Test different thresholds
    print(f"\n=== TESTING DIFFERENT THRESHOLDS ===")
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    for threshold in thresholds:
        stress_count = (all_ndvi_means < threshold).sum()
        stress_percent = stress_count / len(all_ndvi_means) * 100
        print(f"NDVI threshold < {threshold:.1f}: {stress_count} cases ({stress_percent:.1f}%)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_folder", required=True, help="Path to the PASTIS dataset")
    parser.add_argument("--fold", default=1, type=int, help="Fold to analyse")
    parser.add_argument("--input_steps", default=4, type=int, help="Number of input steps")
    parser.add_argument("--forecast_steps", default=2, type=int, help="Number of forecast steps")
    parser.add_argument("--ndvi_stress_threshold", default=0.4, type=float, help="NDVI threshold for stress")
    
    args = parser.parse_args()
    
    count_stress_cases(
        dataset_folder=args.dataset_folder,
        fold=args.fold,
        input_steps=args.input_steps,
        forecast_steps=args.forecast_steps,
        ndvi_stress_threshold=args.ndvi_stress_threshold
    )
