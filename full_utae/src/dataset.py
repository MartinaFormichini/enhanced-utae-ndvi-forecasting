import json
import os
from datetime import datetime

import geopandas as gpd
import numpy as np
import pandas as pd
import torch
import torch.utils.data as tdata


# PASTIS Sentinel-2 channel order (10 bands, L2A surface reflectance x 10000):
#   idx: 0   1   2   3   4   5   6   7    8    9
#   band B2  B3  B4  B5  B6  B7  B8  B8A  B11  B12
S2_BANDS = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")
S2_IDX = {b: i for i, b in enumerate(S2_BANDS)}
RED_IDX = S2_IDX["B4"]  # 2
# NIR used for NDVI. The experiments reported in the manuscript used channel 7 (B8A,
# narrow NIR, 20 m resampled to 10 m). Set nir_band="B8" (channel 6) for broad-NIR NDVI.
DEFAULT_NIR_BAND = "B8A"


def compute_ndvi(x, nir_band=DEFAULT_NIR_BAND, eps=1e-6):
    """NDVI from un-normalised PASTIS reflectance. x: (T, C, H, W) -> (T, H, W).

    NDVI is invariant to a common scale factor, so no rescaling of the bands is needed.
    (The previous heuristic divided NIR and Red by 10 *independently* when either
    exceeded 10000 anywhere in the series, which corrupts NDVI whenever only one of
    the two bands triggered it.)
    """
    nir = x[:, S2_IDX[nir_band]]
    red = x[:, RED_IDX]
    ndvi = (nir - red) / (nir + red + eps)
    return torch.clamp(ndvi, -1.0, 1.0)


class PASTIS_Dataset(tdata.Dataset):
    def __init__(
        self,
        folder,
        norm=True,
        target="semantic",
        cache=False,
        mem16=False,
        folds=None,
        reference_date="2018-09-01",
        class_mapping=None,
        mono_date=None,
        sats=["S2"],
        input_steps=4,
        forecast_steps=2,
        forecast_lag_days=7.0,
        ndvi_stress_threshold=0.4,
        training=False,
        apply_augmentation=False,
        nir_band=DEFAULT_NIR_BAND,
    ):
        """
        Pytorch Dataset class to load samples from the PASTIS dataset, for semantic and
        panoptic segmentation.
        The Dataset yields ((data, dates), target) tuples, where:
            - data contains the image time series
            - dates contains the date sequence of the observations expressed in number
              of days since a reference date
            - target is the semantic or instance target
        Args:
            folder (str): Path to the dataset
            norm (bool): If true, images are standardised using pre-computed
                channel-wise means and standard deviations.
            reference_date (str, Format : 'YYYY-MM-DD'): Defines the reference date
                based on which all observation dates are expressed. Along with the image
                time series and the target tensor, this dataloader yields the sequence
                of observation dates (in terms of number of days since the reference
                date). This sequence of dates is used for instance for the positional
                encoding in attention based approaches.
            target (str): 'semantic' or 'instance'. Defines which type of target is
                returned by the dataloader.
                * If 'semantic' the target tensor is a tensor containing the class of
                  each pixel.
                * If 'instance' the target tensor is the concatenation of several
                  signals, necessary to train the Parcel-as-Points module:
                    - the centerness heatmap,
                    - the instance ids,
                    - the voronoi partitioning of the patch with regards to the parcels'
                      centers,
                    - the (height, width) size of each parcel
                    - the semantic label of each parcel
                    - the semantic label of each pixel
            cache (bool): If True, the loaded samples stay in RAM, default False.
            mem16 (bool): Additional argument for cache. If True, the image time
                series tensors are stored in half precision in RAM for efficiency.
                They are cast back to float32 when returned by __getitem__.
            folds (list, optional): List of ints specifying which of the 5 official
                folds to load. By default (when None is specified) all folds are loaded.
            class_mapping (dict, optional): Dictionary to define a mapping between the
                default 18 class nomenclature and another class grouping, optional.
            mono_date (int or str, optional): If provided only one date of the
                available time series is loaded. If argument is an int it defines the
                position of the date that is loaded. If it is a string, it should be
                in format 'YYYY-MM-DD' and the closest available date will be selected.
            sats (list): defines the satellites to use (only Sentinel-2 is available
                in v1.0)
            input_steps (int): Number of input steps for forecasting
            forecast_steps (int): Number of forecast steps
            ndvi_stress_threshold (float): Threshold for NDVI stress
            training (bool): If True, enables data augmentation during training
            apply_augmentation (bool): If True, applies augmentation transformations
        """
        super(PASTIS_Dataset, self).__init__()
        self.folder = folder
        self.norm = norm
        self.reference_date = datetime(*map(int, reference_date.split("-")))
        self.cache = cache
        self.mem16 = mem16
        self.mono_date = None
        if mono_date is not None:
            self.mono_date = (
                datetime(*map(int, mono_date.split("-")))
                if "-" in mono_date
                else int(mono_date)
            )
        self.memory = {}
        self.memory_dates = {}
        self.class_mapping = (
            np.vectorize(lambda x: class_mapping[x])
            if class_mapping is not None
            else class_mapping
        )
        self.target = target
        self.sats = sats
        self.input_steps = input_steps
        self.forecast_steps = forecast_steps
        self.forecast_lag_days = float(forecast_lag_days)
        self.ndvi_stress_threshold = ndvi_stress_threshold
        self.training = training
        self.apply_augmentation = apply_augmentation and training
        if nir_band not in ("B8", "B8A"):
            raise ValueError(f"nir_band must be 'B8' or 'B8A', got {nir_band!r}")
        self.nir_band = nir_band

        # Get metadata
        print("Reading patch metadata . . .")
        self.meta_patch = gpd.read_file(os.path.join(folder, "metadata.geojson"))
        self.meta_patch.index = self.meta_patch["ID_PATCH"].astype(int)
        self.meta_patch.sort_index(inplace=True)

        self.date_tables = {s: None for s in sats}
        self.date_range = np.array(range(-200, 600))
        for s in sats:
            dates = self.meta_patch["dates-{}".format(s)]
            date_table = pd.DataFrame(
                index=self.meta_patch.index, columns=self.date_range, dtype=int
            )
            for pid, date_seq in dates.items():
                if type(date_seq) == str:
                    date_seq = json.loads(date_seq)
                d = pd.DataFrame().from_dict(date_seq, orient="index")
                d = d[0].apply(
                    lambda x: (
                        datetime(int(str(x)[:4]), int(str(x)[4:6]), int(str(x)[6:]))
                        - self.reference_date
                    ).days
                )
                date_table.loc[pid, d.values] = 1
            date_table = date_table.fillna(0)
            self.date_tables[s] = {
                index: np.array(list(d.values()))
                for index, d in date_table.to_dict(orient="index").items()
            }

        print("Done.")

        # Select Fold samples
        if folds is not None:
            self.meta_patch = pd.concat(
                [self.meta_patch[self.meta_patch["Fold"] == f] for f in folds]
            )

        self.len = self.meta_patch.shape[0]
        self.id_patches = self.meta_patch.index

        # Get normalisation values
        if norm:
            self.norm = {}
            for s in self.sats:
                with open(
                    os.path.join(folder, "NORM_{}_patch.json".format(s)), "r"
                ) as file:
                    normvals = json.loads(file.read())
                selected_folds = folds if folds is not None else range(1, 6)
                means = [normvals["Fold_{}".format(f)]["mean"] for f in selected_folds]
                stds = [normvals["Fold_{}".format(f)]["std"] for f in selected_folds]
                self.norm[s] = np.stack(means).mean(axis=0), np.stack(stds).mean(axis=0)
                self.norm[s] = (
                    torch.from_numpy(self.norm[s][0]).float(),
                    torch.from_numpy(self.norm[s][1]).float(),
                )
        else:
            self.norm = None
        print("Dataset ready.")

        # Quick check for forecasting
        if self.target == "forecasting":
            min_length = min([len(self.get_dates(pid, self.sats[0])) for pid in self.id_patches])
            if min_length < self.input_steps + self.forecast_steps:
                print(f"⚠️  WARNING: minimum series length ({min_length}) < required ({self.input_steps + self.forecast_steps})")
            else:
                print(f"✅ Time series OK: min={min_length}, required={self.input_steps + self.forecast_steps}")
            print(f"[INFO] Forecast lag calendario: {self.forecast_lag_days:g} days")

    def __len__(self):
        return self.len

    def get_dates(self, id_patch, sat):
        return self.date_range[np.where(self.date_tables[sat][id_patch] == 1)[0]]

    def augment_spatial(self, x, h_flip=None, v_flip=None, rot_k=None):
        """Improved spatial augmentation: conservative horizontal flip ONLY
        For georeferenced satellite data, we avoid rotations and vertical flips.
        We keep only transformations that preserve geographic consistency.
        """
        # x: (T, C, H, W) o (T, H, W)
        if not self.apply_augmentation:
            return x
        
        # Horizontal flip only (25% probability, very conservative)
        # Avoid vertical flips and rotations for geographic data
        if h_flip is None:
            h_flip = torch.rand(1) > 0.75  # 25% probability (very conservative)
        if h_flip:
            x = torch.flip(x, dims=[-1])
        
        # Vertical flip and rotations DISABLED for georeferenced data
        # They have no physical meaning and may distort the geography
        
        return x
    
    def augment_spectral(self, x):
        """Improved spectral augmentation: realistic atmospheric variation
        Instead of random noise, we simulate realistic atmospheric variations
        that can occur in real satellite data.
        """
        # x: (T, C, H, W)
        if not self.apply_augmentation:
            return x
        
        # Probability of applying spectral augmentation: 15% (very conservative)
        if torch.rand(1) > 0.85:
            return x  # Most of the time, apply nothing
        
        # 1. Per-channel brightness variation (simulates atmospheric conditions)
        # At most 10% variation, very conservative
        if torch.rand(1) > 0.5:  # 50% probability of applying
            brightness_factor = 1.0 + (torch.rand(1).item() - 0.5) * 0.1  # ±5%
            x = x * brightness_factor
        
        # 2. Slight per-band variation (simulates illumination conditions)
        # Apply different variations to optical vs. other bands
        # Visible bands (0-6) may have slightly different variations
        if torch.rand(1) > 0.6:  # 40% probability
            for c in range(min(x.shape[1], 7)):  # Only for the first 7 (optical) bands
                if torch.rand(1) > 0.7:  # 30% probability for each band
                    band_factor = 1.0 + (torch.rand(1).item() - 0.5) * 0.05  # ±2.5%
                    x[:, c] = x[:, c] * band_factor
        
        # Final CLAMP to avoid out-of-range values
        x = torch.clamp(x, -3.0, 3.0)  # Conservative range for normalised data
        
        return x
    
    def augment_temporal(self, x):
        """Improved temporal augmentation: conservative temporal dropout
        Instead of a shift that breaks the alignment, we use temporal dropout
        which masks some timesteps to improve robustness.
        """
        # x: (T, ...)
        if not self.apply_augmentation:
            return x
        
        # Temporal dropout: randomly mask some time steps (15% probability)
        if torch.rand(1) > 0.85:
            return x  # Most of the time, apply nothing
        
        # Randomly mask up to 10% of the time steps
        T = x.shape[0]
        if T > 1:
            n_drop = max(1, int(T * 0.1))  # At most 10% of the time steps
            drop_indices = torch.randperm(T)[:n_drop]
            # Interpolate masked values from neighbours instead of zeroing them
            # This keeps more information than plain dropout
            for idx in drop_indices:
                if idx > 0 and idx < T - 1:
                    # Interpolate from the previous and next timestep
                    x[idx] = 0.5 * x[idx-1] + 0.5 * x[idx+1]
                elif idx == 0 and T > 1:
                    x[idx] = x[idx+1]  # Use the next one
                elif idx == T - 1 and T > 1:
                    x[idx] = x[idx-1]  # Use the previous one
        
        return x
    
    def augment_ndvi_data(self, ndvi_data):
        """Augmentation for the NDVI target: DISABLED"""
        # IMPORTANT: the target is NOT augmented!
        # Adding noise to the target confuses model learning
        # The model must learn to predict the real target, not a noisy version of it
        return ndvi_data  # No augmentation on the target
    
    def improved_ndvi_normalization(self, ndvi_data):
        """Improved NDVI normalisation (unchanged unless needed)"""
        # Keep the existing normalisation, final clamp only
        return torch.clamp(ndvi_data, -1, 1)

    def _interp_ndvi_at_offset(self, ndvi_series, dates, query_offset):
        """
        Linearly interpolate NDVI at date query_offset using the two adjacent acquisitions.
        ndvi_series: (T, H, W), dates: (T,)
        """
        idx_right = int(np.searchsorted(dates, query_offset, side="left"))
        if idx_right <= 0:
            return ndvi_series[0]
        if idx_right >= len(dates):
            return ndvi_series[-1]
        idx_left = idx_right - 1
        d0 = float(dates[idx_left])
        d1 = float(dates[idx_right])
        if abs(d1 - d0) < 1e-8:
            return ndvi_series[idx_left]
        alpha = float((query_offset - d0) / (d1 - d0))
        return (1.0 - alpha) * ndvi_series[idx_left] + alpha * ndvi_series[idx_right]

    def _frame_at_nearest_date(self, x, dates, query_offset):
        """Sentinel-2 frame (C,H,W) of the acquisition closest to query_offset (days)."""
        idx = int(np.argmin(np.abs(dates - float(query_offset))))
        return x[idx]
    
    def __getitem__(self, item):
        id_patch = self.id_patches[item]
        # Load the Sentinel-2 time series
        data = {
            satellite: np.load(
                os.path.join(
                    self.folder,
                    "DATA_{}".format(satellite),
                    "{}_{}.npy".format(satellite, id_patch),
                )
            ).astype(np.float32)
            for satellite in self.sats
        }
        data = {s: torch.from_numpy(a) for s, a in data.items()}
        x = data[self.sats[0]]  # (T, C, H, W)
        T = x.shape[0]
        # NDVI from raw (un-normalised) reflectance, BEFORE the z-score applied to x_in below.
        # Channel 2 = B4 (Red); channel 7 = B8A (default) or channel 6 = B8.
        ndvi_series = compute_ndvi(x, nir_band=self.nir_band)  # (T, H, W)
        dates = self.get_dates(id_patch, self.sats[0]).astype(np.float32)
        if T < self.input_steps:
            raise ValueError(f"Patch {id_patch} too short for input_steps={self.input_steps}")

        max_target_offset = float(dates[-1])
        valid_t0 = []
        for start in range(0, T - self.input_steps + 1):
            last_in_idx = start + self.input_steps - 1
            last_in_off = float(dates[last_in_idx])
            end_query = last_in_off + self.forecast_steps * self.forecast_lag_days
            if end_query <= max_target_offset + 1e-6:
                valid_t0.append(start)
        if not valid_t0:
            raise ValueError(
                f"Patch {id_patch} has no valid forecasting window with lag={self.forecast_lag_days:g} days"
            )

        t0 = int(np.random.choice(valid_t0))
        x_in = x[t0:t0 + self.input_steps]  # (input_steps, C, H, W)
        last_input_idx = t0 + self.input_steps - 1
        last_input_offset = float(dates[last_input_idx])
        query_offsets = [
            last_input_offset + (step + 1) * self.forecast_lag_days
            for step in range(self.forecast_steps)
        ]
        ndvi_target = torch.stack(
            [self._interp_ndvi_at_offset(ndvi_series, dates, q) for q in query_offsets],
            dim=0,
        )  # (forecast_steps, H, W)

        # Raw (non-normalised) S2 frames at the date closest to each NDVI target:
        # used by the cloud detector to build one mask per forecast time step.
        s2_target_steps = torch.stack(
            [self._frame_at_nearest_date(x, dates, q) for q in query_offsets],
            dim=0,
        )  # (forecast_steps, C, H, W)

        # Apply channel-wise normalisation to the model inputs.
        # NOTE: the NDVI target stays in physical scale and must not be normalised here.
        if self.norm is not None:
            sat = self.sats[0]
            mean, std = self.norm[sat]
            x_in = (x_in - mean[None, :, None, None]) / (std[None, :, None, None] + 1e-6)
        
        # APPLY IMPROVED AUGMENTATION TO THE INPUTS in training mode
        # Conservative, realistic augmentation for georeferenced satellite data
        if self.apply_augmentation:
            # Generate the spatial transformation parameters only once
            # so that the same transformations are applied to input and target
            h_flip = torch.rand(1) > 0.75  # 25% probability (very conservative)
            
            # 1. Spatial augmentation: horizontal flip ONLY (same for input and target)
            # Keeps geometric consistency between input and NDVI target
            x_in = self.augment_spatial(x_in, h_flip=h_flip)
            ndvi_target = self.augment_spatial(ndvi_target, h_flip=h_flip)
            s2_target_steps = self.augment_spatial(s2_target_steps, h_flip=h_flip)
            
            # 2. Spectral augmentation: realistic atmospheric variations
            # Input only, NOT target (the NDVI target is already computed)
            x_in = self.augment_spectral(x_in)
            
            # 3. Temporal augmentation: conservative temporal dropout
            # Input only, keeps temporal alignment with the target
            x_in = self.augment_temporal(x_in)
            
            # NOTE: the NDVI target is NOT augmented directly
            # The target is only spatially augmented, for consistency
        
        # IMPORTANT:
        # The NDVI target is already on the physical scale [-1, 1]. We avoid any
        # per-patch normalisation is avoided, since it alters the distribution across samples
        # and makes the stress threshold (ndvi_stress_threshold) inconsistent.
        ndvi_target = torch.clamp(ndvi_target, -1.0, 1.0)
        
        # Use reshape instead of view to handle non-contiguous tensors after augmentation
        ndvi_mean_target = ndvi_target.reshape(self.forecast_steps, -1).mean(dim=1, keepdim=True)  # (forecast_steps, 1)

        # Ternary stress from mean NDVI:
        # 0 = healthy  (NDVI >= 0.4)
        # 1 = warning  (0.1 <= NDVI < 0.4)
        # 2 = critical (NDVI < 0.1)
        stress_target = torch.zeros_like(ndvi_mean_target, dtype=torch.long)
        stress_target[(ndvi_mean_target >= 0.1) & (ndvi_mean_target < 0.4)] = 1
        stress_target[ndvi_mean_target < 0.1] = 2
        
        # Input and target dates (target at a calendar lag, not the "next index")
        dates_in = torch.from_numpy(dates[t0:t0 + self.input_steps])
        dates_target = torch.tensor(query_offsets, dtype=dates_in.dtype)
        
        return (x_in, dates_in), {
            "ndvi_target": ndvi_target,
            "ndvi_mean_target": ndvi_mean_target,
            "stress_target": stress_target,
            "dates_target": dates_target,
            "s2_target_steps": s2_target_steps,
        }

    def check_temporal_length(self):
        """Check the time-series length for forecasting"""
        min_lengths = []
        valid_patches = []
        
        print("=== TIME-SERIES LENGTH CHECK ===")
        for patch_id in self.id_patches:
            dates = self.get_dates(patch_id, self.sats[0])
            min_lengths.append(len(dates))
            
            if len(dates) >= self.input_steps + self.forecast_steps:
                valid_patches.append(patch_id)
        
        min_length = min(min_lengths)
        avg_length = np.mean(min_lengths)
        required_length = self.input_steps + self.forecast_steps
        
        print(f"Minimum time-series length: {min_length}")
        print(f"Mean time-series length: {avg_length:.1f}")
        print(f"Length required for forecasting: {required_length}")
        print(f"Total patches: {len(self.id_patches)}")
        print(f"Valid patches for forecasting: {len(valid_patches)}")
        print(f"Patches too short: {len(self.id_patches) - len(valid_patches)}")
        
        if min_length < required_length:
            print(f"⚠️  WARNING: some patches are too short for forecasting!")
            print(f"   Patches with series < {required_length}: {len(self.id_patches) - len(valid_patches)}")
        
        return valid_patches


def prepare_dates(date_dict, reference_date):
    d = pd.DataFrame().from_dict(date_dict, orient="index")
    d = d[0].apply(
        lambda x: (
            datetime(int(str(x)[:4]), int(str(x)[4:6]), int(str(x)[6:]))
            - reference_date
        ).days
    )
    return d.values


def compute_norm_vals(folder, sat):
    norm_vals = {}
    for fold in range(1, 6):
        dt = PASTIS_Dataset(folder=folder, norm=False, folds=[fold], sats=[sat])
        means = []
        stds = []
        for i, b in enumerate(dt):
            print("{}/{}".format(i, len(dt)), end="\r")
            data = b[0][0][sat]  # T x C x H x W
            data = data.permute(1, 0, 2, 3).contiguous()  # C x B x T x H x W
            means.append(data.view(data.shape[0], -1).mean(dim=-1).numpy())
            stds.append(data.view(data.shape[0], -1).std(dim=-1).numpy())

        mean = np.stack(means).mean(axis=0).astype(float)
        std = np.stack(stds).mean(axis=0).astype(float)

        norm_vals["Fold_{}".format(fold)] = dict(mean=list(mean), std=list(std))

    with open(os.path.join(folder, "NORM_{}_patch.json".format(sat)), "w") as file:
        file.write(json.dumps(norm_vals, indent=4))
