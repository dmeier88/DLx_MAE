"""
data.py - loading of preprocessed .npy volumes + MONAI transforms for MAE pretraining
and (later) UNETR segmentation.

Expected splits.json (paths relative to --data-root; one file per channel is fine):
{
  "train": [{"image": ["sub001_flair.npy", "sub001_t1.npy"], "label": "sub001_mask.npy"}, ...],
  "val":   [...],
  "test":  [...],
  "unlabeled": [{"image": [...]}, ...]        # optional, extra scans for MAE only
}
Each .npy is (D, H, W) (one channel) or (C, D, H, W). Here: 164 x 164 x 148,
already preprocessed (skull-stripped, bias-corrected, co-registered, intensity-normalised).
"""
import json
import os

import numpy as np
from monai.data import CacheDataset, DataLoader
from monai.transforms import (
    CenterSpatialCropd,
    Compose,
    EnsureTyped,
    MapTransform,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandSpatialCropSamplesd,
)


# ---- loading -----------------------------------------------------------------------
class LoadNpyd(MapTransform):
    """Load one or several .npy files per key and stack them as channels -> (C, D, H, W)."""

    def __init__(self, keys, dtype=np.float32, allow_missing_keys=False):
        super().__init__(keys, allow_missing_keys)
        self.dtype = dtype

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            paths = d[key] if isinstance(d[key], (list, tuple)) else [d[key]]
            arrs = []
            for p in paths:
                a = np.load(p)
                if a.ndim == 3:
                    a = a[None]
                elif a.ndim != 4:
                    raise ValueError(f"{p}: expected 3D or 4D array, got shape {a.shape}")
                arrs.append(a.astype(self.dtype, copy=False))
            d[key] = np.concatenate(arrs, axis=0)
        return d


def load_split(splits_json: str, data_root: str, *names: str) -> list[dict]:
    """Return the file dicts of one or more split names, with absolute paths."""
    with open(splits_json) as f:
        splits = json.load(f)

    def absolute(v):
        if isinstance(v, (list, tuple)):
            return [os.path.join(data_root, p) for p in v]
        return os.path.join(data_root, v)

    files = []
    for name in names:
        for entry in splits.get(name, []):
            files.append({k: absolute(v) for k, v in entry.items()})
    return files


# ---- MAE transforms -------------------------------------------------------------------
def mae_train_transforms(roi=(96, 96, 96), num_samples=4):
    # Everything before the first random transform is cached by CacheDataset.
    return Compose([
        LoadNpyd(keys="image"),
        RandSpatialCropSamplesd(keys="image", roi_size=roi, num_samples=num_samples,
                                random_size=False),
        RandFlipd(keys="image", prob=0.5, spatial_axis=0),   # check axis 0 is left-right
        EnsureTyped(keys="image", track_meta=False),
    ])


def mae_val_transforms(roi=(96, 96, 96)):
    return Compose([
        LoadNpyd(keys="image"),
        CenterSpatialCropd(keys="image", roi_size=roi),
        EnsureTyped(keys="image", track_meta=False),
    ])


# ---- segmentation transforms (for train_seg.py) -----------------------------------------
def seg_train_transforms(roi=(96, 96, 96), num_samples=4):
    return Compose([
        LoadNpyd(keys=["image", "label"]),
        RandCropByPosNegLabeld(keys=["image", "label"], label_key="label", spatial_size=roi,
                               pos=1, neg=1, num_samples=num_samples,
                               image_key="image", image_threshold=0),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandScaleIntensityd(keys="image", factors=0.1, prob=0.5),
        RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
        EnsureTyped(keys=["image", "label"], track_meta=False),
    ])


def seg_val_transforms():
    # whole volumes; use sliding_window_inference(roi_size=roi) at evaluation
    return Compose([
        LoadNpyd(keys=["image", "label"]),
        EnsureTyped(keys=["image", "label"], track_meta=False),
    ])


# ---- loader -------------------------------------------------------------------------
def make_loader(files, transforms, batch_size, shuffle, cache_rate=1.0, num_workers=4):
    """With *_Samplesd / RandCropByPosNegLabeld, each batch holds batch_size * num_samples
    crops (MONAI's DataLoader flattens the sample lists)."""
    ds = CacheDataset(data=files, transform=transforms, cache_rate=cache_rate,
                      num_workers=num_workers)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=True, persistent_workers=num_workers > 0)
