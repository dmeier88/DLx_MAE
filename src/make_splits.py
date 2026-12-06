"""
make_splits.py - build splits.json (train / val / test + nested train subsets).

Assumes files named <subject>_<channel>.npy and <subject>_<label>.npy in --data-root, e.g.
  sub001_flair.npy, sub001_t1.npy, sub001_mask.npy

Examples:
  # random, stratified by lesion load, nested subsets 10/50 plus full train set
  python make_splits.py --data-root /data/ms_npy --channels flair t1 --ratios 0.72 0.08 0.20 \
      --stratify lesion --subsets 10 50 --seed 42 --out splits.json
  # sequential (sorted subject order, no shuffling)
  python make_splits.py --data-root /data/ms_npy --channels flair --mode sequential --out splits.json

Several scans of one patient (e.g. sessions): --group-regex "^(sub\\d+)" keeps them in the same split.
Output keys: train, val, test, train_n10, train_n50, ...  (usable with data.load_split)
"""
import argparse
import glob
import json
import os
import random
import re
from collections import defaultdict
import Plib_fileIO
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--channels", nargs="+", default=["flair"])
    p.add_argument("--label", default="mask")
    p.add_argument("--ratios", nargs=3, type=float, default=[0.72, 0.08, 0.20],
                   metavar=("TRAIN", "VAL", "TEST"))
    p.add_argument("--mode", choices=["random", "sequential"], default="random")
    p.add_argument("--stratify", choices=["none", "lesion"], default="lesion",
                   help="lesion: balance lesion-volume quartiles across splits (random mode)")
    p.add_argument("--subsets", nargs="*", type=int, default=[10, 50])
    p.add_argument("--group-regex", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="splits.json")
    p.add_argument("--inventory", default="")

    return p.parse_args()


def main():
    a = parse_args()
    assert abs(sum(a.ratios) - 1) < 1e-6, "ratios must sum to 1"
    rng = random.Random(a.seed)
    if a.inventory:
        # ---  build json inventory file with all cases and respective lesion load
        aT1 = glob.glob(os.path.join(a.data_root, '*T1_r.nii*'))
        aFL = glob.glob(os.path.join(a.data_root, '*FL.nii*'))
        aSEG = glob.glob(os.path.join(a.data_root, '*FL_SEG_r.nii*'))
        print ("cases: ", len(aT1), len(aFL), len(aSEG))
        aInv = []
        for t1,fl,seg in zip(aT1, aFL, aSEG):
            SS = Plib_fileIO.readNifti(seg)
            data =  np.asanyarray(SS.dataobj)
            aInv.append((t1,fl,seg,np.count_nonzero(data)))

    # ---- discover subjects with all channels + label -------------------------------------
    suffix = f"_{a.channels[0]}.npy"
    subjects = sorted(os.path.basename(f)[:-len(suffix)]
                      for f in glob.glob(os.path.join(a.data_root, f"*{suffix}")))
    complete = []
    for s in subjects:
        needed = [f"{s}_{c}.npy" for c in a.channels] + [f"{s}_{a.label}.npy"]
        missing = [n for n in needed if not os.path.exists(os.path.join(a.data_root, n))]
        if missing:
            print(f"skipping {s}: missing {missing}")
        else:
            complete.append(s)
    print(f"{len(complete)} complete subjects")

    # ---- group scans of the same patient ---------------------------------------------------
    groups = defaultdict(list)
    for s in complete:
        g = re.match(a.group_regex, s).group(1) if a.group_regex else s
        groups[g].append(s)
    group_ids = sorted(groups)

    # ---- assign groups to train / val / test -----------------------------------------------
    def split_list(ids):
        n = len(ids)
        n_test = round(a.ratios[2] * n)
        n_val = round(a.ratios[1] * n)
        return ids[:n - n_val - n_test], ids[n - n_val - n_test:n - n_test], ids[n - n_test:]

    if a.mode == "sequential":
        tr, va, te = split_list(group_ids)
    elif a.stratify == "lesion":
        # total lesion volume per group -> quartile strata, split each stratum by the ratios
        vol = {g: sum(int(np.load(os.path.join(a.data_root, f"{s}_{a.label}.npy")).astype(bool).sum())
                      for s in groups[g]) for g in group_ids}
        edges = np.quantile(list(vol.values()), [0.25, 0.5, 0.75])
        strata = defaultdict(list)
        for g in group_ids:
            strata[int(np.searchsorted(edges, vol[g], side="right"))].append(g)
        tr, va, te = [], [], []
        for k in sorted(strata):
            ids = strata[k][:]
            rng.shuffle(ids)
            t, v, e = split_list(ids)
            tr += t
            va += v
            te += e
    else:
        ids = group_ids[:]
        rng.shuffle(ids)
        tr, va, te = split_list(ids)

    # ---- nested subsets: one fixed shuffle of train, prefixes -> 10 ⊂ 50 ⊂ ... ---------------
    tr_order = tr[:]
    if a.mode == "random":
        rng.shuffle(tr_order)

    def entries(gids):
        return [{"image": [f"{s}_{c}.npy" for c in a.channels], "label": f"{s}_{a.label}.npy",
                 "subject": s}
                for g in gids for s in groups[g]]

    splits = {"train": entries(tr_order), "val": entries(va), "test": entries(te),
              "meta": {"seed": a.seed, "mode": a.mode, "stratify": a.stratify,
                       "ratios": a.ratios, "channels": a.channels}}
    for n in sorted(a.subsets):
        if n > len(tr_order):
            print(f"subset {n} > train size {len(tr_order)}, skipped")
            continue
        splits[f"train_n{n}"] = entries(tr_order[:n])

    with open(a.out, "w") as f:
        json.dump(splits, f, indent=1)
    print({k: len(v) for k, v in splits.items() if k != "meta"}, "->", a.out)


if __name__ == "__main__":
    main()
