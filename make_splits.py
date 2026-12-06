"""Create the driver-based and random splits used by every experiment.

Writes splits.csv with two fold columns (5 folds each by default):
  driver_fold - every driver's images fall in exactly one fold (no driver leakage)
  random_fold - images assigned at random, stratified by class

train.py picks a fold k as the test set, fold k+1 as validation, and trains on the rest,
so both split types have the same train/val/test proportions (about 60/20/20). Running
all 5 folds gives mean +/- std, which matters because 26 drivers is a small sample.

Usage:
    python make_splits.py --csv state-farm/driver_imgs_list.csv --img-root data/train_320
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from dataset import split_frames


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="driver_imgs_list.csv from Kaggle")
    ap.add_argument("--out", default="splits.csv")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--img-root", help="optional: check every image exists here (e.g. data/train_320)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)  # columns: subject, classname, img
    df["path"] = df.classname + "/" + df.img
    df["label"] = df.classname.str[1].astype(int)

    # Driver folds: shuffle drivers, deal them round-robin into folds.
    drivers = np.array(sorted(df.subject.unique()))
    np.random.default_rng(args.seed).shuffle(drivers)
    driver_to_fold = {d: i % args.folds for i, d in enumerate(drivers)}
    df["driver_fold"] = df.subject.map(driver_to_fold)

    # Random folds: ignore drivers, stratify by class.
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    df["random_fold"] = -1
    for k, (_, idx) in enumerate(skf.split(df, df.label)):
        df.iloc[idx, df.columns.get_loc("random_fold")] = k

    # --- Sanity checks ---
    folds_per_driver = df.groupby("subject").driver_fold.nunique()
    assert (folds_per_driver == 1).all(), "a driver appears in more than one fold"
    assert (df.random_fold >= 0).all()

    print(f"{len(df)} images, {df.subject.nunique()} drivers, {df.label.nunique()} classes\n")
    for k in range(args.folds):
        subs = sorted(df.loc[df.driver_fold == k, "subject"].unique())
        print(f"driver fold {k}: {len(subs)} drivers, {(df.driver_fold == k).sum()} images  {subs}")

    print("\nClass proportions (%) per driver fold - should be roughly similar:")
    print((pd.crosstab(df.driver_fold, df.label, normalize="index") * 100).round(1).to_string())
    print("\nClass proportions (%) per random fold:")
    print((pd.crosstab(df.random_fold, df.label, normalize="index") * 100).round(1).to_string())

    # Check the train/val/test sets train.py will actually use, for every fold.
    print("\nTrain/val/test sets per fold (test = fold k, val = fold k+1):")
    for split in ("driver", "random"):
        for k in range(args.folds):
            sets = split_frames(df, split, k)  # asserts no image (and, for driver, no driver) is shared
            subj = {name: set(s.subject) for name, s in sets.items()}
            shared = len((subj["train"] | subj["val"]) & subj["test"])
            # Largest gap between a class's share in train and in test, in percentage points.
            dist = pd.DataFrame({n: s.label.value_counts(normalize=True) for n, s in sets.items()}).fillna(0) * 100
            gap = (dist["train"] - dist["test"]).abs().max()
            sizes = "/".join(str(len(sets[n])) for n in ("train", "val", "test"))
            print(f"  {split:6s} fold {k}: train/val/test = {sizes} images, "
                  f"{len(subj['train'])}/{len(subj['val'])}/{len(subj['test'])} drivers, "
                  f"test drivers also seen in train/val: {shared}, max class gap train vs test: {gap:.1f} pts")

    if args.img_root:
        missing = [p for p in df.path if not (Path(args.img_root) / p).is_file()]
        if missing:
            raise SystemExit(f"{len(missing)} images listed in the CSV are missing under {args.img_root}, e.g. {missing[:3]}")
        print(f"\nAll {len(df)} images found under {args.img_root}")

    df[["subject", "classname", "img", "path", "label", "driver_fold", "random_fold"]].to_csv(args.out, index=False)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
