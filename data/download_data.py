"""One-command download of the prebuilt SFT datasets (train + val parquets).

Each dataset is saved under data/<name>/, ready for the trainers. See
data/data_process_*.py to (re)build any of them from source instead.
"""
from pathlib import Path

from datasets import load_dataset


def save_dataset(repo, out_dir, train_split="train", val_split=None, val_from_train=None):
    """Save the train (+ optional val) split of a HF dataset as parquet under out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train = load_dataset(repo, split=train_split)
    train.to_parquet(out / "train.parquet")
    print(f"{repo}[{train_split}] -> {out / 'train.parquet'} ({len(train)} rows)")

    if val_split is not None:
        val = load_dataset(repo, split=val_split)
    elif val_from_train is not None:
        val = load_dataset(repo, split=train_split).select(range(val_from_train))
    else:
        return
    val.to_parquet(out / "val.parquet")
    print(f"{repo}[val] -> {out / 'val.parquet'} ({len(val)} rows)")


# Math — NuminaMath-CoT 67k subset
save_dataset("gaotang/numina-cot-subset-67k", "./data/numina", val_from_train=128)

# Math — OpenR1-Math-15k-3072
save_dataset("txie/OpenR1-Math-15k-3072", "./data/openr1", val_split="validation")

# Medical — m23k
save_dataset("gaotang/medical_sft_processed", "./data/medical", val_from_train=128)
