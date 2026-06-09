"""Prepare the OpenR1-Math SFT data as train.parquet / val.parquet (prompt, response).

Default: download the exact length-filtered subset used in the paper, already in
(prompt, response) form — no tokenizer or filtering needed:

    python data/data_process_openr1.py

Re-filter a custom subset from the raw OpenR1 dataset instead (slower):

    python data/data_process_openr1.py \
        --dataset Elliott/Openr1-Math-46k-8192 --local_dir data/openr1-20k-4096 \
        --max_tokens 4096 --n_train 20000 --tokenizer Qwen/Qwen3-4B
"""

import argparse
import os
from typing import Any, Dict

from datasets import Dataset, load_dataset
from tqdm import tqdm


def extract_first_user_prompt(prompt: Any) -> str:
    for m in prompt:
        if m.get("role") == "user":
            return m.get("content", "").strip()
    return ""


def extract_first_assistant_response(target: Any) -> str:
    for m in target:
        if m.get("role") == "assistant":
            return m.get("content", "").strip()
    return ""


def convert(ds: Dataset, keep_empty: bool) -> Dataset:
    """Map raw OpenR1 message lists to flat (prompt, response) columns."""
    def _map(ex: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "prompt": extract_first_user_prompt(ex["prompt"]),
            "response": extract_first_assistant_response(ex["target"]),
        }

    out = ds.map(_map, desc="Converting OpenR1 -> (prompt, response)")
    if not keep_empty:
        out = out.filter(lambda ex: ex["prompt"] != "" and ex["response"] != "",
                         desc="Dropping empty prompt/response")
    keep = [c for c in ("data_source", "prompt", "response") if c in out.column_names]
    return out.select_columns(keep)


def take_first_n_under_max_tokens(ds, start, end, n, tok, max_tokens, desc="filter") -> Dataset:
    """Keep the first n examples in ds[start:end] whose (prompt+response) length <= max_tokens."""
    idx = []
    end = min(end, len(ds))
    for i in tqdm(range(start, end), desc=desc, total=end - start):
        ex = ds[i]
        p = extract_first_user_prompt(ex["prompt"])
        r = extract_first_assistant_response(ex["target"])
        if not p or not r:
            continue
        L = len(tok.encode(p, add_special_tokens=False)) + len(tok.encode(r, add_special_tokens=False))
        if L <= max_tokens:
            idx.append(i)
            if len(idx) >= n:
                break
    if len(idx) < n:
        raise ValueError(f"Only found {len(idx)}/{n} examples <= {max_tokens} tokens in [{start},{end}).")
    return ds.select(idx)


def download_prebuilt(dataset: str, output: str) -> None:
    """Download the pre-filtered (prompt, response) subset and save train/val parquets."""
    ds = load_dataset(dataset)
    train = ds["train"]
    val = ds["validation" if "validation" in ds else "val"]
    os.makedirs(output, exist_ok=True)
    train.to_parquet(os.path.join(output, "train.parquet"))
    val.to_parquet(os.path.join(output, "val.parquet"))
    print(f"Saved train={len(train)} val={len(val)} to {output} (columns: {train.column_names})")


def rebuild_filtered(args) -> None:
    """Re-create a length-filtered subset from the raw OpenR1 dataset."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True, trust_remote_code=True)
    ds = load_dataset(args.dataset, split=args.split).shuffle(seed=args.seed)
    split_idx = 43_000  # train drawn from [0, split_idx), val from [split_idx, end)

    train_raw = take_first_n_under_max_tokens(ds, 0, split_idx, args.n_train, tok, args.max_tokens, "train")
    val_raw = take_first_n_under_max_tokens(ds, split_idx, len(ds), args.n_val, tok, args.max_tokens, "val")
    train_out = convert(train_raw, keep_empty=args.keep_empty)
    val_out = convert(val_raw, keep_empty=args.keep_empty)

    os.makedirs(args.local_dir, exist_ok=True)
    train_out.to_parquet(os.path.join(args.local_dir, "train.parquet"))
    val_out.to_parquet(os.path.join(args.local_dir, "val.parquet"))
    print(f"Saved train={len(train_out)} val={len(val_out)} to {args.local_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="txie/OpenR1-Math-15k-3072",
                    help="Prebuilt (prompt, response) dataset, or a raw OpenR1 dataset with --max_tokens.")
    ap.add_argument("--local_dir", type=str, default="data/openr1")
    ap.add_argument("--split", type=str, default="train", help="Source split for the re-filter path.")
    ap.add_argument("--max_tokens", type=int, default=None,
                    help="If set, re-filter the raw dataset by (prompt+response) token length.")
    ap.add_argument("--tokenizer", type=str, default="Qwen/Qwen2.5-Math-1.5B")
    ap.add_argument("--n_train", type=int, default=15_000)
    ap.add_argument("--n_val", type=int, default=1_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep_empty", action="store_true")
    args = ap.parse_args()

    if args.max_tokens is None:
        download_prebuilt(args.dataset, args.local_dir)
    else:
        rebuild_filtered(args)


if __name__ == "__main__":
    main()
