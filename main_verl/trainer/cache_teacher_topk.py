import os
import hydra
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

from verl.utils.device import get_device_name
from verl.utils.fs import copy_to_local
from verl.utils.distributed import initialize_global_process_group, destroy_global_process_group
from verl.utils import hf_tokenizer
from main_verl.utils.dataset import SFTDataset
from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset


def create_sft_dataset(data_paths, config, tokenizer):
    data_config = config.data
    if data_config.custom_cls.get("path", None):
        from verl.utils.import_utils import load_extern_type
        dataset_cls = load_extern_type(data_config.custom_cls.path, data_config.custom_cls.name)
    elif data_config.get("multiturn", {}).get("enable", False):
        dataset_cls = MultiTurnSFTDataset
    else:
        dataset_cls = SFTDataset
    return dataset_cls(parquet_files=data_paths, tokenizer=tokenizer, config=config)


def save_shard(buf, save_dir, split, shard_id):
    path = os.path.join(save_dir, f"{split}_teacher_cache_{shard_id:05d}.pt")
    torch.save(buf, path)
    return path


@hydra.main(config_path="config", config_name="sft_teacher", version_base=None)
def main(config):
    device_name = get_device_name()
    local_rank, rank, world_size = initialize_global_process_group()
    if device_name == "cuda":
        torch.cuda.set_device(local_rank)
    device = torch.device(device_name, local_rank)

    teacher_path = copy_to_local(src=config.teacher.model_path, verbose=(rank == 0))
    tokenizer_path = copy_to_local(src=config.model.partial_pretrain, verbose=(rank == 0))

    # Student tokenizer builds the sequence so cached top-K aligns position-for-position with student inputs.
    tokenizer = hf_tokenizer(tokenizer_path, trust_remote_code=config.model.trust_remote_code)
    dataset = create_sft_dataset(config.data.train_files, config, tokenizer)

    # When enable_thinking=false (Qwen3-style teacher), inject an empty think block into the teacher input.
    enable_thinking = bool(getattr(config.teacher, "enable_thinking", True))
    teacher_trust = getattr(config.teacher, "trust_remote_code", config.model.trust_remote_code)
    think_ids = None  # token ids spliced between prompt and response (teacher-only)
    if not enable_thinking:
        teacher_tokenizer = hf_tokenizer(teacher_path, trust_remote_code=teacher_trust)
        # Mirrors Qwen3's apply_chat_template(..., enable_thinking=False).
        _think_str = "<think>\n\n</think>\n\n"
        _ids = teacher_tokenizer.encode(_think_str, add_special_tokens=False)
        think_ids = torch.tensor(_ids, dtype=torch.long)
        if rank == 0:
            print(f"[cache] enable_thinking=False — injecting think block {_ids} "
                  f"({teacher_tokenizer.convert_ids_to_tokens(_ids)}) into teacher input only")

    # Each rank processes a disjoint subset by simple striding.
    indices = list(range(rank, len(dataset), world_size))

    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        trust_remote_code=getattr(config.teacher, "trust_remote_code", config.model.trust_remote_code),
    ).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    topk = int(getattr(config.teacher, "topk", 32))
    save_dir = str(getattr(config.teacher, "cache_dir", "./data/teacher_cache"))
    split = str(getattr(config.teacher, "cache_split", "train"))
    shard_size = int(getattr(config.teacher, "cache_shard_size", 256))
    temp = float(getattr(config.teacher, "temp", 1.0))
    logit_bf16 = bool(getattr(config.teacher, "logit_bf16", False))  # set True for long-seq to avoid OOM
    debug_mode = bool(getattr(config.teacher, "debug_mode", False))
    debug_num_samples = int(getattr(config.teacher, "debug_num_samples", 4))

    if debug_mode:
        indices = [i for i in indices if i < debug_num_samples]
        if rank == 0:
            print(f"[DEBUG] Limiting to {len(indices)} indices (max dataset idx < {debug_num_samples})\n")

    os.makedirs(save_dir, exist_ok=True)
    if rank == 0:
        print(f"teacher_path={teacher_path}")
        print(f"num_examples={len(dataset)}")
        print(f"world_size={world_size}, topk={topk}, shard_size={shard_size}")
        print(f"cache_dir={save_dir}\n")

    # (1) Debug: loading
    if rank == 0 and debug_mode and len(dataset) > 0:
        ex0 = dataset[0]
        seq_len = ex0["input_ids"].shape[0]
        nz = ex0["attention_mask"].sum().item()
        preview = tokenizer.decode(ex0["input_ids"][: min(80, seq_len)], skip_special_tokens=False)
        print(f"[DEBUG] (1) Loading: len(dataset)={len(dataset)}, first example keys={list(ex0.keys())}, "
              f"input_ids.shape={ex0['input_ids'].shape}, seq_len={seq_len}, non_padding_tokens={nz}\n")
        print(f"[DEBUG] (1) First 80 tokens decoded: {preview!r}\n")

    buf = []
    shard_id = rank * 1000000  # avoids filename collision across ranks
    first_shard_path = None

    with torch.no_grad():
        for i_loop, idx in enumerate(tqdm(indices, disable=(rank != 0), desc=f"Rank {rank} caching")):
            ex = dataset[idx]

            input_ids_s = ex["input_ids"]           # [T_s], T_s == max_length (student padded)
            attention_mask_s = ex["attention_mask"] # [T_s]
            position_ids_s = ex["position_ids"]     # [T_s]

            T_s = input_ids_s.shape[0]
            V = None  # filled after the first teacher forward

            if enable_thinking:
                # feed the student's padded sequence as-is
                in_ids = input_ids_s.unsqueeze(0).to(device)
                att    = attention_mask_s.unsqueeze(0).to(device)
                pos    = position_ids_s.unsqueeze(0).to(device)

                out = teacher(
                    input_ids=in_ids, attention_mask=att, position_ids=pos, use_cache=False,
                )
                # logit_bf16=True skips the fp32 upcast to halve peak memory on long sequences
                if logit_bf16:
                    aligned = out.logits[0, :-1, :] / temp            # [T_s-1, V], bf16
                else:
                    aligned = out.logits[0, :-1, :].float() / temp    # [T_s-1, V], fp32
                V = aligned.shape[-1]

            else:
                # Splice the think block between the student's prompt and response, then map
                # teacher logits back to the student's index space (cache stays [T_s - 1, K]).
                # Recover prompt_length P and response_length R from the student's loss_mask.
                loss_mask_s = ex["loss_mask"]
                nz = loss_mask_s.nonzero(as_tuple=True)[0]
                if nz.numel() == 0:
                    # degenerate (empty response, should not happen); fall back
                    P = int(attention_mask_s.sum().item())
                    R = 0
                else:
                    P = int(nz[0].item()) + 1                 # first resp-pred pos is P-1
                    PR = int(attention_mask_s.sum().item())   # total non-padding tokens
                    R = max(PR - P, 0)

                prompt_ids_t = input_ids_s[:P]
                resp_ids_t   = input_ids_s[P:P + R]
                teacher_input = torch.cat([prompt_ids_t, think_ids, resp_ids_t], dim=0)
                TH = int(think_ids.shape[0])
                T_t = int(teacher_input.shape[0])  # = P + TH + R

                in_ids = teacher_input.unsqueeze(0).to(device)
                att    = torch.ones((1, T_t), dtype=attention_mask_s.dtype, device=device)
                pos    = torch.arange(T_t, dtype=position_ids_s.dtype, device=device).unsqueeze(0)

                out = teacher(
                    input_ids=in_ids, attention_mask=att, position_ids=pos, use_cache=False,
                )
                if logit_bf16:
                    logits_t = out.logits[0, :-1, :] / temp           # [T_t-1, V]
                else:
                    logits_t = out.logits[0, :-1, :].float() / temp   # [T_t-1, V]
                V = logits_t.shape[-1]

                # Map teacher predictions onto the student's [0 .. T_s-2] index space:
                #   student i=0..P-2          → teacher i=0..P-2              (prompt, unaffected)
                #   student i=P-1..P+R-2      → teacher i=P+TH-1..P+TH+R-2    (response, shifted)
                #   student i=P+R-1..T_s-2    → padding; leave as zero
                aligned = torch.zeros((T_s - 1, V), dtype=logits_t.dtype, device=logits_t.device)
                if P >= 1:
                    aligned[:P - 1] = logits_t[:P - 1]
                if R >= 1:
                    aligned[P - 1:P + R - 1] = logits_t[P + TH - 1:P + TH + R - 1]

                if rank == 0 and debug_mode and i_loop == 0:
                    print(f"[DEBUG] (2b) think-block injection: P={P}, R={R}, TH={TH}, "
                          f"T_s={T_s}, T_t={T_t}\n"
                          f"            teacher first-resp-pred aligned to student idx={P-1}\n")

            # (2) Debug: teacher response (once, first example on rank 0)
            if rank == 0 and debug_mode and i_loop == 0:
                print(f"[DEBUG] (2) Teacher response: aligned_logits.shape={tuple(aligned.shape)}, "
                      f"first-resp max logit={aligned[max(0, aligned.shape[0]-R-1), :].max().item():.4f}\n")

            topv, topi = torch.topk(aligned.unsqueeze(0), k=topk, dim=-1)  # [1, T_s-1, K]
            topv = topv.squeeze(0).to(torch.bfloat16).cpu()  # [T_s-1, K]
            topi = topi.squeeze(0).to(torch.int32).cpu()     # [T_s-1, K]

            # (3) Debug: cached logits (once, first example on rank 0)
            if rank == 0 and debug_mode and i_loop == 0:
                k3 = min(3, topk)
                print(f"[DEBUG] (3) Cached logits: teacher_topk_ids.shape={topi.shape}, "
                      f"teacher_topk_logits.shape={topv.shape}")
                print(f"[DEBUG] (3) First position top-{k3} ids={topi[0, :k3].tolist()}, "
                      f"logits={topv[0, :k3].tolist()}\n")

            item = {
                "dataset_idx": idx,
                "teacher_topk_ids": topi,
                "teacher_topk_logits": topv,
            }
            buf.append(item)

            if len(buf) >= shard_size:
                path = save_shard(buf, save_dir, split, shard_id)
                if first_shard_path is None:
                    first_shard_path = path
                buf = []
                shard_id += 1

    if buf:
        path = save_shard(buf, save_dir, split, shard_id)
        if first_shard_path is None:
            first_shard_path = path

    torch.distributed.barrier()

    # (4) Debug: loading of cache
    if rank == 0 and debug_mode and first_shard_path is not None and os.path.isfile(first_shard_path):
        loaded = torch.load(first_shard_path, weights_only=False)
        n_items = len(loaded)
        if n_items > 0:
            first = loaded[0]
            print(f"\n[DEBUG] (4) Loading of cache: file={first_shard_path}, num_items={n_items}")
            print(f"[DEBUG] (4) First item keys={list(first.keys())}, "
                  f"dataset_idx={first['dataset_idx']}, "
                  f"teacher_topk_ids.shape={first['teacher_topk_ids'].shape}, "
                  f"teacher_topk_logits.shape={first['teacher_topk_logits'].shape}\n")

    # (5) Post-cache inspection: sanity-check template/tokenizer/thinking-mode alignment.
    if rank == 0 and first_shard_path is not None and os.path.isfile(first_shard_path):
        _inspect_cache(
            first_shard_path=first_shard_path,
            tokenizer=tokenizer,
            dataset=dataset,
            teacher_name=os.path.basename(str(config.teacher.model_path)),
            student_name=os.path.basename(str(config.model.partial_pretrain)),
            cache_dir=save_dir,
            split=split,
            topk=topk,
            enable_thinking=enable_thinking,
            think_ids=think_ids.tolist() if think_ids is not None else None,
            n_samples=int(getattr(config.teacher, "inspect_num_samples", 4)),
        )

    if rank == 0:
        print("Done caching teacher top-K logits.")

    destroy_global_process_group()


def _inspect_cache(*, first_shard_path, tokenizer, dataset, teacher_name, student_name,
                   cache_dir, split, topk, enable_thinking, think_ids, n_samples=4):
    """Re-load a few just-cached samples and print an alignment report.

    A low response-position hit rate, or a top-1 in the student's unused-id range,
    signals a template/tokenizer/thinking-mode mismatch (e.g. a Qwen3 thinking
    teacher cached without enable_thinking=false).
    """
    import torch as _t

    # Anything above the student's max known id is an unused softmax slot (undecodable).
    try:
        max_known_id = max(tokenizer.get_vocab().values())
    except Exception:
        max_known_id = tokenizer.vocab_size - 1
    UNUSED_START = max_known_id + 1

    loaded = _t.load(first_shard_path, map_location="cpu", weights_only=False)
    n_items = len(loaded)
    if n_items == 0:
        print("[cache-inspection] shard is empty, skipping.")
        return

    header = (
        "\n" + "=" * 78 + "\n"
        f"[cache-inspection] teacher={teacher_name}  student={student_name}  split={split}\n"
        f"                   cache_dir={cache_dir}\n"
        f"                   enable_thinking={enable_thinking}"
        + (f"  think_ids={think_ids}" if think_ids is not None else "")
        + f"\n                   student_UNUSED_id_range=[{UNUSED_START}, ...)\n"
        + "=" * 78
    )
    print(header)

    overall_resp_hits = 0
    overall_resp_total = 0
    overall_unused_top1 = 0
    overall_first_resp_unused = 0
    n_seen = 0

    def _safe_decode(tid):
        if tid >= UNUSED_START:
            return f"<UNUSED id={tid}>"
        try:
            return repr(tokenizer.decode([int(tid)]))
        except Exception:
            return f"<err id={tid}>"

    n_probe = min(n_samples, n_items)
    for k in range(n_probe):
        item = loaded[k]
        ds_idx = int(item["dataset_idx"])
        topi = item["teacher_topk_ids"]     # [T-1, K]
        topv = item["teacher_topk_logits"]  # [T-1, K]

        try:
            ex = dataset[ds_idx]
        except Exception as e:
            print(f"  ds_idx={ds_idx:>5}: <unable to re-tokenize student sample: {e}>")
            continue

        input_ids_s   = ex["input_ids"]
        loss_mask_s   = ex.get("loss_mask", None)
        attention_s   = ex["attention_mask"]

        if loss_mask_s is None or not bool(loss_mask_s.any()):
            print(f"  ds_idx={ds_idx:>5}: <no response (loss_mask all zero), skipping>")
            continue

        nz = loss_mask_s.nonzero(as_tuple=True)[0]
        P = int(nz[0].item()) + 1
        PR = int(attention_s.sum().item())
        R = max(PR - P, 0)

        resp_pred_start = P - 1
        resp_pred_end   = min(P + R - 1, topi.shape[0])  # exclusive
        if resp_pred_start >= resp_pred_end:
            print(f"  ds_idx={ds_idx:>5}: <empty response window, skipping>")
            continue

        # Response-position top-K hit rate vs student-ground-truth tokens.
        labels = input_ids_s[1:]
        sub_topi = topi[resp_pred_start:resp_pred_end].long()
        sub_lbl  = labels[resp_pred_start:resp_pred_end].long()
        hits = (sub_topi == sub_lbl.unsqueeze(-1)).any(dim=-1)
        hit = int(hits.sum().item())
        tot = int(hits.numel())

        # Top-1 within student's UNUSED id range at response positions.
        top1_resp = sub_topi[:, 0]
        unused_top1 = int((top1_resp >= UNUSED_START).sum().item())

        first_top1 = int(topi[resp_pred_start, 0].item())
        first_top5 = topi[resp_pred_start, :5].tolist()
        first_top5_decoded = [_safe_decode(i) for i in first_top5]
        gt_first = int(labels[resp_pred_start].item())
        gt_in_topk = int((topi[resp_pred_start] == gt_first).any().item())

        if first_top1 >= UNUSED_START:
            overall_first_resp_unused += 1
        overall_resp_hits   += hit
        overall_resp_total  += tot
        overall_unused_top1 += unused_top1
        n_seen += 1

        print(
            f"  ds_idx={ds_idx:>5}  P={P:>5}  R={R:>4}  "
            f"resp-hit={hit}/{tot} ({hit/max(tot,1):.0%})  "
            f"top1-in-UNUSED={unused_top1}/{tot}\n"
            f"    first-resp top1: id={first_top1} {_safe_decode(first_top1)}  "
            f"(gt_id={gt_first} {_safe_decode(gt_first)}, gt_in_topK={gt_in_topk})\n"
            f"    first-resp top5: {first_top5} -> {first_top5_decoded}"
        )

    if n_seen == 0:
        print("[cache-inspection] no samples could be inspected.")
        return

    hit_pct    = overall_resp_hits   / max(overall_resp_total, 1)
    unused_pct = overall_unused_top1 / max(overall_resp_total, 1)

    def _flag(cond, ok="OK", bad="WARN"):
        return ok if cond else bad

    summary = (
        "\nSummary over {n} sampled examples (split={split}):\n"
        "  response-position top-K hit rate:                  {hit:.1%}  [{ht}]  (healthy >=50%)\n"
        "  response-position top-1 falls into student UNUSED: {un:.1%}  [{ut}]  (healthy ==0%)\n"
        "  first-response top-1 == UNUSED (per sample):       {fu}/{n}    [{ft}]  (healthy ==0)\n"
    ).format(
        n=n_seen, split=split,
        hit=hit_pct, ht=_flag(hit_pct >= 0.5),
        un=unused_pct, ut=_flag(unused_pct == 0.0),
        fu=overall_first_resp_unused,
        ft=_flag(overall_first_resp_unused == 0),
    )
    print(summary)

    if hit_pct < 0.5 or unused_pct > 0.0 or overall_first_resp_unused > 0:
        print(
            "***** WARNING: cache looks misaligned. Likely causes:\n"
            "        - Qwen3 thinking teacher without teacher.enable_thinking=false\n"
            "        - chat template / prompt_style mismatch between student and teacher\n"
            "        - tokenizer mismatch (different families)\n"
            "      Training on this cache will push probability mass onto tokens that\n"
            "      do not exist in the student's vocabulary and produce degenerate\n"
            "      outputs (e.g. repeated 'ência' tokens). *****\n"
        )
    print("=" * 78 + "\n")


if __name__ == "__main__":
    main()