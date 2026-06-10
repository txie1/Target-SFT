# A Unifying Lens on Supervised Fine-Tuning Through Target Distribution Design

[![arXiv](https://img.shields.io/badge/arXiv-2606.11189-b31b1b?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2606.11189)
[![Website](https://img.shields.io/badge/Website-Target--SFT-1f8fd0?style=flat-square&logo=github&logoColor=white)](https://txie1.github.io/Target-SFT/)

SFT is usually studied through its loss function, but each loss implicitly defines a *target distribution* the model is pushed toward. We make this view explicit with the **Q-target framework**, which relaxes imitation and allows alternatives when the label is uncertain. This unifies many SFT variants as implicit choices of target distribution. We further present **Target-SFT** and show that it outperforms across all 10 dataset/model settings evaluated.

<p align="center">
  <img src="docs/img/figs/figure_1.png" alt="Q-target framework: SFT as target distribution design" width="100%">
</p>

<!-- > *Beyond the choice of loss, **SFT is a choice of target distribution.** The target is what the model actually learns.* -->

---

## Table of Contents

- [Initialization](#initialization)
- [Training](#training-one-click)
- [Evaluation](#evaluation)
- [Acknowledgement](#acknowledgement)

```text
Target-SFT/
├── main_verl/
│   ├── trainer/
│   │   ├── Q_target_loss.py
│   │   ├── target_sft_trainer.py
│   │   ├── sft_trainer.py
│   │   ├── cache_teacher_topk.py
│   │   └── config/
│   └── utils/dataset/
├── data/
│   ├── download_data.py
│   ├── data_process_math.py
│   ├── data_process_openr1.py
│   └── data_process_medical.py
├── scripts/                        # (scripts to cache/train/eval)
│   ├── generate_script.py
│   ├── template.py
│   └── numina/ openr1/ medical/
└── evaluations/
    ├── math/
    └── medical/
```

---

## Initialization

The requirements are minimal; you may use your own environment. `main_verl` is an overlay package imported alongside the installed [verl](https://github.com/volcengine/verl). The main dependencies are:

```bash
verl==0.7.0.dev0
torch
vllm
flash_attn
liger-kernel
```

### Datasets

Download the prebuilt train/val parquets for all three tasks (`numina`, `openr1`, `medical`):

```bash
python data/download_data.py
```

Alternatively, prepare each dataset from source (writes its parquet split(s) under `--local_dir`):

```bash
# NuminaMath-CoT-67k
python data/data_process_math.py --local_dir ./data/numina \
    --train_file /path/to/NuminaMath-CoT.parquet

# OpenR1-Math-15k
python data/data_process_openr1.py --local_dir ./data/openr1

# m23k
python data/data_process_medical.py --local_dir ./data/medical
```

`numina` processes a raw NuminaMath-CoT parquet you supply via `--train_file`; `openr1` and `medical` pull their datasets from the Hugging Face Hub automatically.

---

## Training (One-Click)

`scripts/generate_script.py` writes a **one-click script** for a `(task, model, objective)` triple, saved to `scripts/<task>/<model>/<objective>.sh`. Running it executes the whole pipeline in order:

1. **Cache teacher logits** (only for `distill` / `target_sft`, if not already cached).
2. **Train** the model.
3. **Evaluate** the resulting checkpoint.

```bash
# tasks: numina | openr1 | medical    
# objectives: sft | sft_p | distill | target_sft

# (examples):
# TARGET-SFT on NuminaMath, with Qwen2.5-Math-1.5B
python scripts/generate_script.py \
    --task numina \
    --model qwen2.5-math-1.5b \
    --objective target_sft

# TARGET-SFT on OpenR1, with custom teacher-guided eta; run immediately
python scripts/generate_script.py \
    --task openr1 \
    --model qwen2.5-math-1.5b \
    --objective target_sft \
    --eta 0.2 \
    --run

# p-loss on m23k, using 4 GPUs
python scripts/generate_script.py \
    --task medical \
    --model qwen3-1.7b-base \
    --objective sft_p \
    --nproc 4
```

Then run the generated script (unless you passed `--run`):

```bash
sh scripts/numina/qwen2.5-math-1.5b/target_sft.sh
```

**Student-Teacher Pairs:**


| Student (`--model`)                     | Teacher                         |
| --------------------------------------- | ------------------------------- |
| `qwen2.5-math-1.5b` / `qwen2.5-math-7b` | Qwen2.5-Math-{1.5B,7B}-Instruct |
| `qwen3-1.7b-base`                       | Qwen3-4B-Instruct-2507          |
| `qwen2.5-1.5b` / `qwen2.5-7b`           | Qwen2.5-{1.5B,7B}-Instruct      |
| `llama3.2-3b` / `llama3.1-8b`           | Llama-3.{2-3B,1-8B}-Instruct    |


**Adding a new model:** add a `save_name -> (student, teacher)` entry to `MODELS` in [scripts/template.py](scripts/template.py), then generate as above (lr, prompt style, and the Qwen3 `enable_thinking` flag are inferred from the names).

---

## Evaluation

Evaluation is the last step of each generated script: it picks the latest checkpoint under `checkpoints/<task>/<experiment>/global_step_`*, where `<experiment>` is `<model>_<objective>` .

- **Metric** is Average@16 (mean over 16 sampled generations per prompt).
- **Results** are written to `results/<task>/<experiment>/`.
- **Pipelines** live in `evaluations/math/` (Minerva Math, OlympiadBench, AIME24, AMC23, Math500) and `evaluations/medical/` (the m1 medical benchmark suite).

---

## Acknowledgement

The implementation of this repository is built upon [veRL](https://github.com/volcengine/verl), [DFT](https://github.com/yongliang-wu/DFT), and [Beyond-Log-Likelihood](https://github.com/GaotangLi/Beyond-Log-Likelihood). We sincerely appreciate the efforts of these teams for their contributions to open-source research and development.

---

## Citation

```bibtex
@misc{targetsft2026,
  title  = {A Unifying Lens on Supervised Fine-Tuning Through Target Distribution Design},
  author = {Xie, Tong and Ban, Yuanhao and Hong, Yunqi and An, Sohyun and Chen, Yihang and Hsieh, Cho-Jui},
  year   = {2026},
  eprint = {2606.11189},
  url    = {https://arxiv.org/abs/2606.11189}
}
```

