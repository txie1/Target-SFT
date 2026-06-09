"""Generate a self-contained one-click script (cache + train + eval) for a task.

Each generated script hard-codes its config (model, dataset, objective, hyperparameters);
edit the file directly to tweak a run. Scripts are written to scripts/<task>/<model>/<objective>.sh.

Usage:
    python scripts/generate_script.py --task openr1 --model qwen2.5-math-1.5b --objective target_sft
    python scripts/generate_script.py --task medical --model qwen3-1.7b-base --objective distill --run
"""

import argparse
import subprocess
from pathlib import Path

from template import MODELS, TASKS, OBJECTIVES, ONE_CLICK, EVAL_MATH, EVAL_MEDICAL


def data_args(task_data, student):
    """Return (prompt_key, response_key, dict_key_lines) for the task.

    dict_key_lines is a list of extra `data.*` overrides (one per line); empty for openr1.
    """
    if task_data == "openr1":
        return "prompt", "response", []
    if task_data == "numina":
        return "extra_info", "extra_info", [
            "data.prompt_dict_keys=['question']",
            "data.response_dict_keys=['answer']",
        ]
    fam = "llama" if "llama" in student.lower() else "qwen"   # medical
    return "extra_info", "extra_info", [
        f"data.prompt_dict_keys=['{fam}_prompt']",
        f"data.response_dict_keys=['{fam}_reponse_no_thinking']",
        "data.use_original_prompt=True",
    ]


def block(lines, indent):
    """Join hydra args one-per-line, each indented and backslash-continued (trailing newline)."""
    pad = " " * indent
    return "".join(f"{pad}{a} \\\n" for a in lines)


def obj_block(obj_tmpl, eta):
    """Objective overrides one-per-line; last line has no trailing backslash."""
    args = obj_tmpl.format(eta=eta).split()
    return " \\\n".join(f"    {a}" for a in args)


def build(args):
    student, teacher = MODELS[args.model]
    task = TASKS[args.task]
    obj_tmpl, needs_teacher = OBJECTIVES[args.objective]
    prompt_key, response_key, dict_lines = data_args(task["data"], student)

    is_llama = "llama" in args.model.lower()
    lr = "2e-5" if is_llama else "5e-5"
    enable_thinking = "false" if ("qwen3" in teacher.lower() and "instruct" in teacher.lower()) else "true"

    if task["eval"] == "math":
        prompt_type = "llama-base-boxed-with-bos" if is_llama else "qwen-boxed"
        eval_block = EVAL_MATH.format(prompt_type=prompt_type)
    else:
        eval_block = EVAL_MEDICAL

    experiment = f"{args.model}_{args.objective}"
    if args.objective == "target_sft":
        experiment += f"_eta{args.eta}"

    return ONE_CLICK.format(
        task=args.task,
        model=args.model,
        objective=args.objective,
        nproc=args.nproc,
        student=student,
        teacher=teacher,
        data_dir=task["data_dir"],
        cache_dir=f"./data/teacher_cache/{args.task}/{args.model}",
        experiment=experiment,
        lr=lr,
        max_length=task["max_length"],
        micro_batch_size=task["micro_batch_size"],
        save_freq=task["save_freq"],
        needs_teacher=needs_teacher,
        prompt_key=prompt_key,
        response_key=response_key,
        dict_keys_train=block(dict_lines, indent=4),
        dict_keys_cache=block(dict_lines, indent=10),
        enable_thinking=enable_thinking,
        obj_block=obj_block(obj_tmpl, args.eta),
        eval_block=eval_block,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--objective", required=True, choices=sorted(OBJECTIVES))
    ap.add_argument("--nproc", type=int, default=2, help="GPUs per node")
    ap.add_argument("--eta", type=float, default=0.5, help="teacher_eta for target_sft")
    ap.add_argument("--run", action="store_true", help="run the generated script after writing it")
    args = ap.parse_args()

    out = Path(f"scripts/{args.task}/{args.model}/{args.objective}.sh")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(args))
    out.chmod(0o755)
    print(f"Wrote {out}")

    if args.run:
        subprocess.run(["sh", str(out)], check=True)


if __name__ == "__main__":
    main()
