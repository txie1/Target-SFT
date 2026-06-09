# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
r"""Q-target loss for TARGET-SFT.

Cross-entropy against the Q-target Q_t = gamma_t * delta_{y_t} + (1 - gamma_t) * pi_tilde_t,
which splits into two branches:

    L_t = gamma_t * CE(gt, pi_theta) + (1 - gamma_t) * CE(residual, pi_theta)

Design choices:
    gamma    : trust in y_t       -- "py" (= p_y) or a constant in [0, 1]
    gt       : imitation branch   -- "label" (one-hot) or "teacher_logit"
    residual : pi_tilde_t         -- "self" (stop-grad prior), "label", or "teacher_guided"

TARGET-SFT: gamma="py", gt="label",         residual="teacher_guided"
Distill:    gamma=<c>,  gt="teacher_logit", residual="label"
"""

import torch
import torch.nn.functional as F

GAMMA_MODES = ("py",)
GT_MODES = ("label", "teacher_logit")
RESIDUAL_MODES = ("self", "label", "teacher_guided")


def _gamma_const(gamma):
    """Return the constant gamma value, or None if gamma is the "py" mode."""
    if isinstance(gamma, str):
        if gamma not in GAMMA_MODES:
            raise ValueError(f"Unknown gamma {gamma!r}; expected {GAMMA_MODES} or a float in [0, 1].")
        return None
    g = float(gamma)
    if not 0.0 <= g <= 1.0:
        raise ValueError(f"Constant gamma must lie in [0, 1], got {g}.")
    return g


def requires_teacher(gamma, gt, residual):
    """Whether any selected branch needs cached teacher logits."""
    return gt == "teacher_logit" or "teacher" in residual


def q_target_loss(
    logits,
    labels,
    *,
    gamma="py",
    gt="label",
    residual="self",
    teacher_eta=0.5,
    residual_weight=None,
    teacher_topk_ids=None,
    teacher_topk_logits=None,
    teacher_temp=1.0,
):
    """Compute the per-token Q-target loss.

    Args:
        logits: [N, V] next-token logits.
        labels: [N] observed token ids y_t.
        gamma, gt, residual, teacher_eta: Q-target design choices (see module docstring).
        residual_weight: constant residual weight overriding (1 - gamma_t); ablation only.
        teacher_topk_ids / teacher_topk_logits: [N, K] teacher top-K cache.
        teacher_temp: teacher softmax temperature.

    Returns:
        loss: [N] per-token loss.
    """
    if gt not in GT_MODES:
        raise ValueError(f"Unknown gt {gt!r}; expected {GT_MODES}.")
    if residual not in RESIDUAL_MODES:
        raise ValueError(f"Unknown residual {residual!r}; expected {RESIDUAL_MODES}.")
    gamma_const = _gamma_const(gamma)

    logp = F.log_softmax(logits.float(), dim=-1)                 # [N, V]
    logp_y = logp.gather(1, labels.unsqueeze(-1)).squeeze(-1)    # [N]

    if requires_teacher(gamma, gt, residual):
        if teacher_topk_ids is None or teacher_topk_logits is None:
            raise ValueError(
                f"A teacher branch is active (gt={gt!r}, residual={residual!r}) "
                "but teacher_topk_ids / teacher_topk_logits were not provided."
            )
        t = teacher_topk_logits.float() / float(teacher_temp)              # [N, K]
        teacher_prob = (t - torch.logsumexp(t, dim=-1, keepdim=True)).exp()  # [N, K]
        student_logp_topk = logp.gather(1, teacher_topk_ids.long())        # [N, K]

    # gamma_t: trust in the observed token
    with torch.no_grad():
        if gamma_const is None:
            gamma_t = logp_y.exp().clamp(0.0, 1.0)
        else:
            gamma_t = logp_y.new_full(logp_y.shape, gamma_const)

    # imitation branch
    if gt == "label":
        ce_gt = -logp_y
    else:  # "teacher_logit": cross-entropy against the teacher distribution (distillation)
        ce_gt = -(teacher_prob * student_logp_topk).sum(-1)

    # residual branch
    if residual == "self":  # contributes no gradient
        ce_residual = -(logp.detach().exp() * logp).sum(-1)
    elif residual == "label":
        ce_residual = -logp_y
    else:  # "teacher_guided"
        with torch.no_grad():
            eta = float(teacher_eta)
            p_student = student_logp_topk.detach().exp().clamp_min(1e-12)
            q = p_student.pow(1.0 - eta) * teacher_prob.pow(eta)
            q = q / q.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        ce_residual = -(q * student_logp_topk).sum(-1)

    w_residual = float(residual_weight) if residual_weight is not None else 1.0 - gamma_t
    return gamma_t * ce_gt + w_residual * ce_residual
