"""Bonus S4: Alternative RLVR objectives (Dr. GRPO and Sequence-level IS)."""

import math


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Unnormalized group-centered advantages from Dr. GRPO (Liu et al., 2025).

    Removes difficulty bias caused by dividing by group standard deviation:
        A_i = R_i - mean_g(R)
    """
    if not isinstance(rewards, list) or any(not _is_finite_number(r) for r in rewards):
        raise ValueError("rewards phải là list các số thực hữu hạn.")
    if not _is_int(G) or G < 1 or len(rewards) % G != 0:
        raise ValueError("G phải là int dương và chia hết độ dài rewards.")
    if not rewards:
        return []

    out: list[float] = []
    for g in range(len(rewards) // G):
        grp = [float(x) for x in rewards[g * G : (g + 1) * G]]
        mean_g = sum(grp) / G
        for x in grp:
            diff = x - mean_g
            out.append(0.0 if diff == 0.0 else float(diff))
    return out


def aggregate_dr_grpo_loss(
    per_token: list[list[float]], mask: list[list[int]], max_len: int = 128
) -> float:
    """Dr. GRPO loss aggregation removing response-length bias.

    Instead of dividing each completion i by its own active length |o_i| (GRPO,
    which penalizes concise correct answers and encourages verbose wrong ones)
    or by total active tokens in the batch (DAPO), Dr. GRPO divides by fixed
    constant `N * max_len`:
        L_DrGRPO = (1 / (N * max_len)) * sum_{i=1}^N sum_{t: mask_{i,t}=1} l_{i,t}
    """
    if not _is_int(max_len) or max_len < 1:
        raise ValueError("max_len phải là số nguyên dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list cùng số hàng.")
    if not per_token:
        return 0.0

    total = 0.0
    for row_loss, row_mask in zip(per_token, mask, strict=True):
        if not isinstance(row_loss, list) or not isinstance(row_mask, list) or len(row_loss) != len(row_mask):
            raise ValueError("Mỗi hàng của per_token và mask phải cùng độ dài.")
        for val, m in zip(row_loss, row_mask, strict=True):
            if not _is_finite_number(val):
                raise ValueError("Token loss phải hữu hạn.")
            if not _is_int(m) or m not in (0, 1):
                raise ValueError("Mask phải là 0 hoặc 1.")
            if m == 1:
                total += float(val)

    res = total / (len(per_token) * max_len)
    return 0.0 if res == 0.0 else float(res)


def sequence_level_clipped_loss(
    token_ratios: list[float],
    mask: list[int],
    adv: float,
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> float:
    """GSPO / geometric-mean sequence-level importance sampling loss.

    Computes length-normalized geometric-mean importance ratio over active tokens:
        rho_seq = exp( (1 / |o|) * sum_{t: mask_t=1} log(r_t) )
    and applies PPO/DAPO clipping once at the sequence level:
        L_seq = -min(rho_seq * adv, clip(rho_seq, 1 - eps_low, 1 + eps_high) * adv)
    Returns 0.0 if no active tokens exist.
    """
    if not isinstance(token_ratios, list) or not isinstance(mask, list) or len(token_ratios) != len(mask):
        raise ValueError("token_ratios và mask phải là hai list cùng độ dài.")
    if not _is_finite_number(adv):
        raise ValueError("adv phải hữu hạn.")
    if not _is_finite_number(eps_low) or eps_low < 0.0:
        raise ValueError("eps_low phải là số không âm.")
    high = float(eps_low) if eps_high is None else float(eps_high)
    if not _is_finite_number(high) or high < 0.0:
        raise ValueError("eps_high phải là số không âm.")

    log_ratios: list[float] = []
    for r, m in zip(token_ratios, mask, strict=True):
        if not _is_finite_number(r) or r <= 0.0:
            raise ValueError("Mỗi token ratio phải là số thực dương hữu hạn.")
        if not _is_int(m) or m not in (0, 1):
            raise ValueError("Mask phải là int 0 hoặc 1.")
        if m == 1:
            log_ratios.append(math.log(float(r)))

    if not log_ratios:
        return 0.0

    rho_seq = math.exp(sum(log_ratios) / len(log_ratios))
    clipped = min(max(rho_seq, 1.0 - float(eps_low)), 1.0 + high)
    loss = -min(rho_seq * float(adv), clipped * float(adv))
    return 0.0 if loss == 0.0 else float(loss)
