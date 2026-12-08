"""Scalar exercises for grouped policy objectives."""

import math
import statistics


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _sample_std(values: list[float]) -> float:
    if len(values) <= 1 or min(values) == max(values):
        return 0.0
    return float(statistics.stdev(values))


def _mean(values: list[float]) -> float:
    if min(values) == max(values):
        return float(values[0])
    return float(statistics.mean(values))


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list) or any(not _is_finite_number(r) for r in rewards):
        raise ValueError("rewards phải là list các số thực hữu hạn.")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là số nguyên dương.")
    if len(rewards) % G != 0:
        raise ValueError("Độ dài rewards phải chia hết cho G.")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale phải thuộc {'group', 'batch', 'none'}.")
    if not _is_finite_number(eps) or eps < 0.0:
        raise ValueError("eps phải là số hữu hạn không âm.")

    if not rewards:
        return ([], 0.0)

    float_rewards = [float(r) for r in rewards]
    batch_std = _sample_std(float_rewards) if scale == "batch" else 0.0
    num_groups = len(float_rewards) // G
    zero_std_count = 0
    advantages: list[float] = []

    for g in range(num_groups):
        group = float_rewards[g * G : (g + 1) * G]
        mean_g = _mean(group)
        std_g = _sample_std(group)

        std_for_zero = batch_std if scale == "batch" else std_g
        if std_for_zero <= 1e-8:
            zero_std_count += 1

        if scale == "group":
            denom = std_g + float(eps)
        elif scale == "batch":
            denom = batch_std + float(eps)
        else:
            denom = 1.0

        for r in group:
            if denom == 0.0 or r == mean_g:
                advantages.append(0.0)
            else:
                adv = float((r - mean_g) / denom)
                advantages.append(0.0 if adv == 0.0 else adv)

    return (advantages, float(zero_std_count / num_groups))


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if not _is_finite_number(ratio) or ratio < 0.0:
        raise ValueError("ratio phải là số hữu hạn không âm.")
    if not _is_finite_number(adv):
        raise ValueError("adv phải là số hữu hạn.")
    if not _is_finite_number(eps_low) or eps_low < 0.0:
        raise ValueError("eps_low phải là số hữu hạn không âm.")
    if eps_high is None:
        high = float(eps_low)
    else:
        if not _is_finite_number(eps_high) or eps_high < 0.0:
            raise ValueError("eps_high phải là số hữu hạn không âm hoặc None.")
        high = float(eps_high)

    r = float(ratio)
    a = float(adv)
    clipped = min(max(r, 1.0 - float(eps_low)), 1.0 + high)
    loss = -min(r * a, clipped * a)
    return 0.0 if loss == 0.0 else float(loss)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là 'grpo' hoặc 'dapo'.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list có cùng số hàng.")

    kept_rows: list[list[float]] = []
    for row_loss, row_mask in zip(per_token, mask, strict=True):
        if not isinstance(row_loss, list) or not isinstance(row_mask, list) or len(row_loss) != len(row_mask):
            raise ValueError("Mỗi hàng của per_token và mask phải là list cùng độ dài.")
        kept: list[float] = []
        for val, m in zip(row_loss, row_mask, strict=True):
            if not _is_finite_number(val):
                raise ValueError("Token loss phải là số thực hữu hạn.")
            if not _is_int(m) or m not in (0, 1):
                raise ValueError("Giá trị mask phải là int 0 hoặc 1.")
            if m == 1:
                kept.append(float(val))
        kept_rows.append(kept)

    if not per_token:
        return 0.0

    if loss_type == "grpo":
        comp_means = [(sum(row) / len(row)) if row else 0.0 for row in kept_rows]
        res = sum(comp_means) / len(kept_rows)
        return 0.0 if res == 0.0 else float(res)

    total_tokens = sum(len(row) for row in kept_rows)
    if total_tokens == 0:
        return 0.0
    res = sum(sum(row) for row in kept_rows) / total_tokens
    return 0.0 if res == 0.0 else float(res)
