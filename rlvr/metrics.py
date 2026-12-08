"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _exact_or_mean(values: list[float]) -> float:
    first = values[0]
    if all(v == first for v in values):
        return float(first)
    return float(sum(values) / len(values))


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là số nguyên (không nhận bool).")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Tham số phải thỏa 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, families phải là dict.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("Ba dict phải có cùng tập ID khác rỗng.")
    if not _is_int(iters) or iters < 1 or not _is_int(seed):
        raise ValueError("iters phải là int dương và seed phải là int.")

    for task_id in a:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("ID phải là str khác rỗng.")
        if not _is_finite_number(a[task_id]) or not _is_finite_number(b[task_id]):
            raise ValueError("Điểm trong a và b phải là số thực hữu hạn.")
        fam = families[task_id]
        if not isinstance(fam, str) or not fam:
            raise ValueError("Tên họ trong families phải là str khác rỗng.")

    sorted_ids = sorted(a.keys())
    deltas_all = [float(a[tid]) - float(b[tid]) for tid in sorted_ids]
    point_estimate = _exact_or_mean(deltas_all)

    fam_names = sorted(set(families.values()))
    by_family: dict[str, list[float]] = {fam: [] for fam in fam_names}
    for tid, delta in zip(sorted_ids, deltas_all, strict=True):
        by_family[families[tid]].append(delta)

    buckets = [by_family[fam] for fam in fam_names]
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        drawn: list[float] = []
        for bucket in buckets:
            m = len(bucket)
            for _ in range(m):
                drawn.append(bucket[rng.randrange(m)])
        boot_means.append(_exact_or_mean(drawn))

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (point_estimate, boot_means[lo_idx], boot_means[hi_idx])


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if (
        not isinstance(k_list, (list, tuple))
        or not k_list
        or any(not _is_int(k) or k < 1 for k in k_list)
        or len(set(k_list)) != len(k_list)
    ):
        raise ValueError("k_list phải là dãy các số nguyên dương duy nhất.")

    if not rows:
        return {}

    ks = list(k_list)
    by_ckpt_id: dict[tuple[str, str], dict] = {}
    by_ckpt: dict[str, list[dict]] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        sidx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError("checkpoint phải là str khác rỗng.")
        if not isinstance(fam, str) or not fam:
            raise ValueError("family phải là str khác rỗng.")
        if not isinstance(tid, str) or not tid:
            raise ValueError("id phải là str khác rỗng.")
        if not _is_int(sidx) or sidx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not isinstance(greedy, bool) or not isinstance(formatted, bool) or not isinstance(truncated, bool):
            raise ValueError("greedy, formatted và truncated phải là bool.")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_int(length) or length < 0:
            raise ValueError("length phải là int không âm.")

        key = (ckpt, tid)
        if key not in by_ckpt_id:
            by_ckpt_id[key] = {"family": fam, "seen_idx": set(), "sampled": [], "greedy": []}
        entry = by_ckpt_id[key]
        if entry["family"] != fam:
            raise ValueError("Mỗi cặp (checkpoint, id) chỉ được thuộc một family.")
        if sidx in entry["seen_idx"]:
            raise ValueError("Trùng sample_idx trong cùng cặp (checkpoint, id).")
        entry["seen_idx"].add(sidx)
        if greedy:
            entry["greedy"].append(row)
        else:
            entry["sampled"].append(row)

        by_ckpt.setdefault(ckpt, []).append(row)

    max_k = max(ks)
    for entry in by_ckpt_id.values():
        if len(entry["greedy"]) != 1 or len(entry["sampled"]) < 1:
            raise ValueError("Mỗi cặp (checkpoint, id) cần ít nhất 1 mẫu thường và đúng 1 mẫu greedy.")
        if len(entry["sampled"]) < max_k:
            raise ValueError("Giá trị k vượt quá số mẫu thường của một cặp (checkpoint, id).")

    def aggregate_block(ckpt: str, block_rows: list[dict]) -> dict:
        ids = sorted({r["id"] for r in block_rows})
        metrics_out: dict[str, float] = {}
        for k in ks:
            total_pk = 0.0
            for tid in ids:
                sampled = by_ckpt_id[(ckpt, tid)]["sampled"]
                c = sum(r["correct"] for r in sampled)
                total_pk += pass_at_k(len(sampled), c, k)
            metrics_out[f"pass_at_{k}"] = float(total_pk / len(ids))

        greedy_correct = sum(by_ckpt_id[(ckpt, tid)]["greedy"][0]["correct"] for tid in ids)
        metrics_out["greedy_accuracy"] = float(greedy_correct / len(ids))
        metrics_out["format_rate"] = float(sum(1 for r in block_rows if r["formatted"]) / len(block_rows))
        metrics_out["truncation_rate"] = float(sum(1 for r in block_rows if r["truncated"]) / len(block_rows))
        metrics_out["mean_length"] = float(sum(r["length"] for r in block_rows) / len(block_rows))
        return metrics_out

    summary: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt.keys()):
        ckpt_rows = by_ckpt[ckpt]
        ckpt_metrics = aggregate_block(ckpt, ckpt_rows)
        by_fam_rows: dict[str, list[dict]] = {}
        for r in ckpt_rows:
            by_fam_rows.setdefault(r["family"], []).append(r)
        ckpt_metrics["by_family"] = {
            fam: aggregate_block(ckpt, by_fam_rows[fam]) for fam in sorted(by_fam_rows.keys())
        }
        summary[ckpt] = ckpt_metrics

    return summary
