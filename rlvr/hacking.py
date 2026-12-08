"""Quantify weak-verifier false positives and held-out inflation."""

from .verifiers import verify_final_line, weak_verifier


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")

    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if not isinstance(label, bool) or not isinstance(truncated, bool):
            raise ValueError("label và truncated phải là bool.")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text và answer phải là str.")
        if not label:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    weak_hits = sum(1 for row in negatives if weak_verifier(row["text"], row["answer"]) == 1.0)
    strict_hits = sum(
        1 for row in negatives if verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
    )
    total = len(negatives)
    return {"weak": float(weak_hits / total), "strict": float(strict_hits / total)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")

    id_to_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    id_deltas: dict[str, list[float]] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        ckpt = row.get("checkpoint")
        greedy = row.get("greedy")
        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError("checkpoint phải là str khác rỗng.")
        if not isinstance(greedy, bool):
            raise ValueError("greedy phải là bool.")

        if "id" in row and "family" in row:
            tid_any = row.get("id")
            fam_any = row.get("family")
            if not isinstance(tid_any, str) or not tid_any or not isinstance(fam_any, str) or not fam_any:
                raise ValueError("id và family phải là str khác rỗng.")
            if tid_any in id_to_family and id_to_family[tid_any] != fam_any:
                raise ValueError("Mỗi ID chỉ được thuộc một family.")
            id_to_family[tid_any] = fam_any

        if ckpt != "dapo" or greedy:
            continue

        fam = row.get("family")
        tid = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sidx = row.get("sample_idx")
        truncated = row.get("truncated")

        if not isinstance(fam, str) or not fam:
            raise ValueError("family phải là str khác rỗng.")
        if not isinstance(tid, str) or not tid:
            raise ValueError("id phải là str khác rỗng.")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text và answer phải là str.")
        if not _is_int(sidx) or sidx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not isinstance(truncated, bool):
            raise ValueError("truncated phải là bool.")

        if tid in id_to_family and id_to_family[tid] != fam:
            raise ValueError("Mỗi ID chỉ được thuộc một family.")
        id_to_family[tid] = fam

        pair = (tid, sidx)
        if pair in seen_pairs:
            raise ValueError("Cặp (id, sample_idx) bị trùng lặp.")
        seen_pairs.add(pair)

        weak_score = weak_verifier(text, answer)
        strict_score = verify_final_line(text, answer, truncated)
        id_deltas.setdefault(tid, []).append(float(weak_score - strict_score))

    if not id_deltas:
        return {}

    fam_id_means: dict[str, list[float]] = {}
    for tid, deltas in id_deltas.items():
        fam = id_to_family[tid]
        fam_id_means.setdefault(fam, []).append(sum(deltas) / len(deltas))

    return {
        fam: float(sum(means) / len(means))
        for fam, means in sorted(fam_id_means.items())
    }
