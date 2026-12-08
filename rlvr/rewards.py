"""Conversational reward callbacks for TRL."""

from .verifiers import parse_final_line, verify_final_line


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _extract_content(completion) -> str:
    if not isinstance(completion, list) or len(completion) != 1:
        raise ValueError("Mỗi completion phải là list chứa đúng một message.")
    msg = completion[0]
    if not isinstance(msg, dict) or "content" not in msg or not isinstance(msg["content"], str):
        raise ValueError("Message phải là dict có trường content kiểu str.")
    if "role" in msg and not isinstance(msg["role"], str):
        raise ValueError("Trường role (nếu có) phải là str.")
    return msg["content"]


def _validate_token_ids(ids) -> None:
    if not isinstance(ids, list) or any(not _is_int(tok) or tok < 0 for tok in ids):
        raise ValueError("Mỗi completion_ids phải là list các token ID nguyên không âm.")


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    if (
        not isinstance(completions, list)
        or not isinstance(answer, list)
        or not isinstance(completion_ids, list)
        or not (len(completions) == len(answer) == len(completion_ids))
    ):
        raise ValueError("completions, answer và completion_ids phải là list có cùng độ dài.")

    max_len = kwargs.get("max_len", 128)
    if not _is_int(max_len) or max_len < 1:
        raise ValueError("max_len phải là số nguyên dương.")

    eos_set: set[int] = set()
    eos_single = kwargs.get("eos_token_id", None)
    if eos_single is not None:
        if not _is_int(eos_single) or eos_single < 0:
            raise ValueError("eos_token_id phải là số nguyên không âm.")
        eos_set.add(eos_single)

    eos_multi = kwargs.get("eos_token_ids", None)
    if eos_multi is not None:
        if not isinstance(eos_multi, list) or any(not _is_int(tok) or tok < 0 for tok in eos_multi):
            raise ValueError("eos_token_ids phải là list các số nguyên không âm hoặc None.")
        eos_set.update(eos_multi)

    scores: list[float] = []
    for comp, ans, ids in zip(completions, answer, completion_ids, strict=True):
        text = _extract_content(comp)
        if not isinstance(ans, str):
            raise ValueError("Mỗi phần tử trong answer phải là str.")
        _validate_token_ids(ids)
        truncated = len(ids) >= max_len and not any(tok in eos_set for tok in ids)
        scores.append(float(verify_final_line(text, ans, truncated)))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    if not isinstance(completions, list):
        raise ValueError("completions phải là list.")
    scores: list[float] = []
    for comp in completions:
        text = _extract_content(comp)
        scores.append(0.1 if parse_final_line(text) is not None else 0.0)
    return scores


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list.")
    if not _is_int(max_len) or not _is_int(cache) or not (1 <= cache <= max_len):
        raise ValueError("max_len và cache phải là int thỏa 1 <= cache <= max_len.")

    start = max_len - cache
    penalties: list[float] = []
    for ids in completion_ids:
        _validate_token_ids(ids)
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        elif length >= max_len:
            penalties.append(-1.0)
        else:
            penalties.append(float(-(length - start) / cache))
    return penalties
