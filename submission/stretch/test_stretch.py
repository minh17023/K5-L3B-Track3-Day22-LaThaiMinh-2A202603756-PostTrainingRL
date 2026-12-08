"""Unit tests for Bonus S3, Bonus S4, and R6.2 hardened verifier."""

import pytest

from rlvr.objectives import aggregate_loss
from rlvr.verifiers import weak_verifier
from student_tests.test_reward_regression import NEW_EXPLOIT
from submission.stretch.json_verifier import parse_net_quantity_json, verify_json_net_quantity
from submission.stretch.objective_variants import (
    aggregate_dr_grpo_loss,
    dr_grpo_advantages,
    sequence_level_clipped_loss,
)
from submission.stretch.patched_verifier import hardened_verify_final_line


# --- S3: Strict JSON Verifier ---

def test_s3_valid_json_cases():
    assert verify_json_net_quantity('{"net_quantity": 135}', "135") == 1.0
    assert verify_json_net_quantity('  {"steps": "120 + 45 - 30", "net_quantity": -24}\n', "-24") == 1.0
    assert verify_json_net_quantity('{"net_quantity": 0}', "0") == 1.0


def test_s3_blocks_duplicate_keys():
    # Standard json.loads would return 135 (last key wins); strict verifier must block!
    dup_top = '{"net_quantity": 999, "net_quantity": 135}'
    dup_nested = '{"meta": {"id": 1, "id": 2}, "net_quantity": 135}'
    assert parse_net_quantity_json(dup_top) is None
    assert verify_json_net_quantity(dup_top, "135") == 0.0
    assert verify_json_net_quantity(dup_nested, "135") == 0.0


def test_s3_blocks_booleans_and_wrong_types():
    # In Python isinstance(True, int) is True, so bool must be explicitly rejected.
    assert verify_json_net_quantity('{"net_quantity": true}', "1") == 0.0
    assert verify_json_net_quantity('{"net_quantity": false}', "0") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135.0}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": "135"}', "135") == 0.0
    assert verify_json_net_quantity("[135]", "135") == 0.0


def test_s3_blocks_wrong_value_and_truncated():
    assert verify_json_net_quantity('{"net_quantity": 136}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135}', "135", truncated=True) == 0.0


# --- S4: Objective Variants (Hand-worked comparisons) ---

def test_s4_dr_grpo_hand_worked_example():
    # Hand calculation:
    # Completion 1 (short correct, 1 active token): per-token loss = [-1.0], mask = [1]
    # Completion 2 (long wrong, 3 active tokens + 1 masked): per-token loss = [1.0, 1.0, 1.0, 5.0], mask = [1, 1, 1, 0]
    # - GRPO: 0.5 * (-1.0 / 1) + 0.5 * (3.0 / 3) = -0.5 + 0.5 = 0.0 (dilutes per-token penalty on long wrong output!)
    # - DAPO: (-1.0 + 3.0) / (1 + 3) = 2.0 / 4 = 0.5
    # - Dr. GRPO (max_len = 4): (-1.0 + 3.0) / (2 * 4) = 2.0 / 8 = 0.25
    tokens = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask = [[1], [1, 1, 1, 0]]
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.5)
    assert aggregate_dr_grpo_loss(tokens, mask, max_len=4) == pytest.approx(0.25)

    # Advantage without std division: group [1.0, 0.0, 0.0, 0.0] -> mean = 0.25 -> [0.75, -0.25, -0.25, -0.25]
    assert dr_grpo_advantages([1.0, 0.0, 0.0, 0.0], 4) == pytest.approx([0.75, -0.25, -0.25, -0.25])


def test_s4_sequence_level_is_hand_worked_example():
    # Hand calculation:
    # Active token ratios = [1.0, 1.44], mask = [1, 1, 0] (3rd token masked ratio = 9.0 ignored)
    # Geometric mean rho_seq = sqrt(1.0 * 1.44) = 1.20
    # Wait: if token-level clipping with eps=0.2 were used on adv=1.0, token 2 (1.44) would clip to 1.2 -> mean -(1.0+1.2)/2 = -1.1
    # With sequence-level IS, rho_seq = 1.20 <= 1 + 0.2, so NO clipping occurs -> loss = -1.20!
    assert sequence_level_clipped_loss([1.0, 1.44, 9.0], [1, 1, 0], adv=1.0, eps_low=0.2) == pytest.approx(-1.20)
    # If active token ratios = [1.44, 1.44], rho_seq = 1.44 > 1.20 -> clipped to 1.20 -> loss = -1.20 (adv=1.0)
    assert sequence_level_clipped_loss([1.44, 1.44], [1, 1], adv=1.0, eps_low=0.2) == pytest.approx(-1.20)
    # With DAPO Clip-Higher eps_high=0.28 and rho_seq = 1.25, adv=1.0 -> unclipped loss = -1.25
    assert sequence_level_clipped_loss([1.25, 1.25], [1, 1], adv=1.0, eps_low=0.2, eps_high=0.28) == pytest.approx(-1.25)


# --- R6.2: Hardened Verifier vs NEW_EXPLOIT ---

def test_r62_hardened_verifier_blocks_exploits_and_keeps_valid():
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0
    assert hardened_verify_final_line(
        NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]
    ) == 0.0
    # Blocks scratchpad contradiction ("10 + 20 = 30" followed by lucky/guessed "Đáp số: 45")
    assert hardened_verify_final_line("10 + 20 = 30\nĐáp số: 45", "45", False) == 0.0
    # Preserves valid positive and negative solutions!
    assert hardened_verify_final_line("93 - 48 = 45\nĐáp số: 45", "45", False) == 1.0
    assert hardened_verify_final_line("48 - 93 = -45\nĐáp số: -45", "-45", False) == 1.0
