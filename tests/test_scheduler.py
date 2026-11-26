import math

import pytest
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, LinearLR, SequentialLR

from src.scheduler import warmup_cosine_factor

WARMUP = 10
TOTAL = 100
WARMUP_FACTOR = 0.001
MIN_FACTOR = 0.0


def _factor(step: int, min_factor: float = MIN_FACTOR) -> float:
    return warmup_cosine_factor(step, WARMUP, TOTAL, WARMUP_FACTOR, min_factor)


def test_first_step_starts_at_the_warmup_factor():
    assert _factor(0) == pytest.approx(WARMUP_FACTOR)


def test_warmup_is_linear_halfway():
    assert _factor(WARMUP // 2) == pytest.approx(WARMUP_FACTOR + (1 - WARMUP_FACTOR) * 0.5)


def test_peak_is_exactly_one_at_the_end_of_warmup():
    assert _factor(WARMUP) == pytest.approx(1.0)


def test_cosine_is_halfway_between_one_and_min_in_the_middle_of_the_decay():
    middle = WARMUP + (TOTAL - WARMUP) // 2
    assert _factor(middle) == pytest.approx(0.5)


def test_cosine_midpoint_respects_a_nonzero_min_factor():
    middle = WARMUP + (TOTAL - WARMUP) // 2
    assert _factor(middle, min_factor=0.1) == pytest.approx(0.1 + 0.9 * 0.5)


def test_last_step_reaches_the_min_factor():
    assert _factor(TOTAL) == pytest.approx(MIN_FACTOR, abs=1e-12)
    assert _factor(TOTAL, min_factor=0.1) == pytest.approx(0.1)


def test_steps_after_the_end_stay_at_the_min_factor_instead_of_climbing_back():
    """Sans clamp, cos repasse au-dessus de -1 apres T et le LR remonte."""
    for step in (TOTAL + 1, TOTAL + 50, 2 * TOTAL):
        assert _factor(step, min_factor=0.1) == pytest.approx(0.1)


def test_warmup_strictly_increases_and_decay_never_increases():
    warmup = [_factor(s) for s in range(WARMUP + 1)]
    decay = [_factor(s) for s in range(WARMUP, TOTAL + 1)]
    assert all(a < b for a, b in zip(warmup, warmup[1:]))
    assert all(a >= b for a, b in zip(decay, decay[1:]))


def test_factor_never_exceeds_one_and_never_drops_below_min_after_warmup():
    for step in range(TOTAL + 20):
        factor = _factor(step, min_factor=0.1)
        assert 0.0 < factor <= 1.0 + 1e-12
        if step >= WARMUP:
            assert factor >= 0.1 - 1e-12


def test_zero_warmup_steps_does_not_divide_by_zero_and_starts_at_the_peak():
    assert warmup_cosine_factor(0, 0, TOTAL, WARMUP_FACTOR, MIN_FACTOR) == pytest.approx(1.0)


def test_returns_a_plain_python_float():
    assert isinstance(_factor(3), float)
    assert isinstance(_factor(50), float)


def _lrs_with_lambda_lr(base_lr: float, steps: int) -> list[float]:
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([param], lr=base_lr)
    scheduler = LambdaLR(optimizer, lambda s: _factor(s))
    lrs = []
    for _ in range(steps):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return lrs


def test_lambda_lr_multiplies_the_base_lr_by_the_factor():
    lrs = _lrs_with_lambda_lr(base_lr=0.01, steps=TOTAL + 1)
    assert lrs[0] == pytest.approx(1e-5)
    assert lrs[WARMUP] == pytest.approx(0.01)
    assert lrs[WARMUP + (TOTAL - WARMUP) // 2] == pytest.approx(0.005)
    assert lrs[TOTAL] == pytest.approx(0.0, abs=1e-12)


def test_matches_the_native_linear_then_cosine_sequence():
    base_lr = 0.01
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([param], lr=base_lr)
    native = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=WARMUP_FACTOR, end_factor=1.0, total_iters=WARMUP),
            CosineAnnealingLR(optimizer, T_max=TOTAL - WARMUP, eta_min=MIN_FACTOR * base_lr),
        ],
        milestones=[WARMUP],
    )
    native_lrs = []
    for _ in range(TOTAL + 1):
        native_lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        native.step()

    mine = _lrs_with_lambda_lr(base_lr, TOTAL + 1)
    for step, (a, b) in enumerate(zip(mine, native_lrs)):
        assert a == pytest.approx(b, abs=1e-7), f"step {step}"
