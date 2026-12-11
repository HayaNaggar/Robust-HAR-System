# Copied unchanged from branch ruaa-trial (commit 26d0853, by Ruaa) for experiments/compare_ruaa_hybrid.py.
# Only the import lines were redirected to this folder. Do not edit; merge her branch instead.
"""Robustness tests for unseen devices.

LODO only tests ONE kind of damage (Device_A's +12.5 on columns 15-135). The hidden test phones
may be damaged elsewhere or differently, so after every LODO fold we also score the fitted model
on the held-out device's rows after:

* ``clean``: nothing changed (= the normal LODO accuracy).
* ``shortcut_broken``: columns 65-265 carry noise whose level follows the class on both
  training devices. Every row gets the 65-265 values of a random other row. If accuracy falls,
  the model was reading the noise level instead of the activity.
* fake phones: each scenario is drawn ``n_devices`` times. One draw = one fake phone: the SAME
  damage on every row, like a real phone's calibration (training augmentation instead draws
  new damage for every row, with wider blocks).

Two scenario SETS, so that choosing and reporting use different data:

* ``"dev"``: used for every decision (preprocessing, augmentation, models, tuning).
* ``"final"``: LOCKED. Run it once, at the end, on the 2-3 finalists only. It uses other random
  draws (other seeds) of the dev damage types PLUS three damage types that neither the dev set
  nor block augmentation contain: ``dead_block``, ``column_gains``, ``row_offsets``.
  (``column_gains`` resembles augmentation ``mode="feature"``; it is only "unseen" for models
  trained with block or no augmentation.)

All draws are seeded from (seed, set, scenario), so every pipeline sees identical fake phones.

    from functools import partial
    m = evaluate(pipe, X, y, groups, "lodo", fold_callback=partial(robustness_report, n_devices=10))
    m["fold_extra"]   # {"test=Device_A": [{"scenario": ..., "acc_mean": ..., ...}, ...], ...}
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from experiments.ruaa_vendor.ruaa_augment import random_block, random_signed, simulate_block_damage, simulate_device
from src.config import get_seed
from src.preprocess import NOISE_COLUMNS

TEST_BLOCK_WIDTH = (20, 150)  # training augmentation uses (40, 200)

# Block-damage scenarios start from "no damage, always applied" and switch on only their own kind.
_NO_DAMAGE = dict(p=1.0, block_width=TEST_BLOCK_WIDTH, gain_range=0.0, offset_max=0.0,
                  drift_max=0.0, block_noise_max=0.0)


def _block_scenario(**params):
    def damage(X, rng):
        return simulate_block_damage(X, rng, **{**_NO_DAMAGE, **params}, per_device=True)
    return damage


def _dead_block(X, rng):
    """A block of columns stuck at one constant value (a dead sensor channel)."""
    Z = np.array(X, dtype=np.float64, copy=True)
    s, _ = random_block(rng, Z.shape[1], TEST_BLOCK_WIDTH)
    Z[:, s] = rng.uniform(-1.0, 1.0)
    return Z


def _column_gains(X, rng):
    """Every column scaled by its own gain (mean 1, std 0.25), no offset, no noise."""
    return simulate_device(X, rng, gain_std=0.25, offset_std=0.0, noise_std=0.0)


def _row_offsets(X, rng):
    """One block shifted by +-5-15 in a random half of the rows only (like the old data's
    bimodal 0 / -10 pattern): the offset is not constant across rows."""
    Z = np.array(X, dtype=np.float64, copy=True)
    s, _ = random_block(rng, Z.shape[1], TEST_BLOCK_WIDTH)
    Z[rng.random(len(Z)) < 0.5, s] += random_signed(rng, 5.0, 15.0)
    return Z


DEV_SCENARIOS = {
    "offset_small": _block_scenario(offset_min=1.0, offset_max=3.0),
    "offset_large": _block_scenario(offset_min=5.0, offset_max=15.0),
    "offset_two_blocks": _block_scenario(offset_min=5.0, offset_max=15.0, n_offset_blocks=2),
    "gain": _block_scenario(gain_range=0.4),  # whole row x 0.6-1.4
    "drift": _block_scenario(drift_min=1.0, drift_max=3.0),
    "noise": _block_scenario(block_noise_min=0.5, block_noise_max=2.0),
    "combined": _block_scenario(offset_min=5.0, offset_max=15.0, gain_range=0.4,
                                block_noise_min=0.5, block_noise_max=2.0),
}
FINAL_SCENARIOS = {**DEV_SCENARIOS, "dead_block": _dead_block, "column_gains": _column_gains,
                   "row_offsets": _row_offsets}
SCENARIO_SETS = {"dev": DEV_SCENARIOS, "final": FINAL_SCENARIOS}
_SET_ID = {"dev": 0, "final": 1}  # part of every seed, so dev and final never share a draw


def simulate_test_device(X: np.ndarray, scenario: str, rng: np.random.Generator) -> np.ndarray:
    """Return a damaged copy of X: one fake phone of the given scenario (any set)."""
    return FINAL_SCENARIOS[scenario](X, rng)


def break_shortcut(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Give every row the noise-column values of a random other row (kills the class link)."""
    Z = np.array(X, dtype=np.float64, copy=True)
    cols = np.asarray([c for c in NOISE_COLUMNS if c < Z.shape[1]])
    Z[:, cols] = Z[rng.permutation(len(Z))][:, cols]
    return Z


def _scores(fitted, versions: list[np.ndarray], y: np.ndarray) -> tuple[list, list]:
    preds = [np.asarray(fitted.predict(Z)) for Z in versions]
    return ([accuracy_score(y, p) for p in preds],
            [f1_score(y, p, average="macro") for p in preds])


def _row(scenario: str, accs: list, f1s: list) -> dict:
    return {"scenario": scenario, "n_devices": len(accs), "acc_mean": float(np.mean(accs)),
            "acc_p10": float(np.percentile(accs, 10)), "acc_worst": float(np.min(accs)),
            "macro_f1_mean": float(np.mean(f1s))}


def robustness_report(fitted, X: np.ndarray, y: np.ndarray, n_devices: int = 10,
                      seed: int | None = None, scenario_set: str = "dev") -> list[dict]:
    """Score a FITTED model on X (clean), on the shortcut test, and on ``n_devices`` fake
    phones per scenario of ``scenario_set`` ("dev" or "final").

    Returns one dict per scenario plus "ALL_simulated" (all fake phones pooled). Each has
    acc_mean, acc_p10 (10th percentile over fake phones: the selection metric), acc_worst
    (single worst phone, noisy), macro_f1_mean, n_devices, scenario_set, seed.
    """
    if scenario_set not in SCENARIO_SETS:
        raise ValueError(f"scenario_set must be one of {sorted(SCENARIO_SETS)}")
    seed = get_seed() if seed is None else seed
    sid = _SET_ID[scenario_set]
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    rows = [_row("clean", *_scores(fitted, [X], y)),
            _row("shortcut_broken",
                 *_scores(fitted, [break_shortcut(X, np.random.default_rng([seed, sid, 999]))], y))]
    all_accs, all_f1s = [], []
    for i, (name, damage) in enumerate(SCENARIO_SETS[scenario_set].items()):
        rng = np.random.default_rng([seed, sid, i])
        accs, f1s = _scores(fitted, [damage(X, rng) for _ in range(n_devices)], y)
        rows.append(_row(name, accs, f1s))
        all_accs += accs
        all_f1s += f1s
    rows.append(_row("ALL_simulated", all_accs, all_f1s))
    for r in rows:
        r.update(scenario_set=scenario_set, seed=seed)
    return rows
