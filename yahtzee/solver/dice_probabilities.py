"""Precomputed dice probabilities and transition matrices for fast EV calculation."""

from __future__ import annotations

import numpy as np
from itertools import combinations_with_replacement
from collections import defaultdict
from pathlib import Path
import math

# Constants
NUM_DICE = 5
NUM_SIDES = 6
NUM_KEEP_PATTERNS = 32  # 2^5

# All unique sorted dice outcomes (252 total)
ALL_OUTCOMES: list[tuple[int, ...]] = list(
    combinations_with_replacement(range(1, NUM_SIDES + 1), NUM_DICE)
)
NUM_OUTCOMES = len(ALL_OUTCOMES)  # 252

# Map from sorted dice tuple to index
OUTCOME_TO_IDX: dict[tuple[int, ...], int] = {
    outcome: idx for idx, outcome in enumerate(ALL_OUTCOMES)
}


def _compute_outcome_probability(outcome: tuple[int, ...]) -> float:
    """Compute probability of a specific sorted dice outcome."""
    counts = {}
    for d in outcome:
        counts[d] = counts.get(d, 0) + 1

    numerator = math.factorial(NUM_DICE)
    denominator = 1
    for count in counts.values():
        denominator *= math.factorial(count)

    permutations = numerator // denominator
    total_outcomes = NUM_SIDES ** NUM_DICE

    return permutations / total_outcomes


# Probability of each outcome when rolling all 5 dice
OUTCOME_PROBS: np.ndarray = np.array([
    _compute_outcome_probability(outcome) for outcome in ALL_OUTCOMES
], dtype=np.float64)


def _compute_reroll_distribution(kept: tuple[int, ...]) -> dict[int, float]:
    """Compute distribution over outcome indices after keeping specific dice.

    Args:
        kept: Sorted tuple of kept dice values.

    Returns:
        Dict mapping outcome index to probability.
    """
    num_reroll = NUM_DICE - len(kept)

    if num_reroll == 0:
        return {OUTCOME_TO_IDX[kept]: 1.0}

    total = NUM_SIDES ** num_reroll
    counts = defaultdict(int)

    # Enumerate all possible reroll outcomes
    for roll_idx in range(total):
        new_dice = []
        temp = roll_idx
        for _ in range(num_reroll):
            new_dice.append((temp % NUM_SIDES) + 1)
            temp //= NUM_SIDES

        combined = tuple(sorted(kept + tuple(new_dice)))
        counts[OUTCOME_TO_IDX[combined]] += 1

    return {idx: count / total for idx, count in counts.items()}


def _build_transition_matrix() -> np.ndarray:
    """Build transition probability matrix.

    Returns:
        Array of shape (NUM_OUTCOMES, NUM_KEEP_PATTERNS, NUM_OUTCOMES)
    """
    print("Building transition matrices...", end=" ", flush=True)

    # Memoize by kept dice values (sorted tuple)
    kept_to_dist: dict[tuple[int, ...], dict[int, float]] = {}

    trans = np.zeros((NUM_OUTCOMES, NUM_KEEP_PATTERNS, NUM_OUTCOMES), dtype=np.float64)

    for out_idx, outcome in enumerate(ALL_OUTCOMES):
        for keep_mask in range(NUM_KEEP_PATTERNS):
            # Get kept dice as sorted tuple
            kept = tuple(sorted(outcome[i] for i in range(NUM_DICE) if keep_mask & (1 << i)))

            # Use memoized distribution
            if kept not in kept_to_dist:
                kept_to_dist[kept] = _compute_reroll_distribution(kept)

            dist = kept_to_dist[kept]
            for new_idx, prob in dist.items():
                trans[out_idx, keep_mask, new_idx] = prob

    print(f"done. ({len(kept_to_dist)} unique kept patterns)", flush=True)
    return trans


def get_outcome_index(dice: tuple[int, ...]) -> int:
    """Get the index of a sorted dice outcome."""
    return OUTCOME_TO_IDX[tuple(sorted(dice))]


# Precompute scores for all outcomes and categories
def _compute_all_scores() -> np.ndarray:
    """Precompute scores for all outcomes and all 13 categories."""
    from ..core.scoring import score_category
    from ..core.constants import Category

    scores = np.zeros((NUM_OUTCOMES, 13), dtype=np.int32)
    for i, outcome in enumerate(ALL_OUTCOMES):
        for cat in Category:
            scores[i, cat.value] = score_category(outcome, cat)
    return scores


def _compute_joker_scores() -> np.ndarray:
    """Precompute Joker scores for all outcomes and categories.

    Joker scores are used when a Yahtzee is rolled, the Yahtzee category
    is filled, and the corresponding upper category is also filled.
    For non-Yahtzee outcomes, this returns the same as normal scores.
    """
    from ..core.scoring import joker_score, score_category
    from ..core.constants import Category

    scores = np.zeros((NUM_OUTCOMES, 13), dtype=np.int32)
    for i, outcome in enumerate(ALL_OUTCOMES):
        is_yahtzee = len(set(outcome)) == 1
        for cat in Category:
            if is_yahtzee:
                scores[i, cat.value] = joker_score(outcome, cat)
            else:
                scores[i, cat.value] = score_category(outcome, cat)
    return scores


def _compute_is_yahtzee() -> np.ndarray:
    """Compute which outcomes are Yahtzees."""
    return np.array([len(set(outcome)) == 1 for outcome in ALL_OUTCOMES], dtype=bool)


# Cache management - store in .cache at project root
_CACHE_DIR = Path(__file__).parent.parent.parent / ".cache"
_CACHE_FILE = _CACHE_DIR / "dice_cache.npz"
_CACHE_VERSION = 2  # Version 2: Added Joker scores


def _load_or_compute_cache() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load cached arrays or compute and cache them."""
    if _CACHE_FILE.exists():
        try:
            data = np.load(_CACHE_FILE)
            if data.get("version", 0) == _CACHE_VERSION:
                return data["transition"], data["scores"], data["joker_scores"], data["is_yahtzee"]
        except Exception:
            pass  # Recompute if cache is corrupted

    print("Initializing dice probabilities (first run only)...", flush=True)
    transition = _build_transition_matrix()
    scores = _compute_all_scores()
    joker_scores = _compute_joker_scores()
    is_yahtzee = _compute_is_yahtzee()

    # Save to cache
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        _CACHE_FILE,
        transition=transition,
        scores=scores,
        joker_scores=joker_scores,
        is_yahtzee=is_yahtzee,
        version=_CACHE_VERSION,
    )
    print(f"Cached to {_CACHE_FILE}", flush=True)

    return transition, scores, joker_scores, is_yahtzee


# Load at import time (from cache if available)
TRANSITION_MATRIX, ALL_SCORES, JOKER_SCORES, IS_YAHTZEE = _load_or_compute_cache()
