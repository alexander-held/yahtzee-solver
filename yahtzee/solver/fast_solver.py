"""Optimal Yahtzee solver with exact upper score tracking."""

from __future__ import annotations

import math
import numpy as np
import time
from pathlib import Path

from ..core.constants import (
    UPPER_BONUS_THRESHOLD,
    UPPER_BONUS_VALUE,
    NUM_CATEGORIES,
)
from .dice_probabilities import (
    NUM_OUTCOMES,
    OUTCOME_TO_IDX,
    OUTCOME_PROBS,
    TRANSITION_MATRIX,
    ALL_SCORES,
    JOKER_SCORES,
    IS_YAHTZEE,
    ALL_OUTCOMES,
)

# Exact upper score tracking: 0-63 (scores >= 63 all behave identically)
NUM_UPPER_SCORES = UPPER_BONUS_THRESHOLD + 1  # 64 values (0-63)

# Precompute transition matrix without keep-all pattern
TRANS = np.ascontiguousarray(TRANSITION_MATRIX[:, :31, :])
SCORES = np.ascontiguousarray(ALL_SCORES.astype(np.float64))
SCORES_INT = np.ascontiguousarray(ALL_SCORES.astype(np.int32))
JOKER = np.ascontiguousarray(JOKER_SCORES.astype(np.float64))
JOKER_INT = np.ascontiguousarray(JOKER_SCORES.astype(np.int32))
PROBS = np.ascontiguousarray(OUTCOME_PROBS)
YAHTZEE_MASK = np.ascontiguousarray(IS_YAHTZEE)

# For each Yahtzee outcome, get the die value (1-6)
# Index i: ALL_OUTCOMES[i] = (v, v, v, v, v) for Yahtzee, so die value = outcome[0]
YAHTZEE_DIE_VALUE = np.array([outcome[0] if IS_YAHTZEE[i] else 0 for i, outcome in enumerate(ALL_OUTCOMES)], dtype=np.int32)

def _get_scores_with_joker(categories_mask: int, as_int: bool = False) -> np.ndarray:
    """Get scores array with Joker rule applied for the given category mask.

    For Yahtzee outcomes where Joker applies (Yahtzee filled + corresponding
    upper category filled), returns Joker scores. Otherwise returns normal scores.

    Args:
        categories_mask: Bitmask of filled categories.
        as_int: If True, return int32 array; otherwise return float64 array.

    Returns:
        Score array of shape (252, 13) with Joker scores applied where appropriate.
    """
    base_scores = SCORES_INT if as_int else SCORES
    joker_scores = JOKER_INT if as_int else JOKER

    yahtzee_filled = (categories_mask & (1 << 11)) != 0
    if not yahtzee_filled:
        return base_scores

    # Check which Yahtzee outcomes have Joker active
    # Joker applies when the upper category for that Yahtzee value is filled
    scores = base_scores.copy()
    for outcome_idx in range(NUM_OUTCOMES):
        if YAHTZEE_MASK[outcome_idx]:
            die_value = YAHTZEE_DIE_VALUE[outcome_idx]
            upper_cat_idx = die_value - 1  # ONES=0, TWOS=1, etc.
            if categories_mask & (1 << upper_cat_idx):
                # Joker applies for this outcome
                scores[outcome_idx, :] = joker_scores[outcome_idx, :]
    return scores


# Cache for solver EVs - store in .cache at project root
_SOLVER_CACHE_DIR = Path(__file__).parent.parent.parent / ".cache"
_SOLVER_CACHE_FILE = _SOLVER_CACHE_DIR / "optimal_solver_ev_cache.npz"
_SOLVER_CACHE_VERSION = 4  # Version 4 = with variance (E[X²]) tracking


def _cap_upper(upper: int) -> int:
    """Cap upper score at threshold (scores above 63 are equivalent)."""
    return min(upper, UPPER_BONUS_THRESHOLD)


def _compute_mask_evs_core(
    mask: int, available: list[int], state_ev: np.ndarray, state_ev2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute E[X] and E[X²] for all (upper_score, yahtzee_50) states for one category mask.

    This is the core computation with EXACT upper score tracking (no approximation).
    For upper categories, the future state depends on the actual dice score,
    so future_evs is computed per-outcome.

    Returns: tuple of arrays, each shape (64, 2):
        - E[X] for each (upper_score, yahtzee_50)
        - E[X²] for each (upper_score, yahtzee_50)

    Vectorized across upper scores for performance.
    """
    result_ev = np.zeros((NUM_UPPER_SCORES, 2), dtype=np.float64)
    result_ev2 = np.zeros((NUM_UPPER_SCORES, 2), dtype=np.float64)
    avail_arr = np.array(available, dtype=np.int32)

    # Get scores with Joker rule applied for this mask
    scores_full = _get_scores_with_joker(mask)
    scores_int_full = _get_scores_with_joker(mask, as_int=True)
    scores = scores_full[:, avail_arr]  # (252, num_avail)
    scores_int = scores_int_full[:, avail_arr]  # (252, num_avail) integer version

    new_masks = mask | (1 << avail_arr)
    num_avail = len(available)

    # Identify upper vs lower categories in available
    upper_cat_indices = [i for i, cat in enumerate(available) if cat < 6]
    lower_cat_indices = [i for i, cat in enumerate(available) if cat >= 6]

    # Precompute new_upper scores for all (current_upper, outcome, upper_category) combinations
    # Shape: (64 current_upper, 252 outcomes, num_upper_cats)
    if upper_cat_indices:
        # For each upper category, compute new_upper = min(current + score, 63)
        # scores_int[:, upper_cat_indices] has shape (252, num_upper_cats)
        upper_cat_scores = scores_int[:, upper_cat_indices]  # (252, num_upper)
        # Broadcast: (64, 1, 1) + (1, 252, num_upper) -> (64, 252, num_upper)
        all_new_uppers = np.minimum(
            np.arange(NUM_UPPER_SCORES)[:, np.newaxis, np.newaxis] + upper_cat_scores[np.newaxis, :, :],
            UPPER_BONUS_THRESHOLD
        ).astype(np.int32)

    for y50 in range(2):
        # Compute future EVs and EV2s for all upper scores at once
        # Shape: (64 upper, 252 outcomes, num_avail categories)
        future_evs_all = np.zeros((NUM_UPPER_SCORES, NUM_OUTCOMES, num_avail), dtype=np.float64)
        future_ev2s_all = np.zeros((NUM_UPPER_SCORES, NUM_OUTCOMES, num_avail), dtype=np.float64)
        upper_bonus_all = np.zeros((NUM_UPPER_SCORES, NUM_OUTCOMES, num_avail), dtype=np.float64)

        # Lower categories: future state doesn't depend on outcome, only on upper
        for idx, i in enumerate(lower_cat_indices):
            cat_idx = available[i]
            if cat_idx == 11 and not y50:
                # Yahtzee category special case: y50 depends on whether we rolled a Yahtzee
                # For Yahtzee outcomes (scored 50): new_y50=True
                # For non-Yahtzee outcomes (scored 0): new_y50=False
                ev_yahtzee = state_ev[new_masks[i], :, 1]  # (64,) future EV if scored 50
                ev_not_yahtzee = state_ev[new_masks[i], :, 0]  # (64,) future EV if scored 0
                ev2_yahtzee = state_ev2[new_masks[i], :, 1]  # (64,) future EV² if scored 50
                ev2_not_yahtzee = state_ev2[new_masks[i], :, 0]  # (64,) future EV² if scored 0
                future_evs_all[:, :, i] = np.where(
                    YAHTZEE_MASK[np.newaxis, :],  # (1, 252)
                    ev_yahtzee[:, np.newaxis],    # (64, 1)
                    ev_not_yahtzee[:, np.newaxis] # (64, 1)
                )
                future_ev2s_all[:, :, i] = np.where(
                    YAHTZEE_MASK[np.newaxis, :],
                    ev2_yahtzee[:, np.newaxis],
                    ev2_not_yahtzee[:, np.newaxis]
                )
            else:
                new_y50 = y50 or (cat_idx == 11)
                # state_ev[new_mask, :, y50] gives (64,) EVs for all upper scores
                ev_by_upper = state_ev[new_masks[i], :, int(new_y50)]  # (64,)
                ev2_by_upper = state_ev2[new_masks[i], :, int(new_y50)]  # (64,)
                # Broadcast to all outcomes: (64, 1) -> (64, 252)
                future_evs_all[:, :, i] = ev_by_upper[:, np.newaxis]
                future_ev2s_all[:, :, i] = ev2_by_upper[:, np.newaxis]

        # Upper categories: future state depends on outcome (via score)
        for idx, i in enumerate(upper_cat_indices):
            cat_idx = available[i]
            new_y50 = y50 or (cat_idx == 11)  # Always False for upper cats

            # all_new_uppers[:, :, idx] has shape (64, 252)
            new_uppers = all_new_uppers[:, :, idx]

            # Advanced indexing: for each (current_upper, outcome), lookup state_ev[new_mask, new_upper, y50]
            # state_ev[new_masks[i]] has shape (64, 2)
            ev_table = state_ev[new_masks[i], :, int(new_y50)]  # (64,)
            ev2_table = state_ev2[new_masks[i], :, int(new_y50)]  # (64,)
            future_evs_all[:, :, i] = ev_table[new_uppers]  # (64, 252)
            future_ev2s_all[:, :, i] = ev2_table[new_uppers]  # (64, 252)

            # Upper bonus: awarded when crossing threshold 63
            # Bonus applies when current < 63 and new >= 63
            current_below = np.arange(NUM_UPPER_SCORES)[:, np.newaxis] < UPPER_BONUS_THRESHOLD  # (64, 1)
            crosses = new_uppers >= UPPER_BONUS_THRESHOLD  # (64, 252)
            upper_bonus_all[:, :, i] = np.where(current_below & crosses, UPPER_BONUS_VALUE, 0.0)

        # Yahtzee bonus (if already scored 50)
        if y50:
            ybonus = 100.0 * YAHTZEE_MASK  # (252,)
        else:
            ybonus = np.zeros(NUM_OUTCOMES)

        # Compute immediate total (deterministic given dice and category choice)
        # immediate_total = scores + ybonus + upper_bonus
        # scores: (252, num_avail), broadcast to (64, 252, num_avail)
        immediate_total = scores[np.newaxis, :, :] + ybonus[np.newaxis, :, np.newaxis] + upper_bonus_all

        # Total score EVs: immediate + future
        score_evs = immediate_total + future_evs_all

        # Find best category for each (upper, outcome)
        best_cat = np.argmax(score_evs, axis=2)  # (64, 252)

        # E[X] for r0: get the EV at the best category
        ev_r0 = np.take_along_axis(score_evs, best_cat[..., np.newaxis], axis=2).squeeze(-1)  # (64, 252)

        # E[X²] for r0: E[(S + X')²] = S² + 2·S·E[X'] + E[X'²]
        # where S is immediate_total, X' is future score
        immediate_best = np.take_along_axis(immediate_total, best_cat[..., np.newaxis], axis=2).squeeze(-1)
        future_ev_best = np.take_along_axis(future_evs_all, best_cat[..., np.newaxis], axis=2).squeeze(-1)
        future_ev2_best = np.take_along_axis(future_ev2s_all, best_cat[..., np.newaxis], axis=2).squeeze(-1)
        ev2_r0 = immediate_best**2 + 2 * immediate_best * future_ev_best + future_ev2_best  # (64, 252)

        # ev_r1: with 1 roll remaining (batched across upper scores)
        # einsum: (252, 31, 252) x (64, 252) -> (64, 252, 31)
        reroll_r1 = np.einsum('ijk,nk->nij', TRANS, ev_r0, optimize=True)
        reroll_r1_ev2 = np.einsum('ijk,nk->nij', TRANS, ev2_r0, optimize=True)

        # Best keep pattern for each (upper, outcome)
        best_keep_r1 = np.argmax(reroll_r1, axis=2)  # (64, 252)
        best_reroll_ev_r1 = np.take_along_axis(reroll_r1, best_keep_r1[..., np.newaxis], axis=2).squeeze(-1)

        # Decide: score now (ev_r0) or reroll (best_reroll_ev_r1)
        reroll_better_r1 = best_reroll_ev_r1 > ev_r0
        ev_r1 = np.where(reroll_better_r1, best_reroll_ev_r1, ev_r0)

        # For EV², if rerolling: use reroll_r1_ev2 at best keep pattern; otherwise use ev2_r0
        best_reroll_ev2_r1 = np.take_along_axis(reroll_r1_ev2, best_keep_r1[..., np.newaxis], axis=2).squeeze(-1)
        ev2_r1 = np.where(reroll_better_r1, best_reroll_ev2_r1, ev2_r0)

        # ev_r2: with 2 rolls remaining
        reroll_r2 = np.einsum('ijk,nk->nij', TRANS, ev_r1, optimize=True)
        reroll_r2_ev2 = np.einsum('ijk,nk->nij', TRANS, ev2_r1, optimize=True)

        best_keep_r2 = np.argmax(reroll_r2, axis=2)
        best_reroll_ev_r2 = np.take_along_axis(reroll_r2, best_keep_r2[..., np.newaxis], axis=2).squeeze(-1)

        reroll_better_r2 = best_reroll_ev_r2 > ev_r0
        ev_r2 = np.where(reroll_better_r2, best_reroll_ev_r2, ev_r0)

        best_reroll_ev2_r2 = np.take_along_axis(reroll_r2_ev2, best_keep_r2[..., np.newaxis], axis=2).squeeze(-1)
        ev2_r2 = np.where(reroll_better_r2, best_reroll_ev2_r2, ev2_r0)

        # Expected value and E[X²] at start of turn for each upper score
        result_ev[:, y50] = ev_r2 @ PROBS  # (64,)
        result_ev2[:, y50] = ev2_r2 @ PROBS  # (64,)

    return result_ev, result_ev2


class FastSolver:
    """Optimal Yahtzee solver with exact upper score tracking."""

    def __init__(self, verbose: bool = True, progress_callback: callable | None = None):
        """Initialize the solver.

        Args:
            verbose: Whether to print progress to stdout.
            progress_callback: Optional callback for progress updates.
                Called with (current_level, total_levels, message) where:
                - current_level: 0 to total_levels (0 = starting, total_levels = done)
                - total_levels: Total number of levels (13)
                - message: Status message (e.g., "Loading cache..." or "Computing level 12...")
        """
        self.verbose = verbose
        self.progress_callback = progress_callback
        # State EV table: (8192 masks, 64 upper scores, 2 yahtzee states)
        self._state_ev = np.zeros((1 << NUM_CATEGORIES, NUM_UPPER_SCORES, 2), dtype=np.float64)
        # State E[X²] table: same shape, for variance computation
        self._state_ev2 = np.zeros((1 << NUM_CATEGORIES, NUM_UPPER_SCORES, 2), dtype=np.float64)
        self._initialized = False

    def _report_progress(self, current: int, total: int, message: str):
        """Report progress via callback and/or stdout."""
        if self.progress_callback:
            self.progress_callback(current, total, message)
        if self.verbose:
            print(message, flush=True)

    def _ensure_initialized(self):
        if not self._initialized:
            if not self._load_cache():
                self._compute_all_state_evs()
                self._save_cache()
            self._initialized = True

    def _load_cache(self) -> bool:
        """Try to load EV and EV² tables from cache. Returns True if successful."""
        if not _SOLVER_CACHE_FILE.exists():
            return False
        try:
            self._report_progress(0, NUM_CATEGORIES, "Loading solver cache...")
            data = np.load(_SOLVER_CACHE_FILE)
            if data.get("version", 0) == _SOLVER_CACHE_VERSION:
                self._state_ev = data["state_ev"]
                self._state_ev2 = data["state_ev2"]
                self._report_progress(NUM_CATEGORIES, NUM_CATEGORIES, "Solver cache loaded.")
                return True
        except Exception:
            pass
        return False

    def _save_cache(self):
        """Save EV and EV² tables to cache."""
        _SOLVER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(
            _SOLVER_CACHE_FILE,
            state_ev=self._state_ev,
            state_ev2=self._state_ev2,
            version=_SOLVER_CACHE_VERSION,
        )
        if self.verbose:
            print(f"Saved solver cache to {_SOLVER_CACHE_FILE}", flush=True)

    def _compute_all_state_evs(self):
        """Compute EVs for all game states (sequential, fully vectorized)."""
        start_time = time.time()
        self._report_progress(0, NUM_CATEGORIES, "Computing optimal play tables...")

        # Process from most filled to least (backwards induction)
        for num_filled in range(NUM_CATEGORIES - 1, -1, -1):
            masks = [m for m in range(1 << NUM_CATEGORIES) if bin(m).count('1') == num_filled]

            for mask in masks:
                available = [i for i in range(NUM_CATEGORIES) if not (mask & (1 << i))]
                if available:
                    self._compute_mask_evs(mask, available)

            # Progress: num_filled goes from 12 down to 0, so progress is (13 - num_filled)
            progress = NUM_CATEGORIES - num_filled
            elapsed = time.time() - start_time
            self._report_progress(
                progress, NUM_CATEGORIES,
                f"Computing level {num_filled}/12 ({len(masks)} states, {elapsed:.1f}s)"
            )

        total = time.time() - start_time
        self._report_progress(NUM_CATEGORIES, NUM_CATEGORIES, f"Done! Total time: {total:.1f}s")

    def _compute_mask_evs(self, mask: int, available: list[int]):
        """Compute EVs and EV²s for all (upper_score, yahtzee_50) for one mask."""
        result_ev, result_ev2 = _compute_mask_evs_core(mask, available, self._state_ev, self._state_ev2)
        self._state_ev[mask, :, :] = result_ev
        self._state_ev2[mask, :, :] = result_ev2

    def get_best_action(
        self,
        dice: tuple[int, ...],
        rolls_remaining: int,
        categories_mask: int,
        upper_score: int,
        yahtzee_50: bool,
    ) -> tuple[str, int, float, float]:
        """Get the best action for a game state.

        Returns:
            Tuple of (action_type, action_value, ev, std_dev).
        """
        self._ensure_initialized()

        outcome_idx = OUTCOME_TO_IDX[tuple(sorted(dice))]
        upper_capped = _cap_upper(upper_score)
        available = [i for i in range(NUM_CATEGORIES) if not (categories_mask & (1 << i))]

        if not available:
            raise ValueError("No categories available")

        # Get scores with Joker rule applied
        scores_arr = _get_scores_with_joker(categories_mask, as_int=True)

        # Compute score EVs and EV²s
        avail_arr = np.array(available, dtype=np.int32)
        new_masks = categories_mask | (1 << avail_arr)

        score_evs = []
        score_ev2s = []
        for i, cat_idx in enumerate(available):
            score = int(scores_arr[outcome_idx, cat_idx])
            ybonus = 100 if (YAHTZEE_MASK[outcome_idx] and yahtzee_50) else 0

            if cat_idx < 6:
                new_upper = _cap_upper(upper_score + score)
                ubonus = UPPER_BONUS_VALUE if (upper_score < UPPER_BONUS_THRESHOLD <= upper_score + score) else 0
            else:
                new_upper = upper_capped
                ubonus = 0

            new_y50 = yahtzee_50 or (cat_idx == 11 and score == 50)
            future_ev = self._state_ev[new_masks[i], new_upper, int(new_y50)]
            future_ev2 = self._state_ev2[new_masks[i], new_upper, int(new_y50)]

            immediate = score + ybonus + ubonus
            ev = immediate + future_ev
            # E[(S + X')²] = S² + 2·S·E[X'] + E[X'²]
            ev2 = immediate**2 + 2 * immediate * future_ev + future_ev2

            score_evs.append(ev)
            score_ev2s.append(ev2)

        score_evs = np.array(score_evs)
        score_ev2s = np.array(score_ev2s)
        best_score_idx = int(np.argmax(score_evs))
        best_score_ev = score_evs[best_score_idx]
        best_score_ev2 = score_ev2s[best_score_idx]

        if rolls_remaining == 0:
            variance = best_score_ev2 - best_score_ev * best_score_ev
            std_dev = math.sqrt(max(0, variance))
            return ("score", available[best_score_idx], float(best_score_ev), std_dev)

        # Compute reroll EVs and EV²s
        ev_vector, ev2_vector = self._compute_ev_ev2_vectors(
            categories_mask, upper_capped, yahtzee_50, available, rolls_remaining - 1
        )
        reroll_evs = TRANS[outcome_idx] @ ev_vector
        reroll_ev2s = TRANS[outcome_idx] @ ev2_vector
        best_keep_idx = int(np.argmax(reroll_evs))
        best_reroll_ev = reroll_evs[best_keep_idx]
        best_reroll_ev2 = reroll_ev2s[best_keep_idx]

        if best_reroll_ev > best_score_ev:
            variance = best_reroll_ev2 - best_reroll_ev * best_reroll_ev
            std_dev = math.sqrt(max(0, variance))
            return ("keep", best_keep_idx, float(best_reroll_ev), std_dev)
        else:
            variance = best_score_ev2 - best_score_ev * best_score_ev
            std_dev = math.sqrt(max(0, variance))
            return ("score", available[best_score_idx], float(best_score_ev), std_dev)

    def _compute_ev_ev2_vectors(
        self, mask: int, upper: int, yahtzee_50: bool, available: list[int], rolls_remaining: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute EV and EV² vectors for all outcomes.

        Returns:
            Tuple of (ev_vector, ev2_vector), each of shape (252,).
        """
        avail_arr = np.array(available, dtype=np.int32)
        new_masks = mask | (1 << avail_arr)

        # Get scores with Joker rule applied
        scores_arr = _get_scores_with_joker(mask)
        scores_int_arr = _get_scores_with_joker(mask, as_int=True)

        # Identify upper vs lower categories
        upper_indices = [i for i, cat in enumerate(available) if cat < 6]
        lower_indices = [i for i, cat in enumerate(available) if cat >= 6]

        # Compute future EVs and EV²s - shape (252, num_available)
        future_evs = np.zeros((NUM_OUTCOMES, len(available)), dtype=np.float64)
        future_ev2s = np.zeros((NUM_OUTCOMES, len(available)), dtype=np.float64)
        upper_bonus = np.zeros((NUM_OUTCOMES, len(available)), dtype=np.float64)

        # Lower categories: same future EV for all outcomes (except Yahtzee)
        for i in lower_indices:
            cat_idx = available[i]
            if cat_idx == 11 and not yahtzee_50:
                # Yahtzee category: y50 depends on whether we rolled a Yahtzee
                ev_yahtzee = self._state_ev[new_masks[i], upper, 1]
                ev_not_yahtzee = self._state_ev[new_masks[i], upper, 0]
                ev2_yahtzee = self._state_ev2[new_masks[i], upper, 1]
                ev2_not_yahtzee = self._state_ev2[new_masks[i], upper, 0]
                future_evs[:, i] = np.where(YAHTZEE_MASK, ev_yahtzee, ev_not_yahtzee)
                future_ev2s[:, i] = np.where(YAHTZEE_MASK, ev2_yahtzee, ev2_not_yahtzee)
            else:
                new_y50 = yahtzee_50 or (cat_idx == 11)
                future_evs[:, i] = self._state_ev[new_masks[i], upper, int(new_y50)]
                future_ev2s[:, i] = self._state_ev2[new_masks[i], upper, int(new_y50)]

        # Upper categories: future EV depends on actual score
        for i in upper_indices:
            cat_idx = available[i]
            new_y50 = yahtzee_50 or (cat_idx == 11)
            new_uppers = np.minimum(upper + scores_int_arr[:, cat_idx], UPPER_BONUS_THRESHOLD)
            future_evs[:, i] = self._state_ev[new_masks[i], new_uppers, int(new_y50)]
            future_ev2s[:, i] = self._state_ev2[new_masks[i], new_uppers, int(new_y50)]

            if upper < UPPER_BONUS_THRESHOLD:
                upper_bonus[:, i] = np.where(new_uppers >= UPPER_BONUS_THRESHOLD,
                                             UPPER_BONUS_VALUE, 0.0)

        ybonus = 100.0 * YAHTZEE_MASK if yahtzee_50 else np.zeros(NUM_OUTCOMES)

        # Immediate scores for each (outcome, category)
        immediate = scores_arr[:, avail_arr] + ybonus[:, np.newaxis] + upper_bonus

        # Total EV = immediate + future_ev
        score_evs = immediate + future_evs

        # E[(S + X')²] = S² + 2·S·E[X'] + E[X'²]
        score_ev2s = immediate**2 + 2 * immediate * future_evs + future_ev2s

        # Best category for each outcome
        best_cat = np.argmax(score_evs, axis=1)
        ev_r0 = np.take_along_axis(score_evs, best_cat[:, np.newaxis], axis=1).squeeze(-1)
        ev2_r0 = np.take_along_axis(score_ev2s, best_cat[:, np.newaxis], axis=1).squeeze(-1)

        if rolls_remaining == 0:
            return ev_r0, ev2_r0

        # Recursive call for reroll
        ev_next, ev2_next = self._compute_ev_ev2_vectors(mask, upper, yahtzee_50, available, rolls_remaining - 1)
        reroll_evs = np.einsum('ijk,k->ij', TRANS, ev_next, optimize=True)
        reroll_ev2s = np.einsum('ijk,k->ij', TRANS, ev2_next, optimize=True)

        # Best keep pattern for each outcome
        best_keep = np.argmax(reroll_evs, axis=1)
        best_reroll_ev = np.take_along_axis(reroll_evs, best_keep[:, np.newaxis], axis=1).squeeze(-1)
        best_reroll_ev2 = np.take_along_axis(reroll_ev2s, best_keep[:, np.newaxis], axis=1).squeeze(-1)

        # Choose better of scoring now vs rerolling
        reroll_better = best_reroll_ev > ev_r0
        ev_result = np.where(reroll_better, best_reroll_ev, ev_r0)
        ev2_result = np.where(reroll_better, best_reroll_ev2, ev2_r0)

        return ev_result, ev2_result

    def get_state_ev(self, categories_mask: int, upper_score: int, yahtzee_50: bool) -> float:
        """Get EV for starting a turn in a state."""
        self._ensure_initialized()
        upper_capped = _cap_upper(upper_score)
        return float(self._state_ev[categories_mask, upper_capped, int(yahtzee_50)])

    def get_state_variance(self, categories_mask: int, upper_score: int, yahtzee_50: bool) -> float:
        """Get variance of final score from this state under optimal play.

        Uses Var(X) = E[X²] - E[X]².
        """
        self._ensure_initialized()
        upper_capped = _cap_upper(upper_score)
        ev = self._state_ev[categories_mask, upper_capped, int(yahtzee_50)]
        ev2 = self._state_ev2[categories_mask, upper_capped, int(yahtzee_50)]
        return float(ev2 - ev * ev)

    def get_state_std(self, categories_mask: int, upper_score: int, yahtzee_50: bool) -> float:
        """Get standard deviation of final score from this state under optimal play."""
        variance = self.get_state_variance(categories_mask, upper_score, yahtzee_50)
        return math.sqrt(max(0, variance))  # max(0, ...) guards against numerical issues

    def get_category_evs(
        self, dice: tuple[int, ...], categories_mask: int, upper_score: int, yahtzee_50: bool
    ) -> list[tuple[int, int, float, float]]:
        """Get EVs and std devs for all available categories.

        Returns:
            List of (category_idx, immediate_score, ev, std_dev) tuples sorted by EV descending.
        """
        self._ensure_initialized()
        outcome_idx = OUTCOME_TO_IDX[tuple(sorted(dice))]
        upper_capped = _cap_upper(upper_score)
        available = [i for i in range(NUM_CATEGORIES) if not (categories_mask & (1 << i))]

        # Get scores with Joker rule applied
        scores_arr = _get_scores_with_joker(categories_mask, as_int=True)

        avail_arr = np.array(available, dtype=np.int32)
        new_masks = categories_mask | (1 << avail_arr)

        results = []
        for i, cat_idx in enumerate(available):
            score = int(scores_arr[outcome_idx, cat_idx])
            ybonus = 100 if (YAHTZEE_MASK[outcome_idx] and yahtzee_50) else 0

            if cat_idx < 6:
                new_upper = _cap_upper(upper_score + score)
                ubonus = UPPER_BONUS_VALUE if (upper_score < UPPER_BONUS_THRESHOLD <= upper_score + score) else 0
            else:
                new_upper = upper_capped
                ubonus = 0

            new_y50 = yahtzee_50 or (cat_idx == 11 and score == 50)
            future_ev = self._state_ev[new_masks[i], new_upper, int(new_y50)]
            future_ev2 = self._state_ev2[new_masks[i], new_upper, int(new_y50)]

            # Immediate score is deterministic, so total = immediate + future
            immediate = score + ybonus + ubonus
            ev = immediate + future_ev

            # E[(S + X')²] = S² + 2·S·E[X'] + E[X'²]
            ev2 = immediate**2 + 2 * immediate * future_ev + future_ev2

            # Var(X) = E[X²] - E[X]²
            variance = ev2 - ev * ev
            std_dev = math.sqrt(max(0, variance))

            results.append((cat_idx, score, ev, std_dev))

        results.sort(key=lambda x: x[2], reverse=True)
        return results


_solver: FastSolver | None = None


def get_solver(verbose: bool = True, progress_callback: callable | None = None) -> FastSolver:
    """Get the global solver instance, creating it if needed.

    Args:
        verbose: Whether to print progress to stdout.
        progress_callback: Optional callback for progress updates during initialization.

    Returns:
        The FastSolver instance.
    """
    global _solver
    if _solver is None:
        _solver = FastSolver(verbose=verbose, progress_callback=progress_callback)
    return _solver


def reset_solver():
    """Reset the global solver instance."""
    global _solver
    _solver = None
