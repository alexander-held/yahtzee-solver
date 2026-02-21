"""Optimal play decision engine for Yahtzee."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..core.constants import Category, NUM_DICE
from ..core.state import GameState
from ..core.dice import keep_mask_from_int
from .fast_solver import get_solver, FastSolver


@dataclass
class Decision:
    """Represents an optimal decision with expected value."""

    action_type: str  # "keep" or "score"
    keep_mask: tuple[bool, ...] | None = None  # For keep decisions
    category: Category | None = None  # For score decisions
    expected_value: float = 0.0
    std_dev: float = 0.0  # Standard deviation of final score
    immediate_score: int = 0  # For score decisions


@dataclass
class CategoryEV:
    """Expected value info for a scoring category."""

    category: Category
    immediate_score: int
    expected_value: float
    std_dev: float
    is_optimal: bool = False


class OptimalPlayer:
    """Provides optimal play decisions for Yahtzee using the fast solver."""

    def __init__(self, verbose: bool = False, progress_callback: callable | None = None):
        """Initialize the optimal player.

        Args:
            verbose: Whether to print solver initialization progress.
            progress_callback: Optional callback for progress updates during solver init.
        """
        self._solver: FastSolver | None = None
        self._verbose = verbose
        self._progress_callback = progress_callback

    @property
    def solver(self) -> FastSolver:
        """Get the solver instance (lazy initialization)."""
        if self._solver is None:
            self._solver = get_solver(verbose=self._verbose, progress_callback=self._progress_callback)
        return self._solver

    def ensure_initialized(self):
        """Ensure the solver is initialized (triggers cache load or computation)."""
        _ = self.solver.get_state_ev(0, 0, False)  # Trigger initialization

    def get_decision(self, state: GameState) -> Decision:
        """Get the optimal decision for the current game state.

        Args:
            state: Current game state.

        Returns:
            Decision object with the optimal action.
        """
        dice = state.dice.values
        categories_mask = state.get_scorecard_state()
        upper_score = state.upper_score
        yahtzee_scored_50 = state.scores[Category.YAHTZEE] == 50
        rolls_remaining = state.rolls_remaining

        # Get best action from solver
        action_type, action_value, ev, std_dev = self.solver.get_best_action(
            dice, rolls_remaining, categories_mask, upper_score, yahtzee_scored_50
        )

        if action_type == "score":
            category = Category(action_value)
            from ..core.scoring import score_category
            return Decision(
                action_type="score",
                category=category,
                expected_value=ev,
                std_dev=std_dev,
                immediate_score=score_category(dice, category),
            )
        else:
            keep_mask = keep_mask_from_int(action_value)
            return Decision(
                action_type="keep",
                keep_mask=keep_mask,
                expected_value=ev,
                std_dev=std_dev,
            )

    def get_category_recommendations(self, state: GameState) -> list[CategoryEV]:
        """Get all available categories ranked by expected value.

        Args:
            state: Current game state.

        Returns:
            List of CategoryEV objects sorted by EV descending.
        """
        dice = state.dice.values
        categories_mask = state.get_scorecard_state()
        upper_score = state.upper_score
        yahtzee_scored_50 = state.scores[Category.YAHTZEE] == 50

        # Get EVs for all categories
        category_evs = self.solver.get_category_evs(
            dice, categories_mask, upper_score, yahtzee_scored_50
        )

        # Find the best category
        best_cat_idx = category_evs[0][0] if category_evs else 0

        result = []
        for cat_idx, score, ev, std_dev in category_evs:
            result.append(
                CategoryEV(
                    category=Category(cat_idx),
                    immediate_score=score,
                    expected_value=ev,
                    std_dev=std_dev,
                    is_optimal=(cat_idx == best_cat_idx),
                )
            )

        return result

    def get_keep_recommendation(
        self, state: GameState
    ) -> tuple[tuple[bool, ...], float] | None:
        """Get the recommended dice to keep, if rerolling is better than scoring.

        Args:
            state: Current game state.

        Returns:
            Tuple of (keep_mask, expected_value) or None if scoring is better.
        """
        if state.rolls_remaining == 0:
            return None

        decision = self.get_decision(state)

        if decision.action_type == "keep" and decision.keep_mask:
            return decision.keep_mask, decision.expected_value
        return None

    def apply_keep_mask_to_actual_dice(
        self,
        sorted_dice: tuple[int, ...],
        actual_dice: Sequence[int],
        keep_mask: tuple[bool, ...],
    ) -> tuple[bool, ...]:
        """Convert a keep mask for sorted dice to actual dice positions.

        The optimal play is computed on sorted dice, but we need to apply
        the keep decision to the actual dice positions.

        Args:
            sorted_dice: The sorted dice values used for computation.
            actual_dice: The actual dice values in original positions.
            keep_mask: Keep mask for sorted dice.

        Returns:
            Keep mask for actual dice positions.
        """
        # Build list of values to keep from sorted perspective
        keep_values = []
        for val, keep in zip(sorted_dice, keep_mask):
            if keep:
                keep_values.append(val)

        # Map to actual positions
        actual_keep = [False] * NUM_DICE
        keep_values_remaining = list(keep_values)

        for i, val in enumerate(actual_dice):
            if val in keep_values_remaining:
                actual_keep[i] = True
                keep_values_remaining.remove(val)

        return tuple(actual_keep)
