"""Game state representation for Yahtzee."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .constants import (
    Category,
    ALL_CATEGORIES,
    UPPER_CATEGORIES,
    UPPER_BONUS_THRESHOLD,
    UPPER_BONUS_VALUE,
    YAHTZEE_BONUS_VALUE,
    MAX_ROLLS,
)
from .dice import Dice
from .scoring import score_category, score_category_with_joker, is_yahtzee, yahtzee_die_value


@dataclass
class GameState:
    """Represents the complete state of a Yahtzee game."""

    # Current dice values
    dice: Dice = field(default_factory=Dice)

    # Number of rolls used this turn (0 = haven't rolled yet, 3 = no rerolls left)
    rolls_used: int = 0

    # Scores for each category (None = not filled)
    scores: dict[Category, int | None] = field(default_factory=lambda: {c: None for c in Category})

    # Number of Yahtzee bonuses earned
    yahtzee_bonuses: int = 0

    def copy(self) -> GameState:
        """Create a deep copy of this game state."""
        return GameState(
            dice=self.dice.copy(),
            rolls_used=self.rolls_used,
            scores=dict(self.scores),
            yahtzee_bonuses=self.yahtzee_bonuses,
        )

    @property
    def available_categories(self) -> list[Category]:
        """Get list of categories not yet filled."""
        return [c for c in ALL_CATEGORIES if self.scores[c] is None]

    @property
    def filled_categories(self) -> list[Category]:
        """Get list of categories already filled."""
        return [c for c in ALL_CATEGORIES if self.scores[c] is not None]

    @property
    def is_game_over(self) -> bool:
        """Check if all categories have been filled."""
        return all(self.scores[c] is not None for c in ALL_CATEGORIES)

    @property
    def rolls_remaining(self) -> int:
        """Number of rerolls remaining this turn."""
        return max(0, MAX_ROLLS - self.rolls_used)

    @property
    def can_roll(self) -> bool:
        """Check if player can still roll this turn."""
        return self.rolls_used < MAX_ROLLS

    @property
    def must_score(self) -> bool:
        """Check if player must score (no rolls remaining)."""
        return self.rolls_used >= MAX_ROLLS

    @property
    def upper_score(self) -> int:
        """Get current upper section score (before bonus)."""
        return sum(
            self.scores[c] or 0
            for c in UPPER_CATEGORIES
        )

    @property
    def upper_bonus(self) -> int:
        """Get upper section bonus (35 if upper score >= 63)."""
        if self.upper_score >= UPPER_BONUS_THRESHOLD:
            return UPPER_BONUS_VALUE
        return 0

    @property
    def upper_bonus_progress(self) -> int:
        """Points still needed for upper bonus."""
        return max(0, UPPER_BONUS_THRESHOLD - self.upper_score)

    @property
    def lower_score(self) -> int:
        """Get current lower section score."""
        return sum(
            self.scores[c] or 0
            for c in Category
            if c.value >= 6
        )

    @property
    def yahtzee_bonus_score(self) -> int:
        """Get total Yahtzee bonus points."""
        return self.yahtzee_bonuses * YAHTZEE_BONUS_VALUE

    @property
    def total_score(self) -> int:
        """Get current total score including bonuses."""
        return (
            self.upper_score
            + self.upper_bonus
            + self.lower_score
            + self.yahtzee_bonus_score
        )

    def _joker_applies(self) -> bool:
        """Check if the Joker rule applies to current dice.

        Joker rule applies when:
        1. Current dice form a Yahtzee (5 of a kind)
        2. Yahtzee category is already filled
        3. The corresponding upper section category is also filled
        """
        die_value = yahtzee_die_value(self.dice.values)
        if die_value is None:
            return False

        # Yahtzee must be filled
        if self.scores[Category.YAHTZEE] is None:
            return False

        # Corresponding upper category must be filled
        upper_cat = Category(die_value - 1)  # ONES=0, TWOS=1, etc.
        return self.scores[upper_cat] is not None

    def score_for_category(self, category: Category) -> int:
        """Get the score that would result from scoring current dice in category.

        Applies Joker rule if applicable.
        """
        if self._joker_applies():
            die_value = yahtzee_die_value(self.dice.values)
            upper_cat = Category(die_value - 1)
            return score_category_with_joker(
                self.dice.values,
                category,
                yahtzee_filled=True,
                upper_for_yahtzee_filled=self.scores[upper_cat] is not None,
            )
        return score_category(self.dice.values, category)

    def apply_score(self, category: Category) -> int:
        """Apply current dice to a category and return the score earned.

        Args:
            category: Category to score.

        Returns:
            Points earned (including any Yahtzee bonus).

        Raises:
            ValueError: If category is already filled.
        """
        if self.scores[category] is not None:
            raise ValueError(f"Category {category.name} is already filled")

        # Use Joker-aware scoring
        score = self.score_for_category(category)
        bonus = 0

        # Check for Yahtzee bonus
        if is_yahtzee(self.dice.values):
            # Yahtzee bonus only applies if Yahtzee category was already scored
            # with 50 points (not a zero)
            if self.scores[Category.YAHTZEE] == 50:
                bonus = YAHTZEE_BONUS_VALUE
                self.yahtzee_bonuses += 1

        self.scores[category] = score
        self.rolls_used = 0  # Reset for next turn

        return score + bonus

    def start_turn(self) -> None:
        """Start a new turn by rolling all dice."""
        self.dice.roll_all()
        self.rolls_used = 1

    def reroll(self, keep_mask: Sequence[bool]) -> None:
        """Reroll dice not in keep mask.

        Args:
            keep_mask: Boolean mask of dice to keep.

        Raises:
            ValueError: If no rerolls remaining.
        """
        if not self.can_roll:
            raise ValueError("No rolls remaining this turn")

        self.dice.reroll(keep_mask)
        self.rolls_used += 1

    def get_state_key(self) -> tuple:
        """Get a hashable key representing this state for memoization.

        Returns:
            Tuple that can be used as dict key.
        """
        filled_mask = tuple(1 if self.scores[c] is not None else 0 for c in ALL_CATEGORIES)
        return (
            self.dice.sorted_values,
            self.rolls_used,
            filled_mask,
            self.upper_score,
            self.yahtzee_bonuses,
        )

    def get_scorecard_state(self) -> int:
        """Get a bitmask of filled categories.

        Returns:
            Integer where bit i is set if category i is filled.
        """
        mask = 0
        for cat in ALL_CATEGORIES:
            if self.scores[cat] is not None:
                mask |= (1 << cat.value)
        return mask

    def categories_remaining(self) -> int:
        """Get number of unfilled categories."""
        return sum(1 for c in ALL_CATEGORIES if self.scores[c] is None)

    def __repr__(self) -> str:
        filled = [c.name for c in self.filled_categories]
        return (
            f"GameState(dice={self.dice}, rolls_used={self.rolls_used}, "
            f"filled={filled}, score={self.total_score})"
        )
