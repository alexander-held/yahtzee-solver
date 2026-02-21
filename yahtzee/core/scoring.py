"""Scoring functions for Yahtzee categories."""

from __future__ import annotations

from functools import partial
from typing import Sequence

from .constants import (
    Category,
    FULL_HOUSE_SCORE,
    SMALL_STRAIGHT_SCORE,
    LARGE_STRAIGHT_SCORE,
    YAHTZEE_SCORE,
    NUM_SIDES,
)


def score_upper(dice: Sequence[int], target: int) -> int:
    """Score for any upper section category.

    Args:
        dice: Sequence of 5 dice values.
        target: The target number (1-6).

    Returns:
        Sum of dice matching the target.
    """
    return sum(d for d in dice if d == target)


def _get_counts(dice: Sequence[int]) -> list[int]:
    """Get count of each die value."""
    counts = [0] * NUM_SIDES
    for d in dice:
        counts[d - 1] += 1
    return counts


def score_three_of_a_kind(dice: Sequence[int]) -> int:
    """Score for Three of a Kind: sum of all dice if 3+ of same value, else 0."""
    counts = _get_counts(dice)
    if max(counts) >= 3:
        return sum(dice)
    return 0


def score_four_of_a_kind(dice: Sequence[int]) -> int:
    """Score for Four of a Kind: sum of all dice if 4+ of same value, else 0."""
    counts = _get_counts(dice)
    if max(counts) >= 4:
        return sum(dice)
    return 0


def score_full_house(dice: Sequence[int]) -> int:
    """Score for Full House: 25 if 3 of one kind and 2 of another, else 0.

    Note: Use score_category_with_joker() for Joker rule handling.
    """
    counts = _get_counts(dice)
    sorted_counts = sorted(counts, reverse=True)
    # Full house: exactly 3 of one kind and 2 of another
    if sorted_counts[0] == 3 and sorted_counts[1] == 2:
        return FULL_HOUSE_SCORE
    return 0


def score_small_straight(dice: Sequence[int]) -> int:
    """Score for Small Straight: 30 if 4 consecutive values, else 0."""
    unique = set(dice)
    # Possible small straights: 1-2-3-4, 2-3-4-5, 3-4-5-6
    small_straights = [
        {1, 2, 3, 4},
        {2, 3, 4, 5},
        {3, 4, 5, 6},
    ]
    for straight in small_straights:
        if straight.issubset(unique):
            return SMALL_STRAIGHT_SCORE
    return 0


def score_large_straight(dice: Sequence[int]) -> int:
    """Score for Large Straight: 40 if 5 consecutive values, else 0."""
    sorted_dice = sorted(dice)
    # Possible large straights: 1-2-3-4-5, 2-3-4-5-6
    if sorted_dice == [1, 2, 3, 4, 5] or sorted_dice == [2, 3, 4, 5, 6]:
        return LARGE_STRAIGHT_SCORE
    return 0


def score_yahtzee(dice: Sequence[int]) -> int:
    """Score for Yahtzee: 50 if all 5 dice are the same, else 0."""
    if len(set(dice)) == 1:
        return YAHTZEE_SCORE
    return 0


def score_chance(dice: Sequence[int]) -> int:
    """Score for Chance: sum of all dice."""
    return sum(dice)


# Mapping from category to scoring function
_SCORING_FUNCTIONS = {
    Category.ONES: partial(score_upper, target=1),
    Category.TWOS: partial(score_upper, target=2),
    Category.THREES: partial(score_upper, target=3),
    Category.FOURS: partial(score_upper, target=4),
    Category.FIVES: partial(score_upper, target=5),
    Category.SIXES: partial(score_upper, target=6),
    Category.THREE_OF_A_KIND: score_three_of_a_kind,
    Category.FOUR_OF_A_KIND: score_four_of_a_kind,
    Category.FULL_HOUSE: score_full_house,
    Category.SMALL_STRAIGHT: score_small_straight,
    Category.LARGE_STRAIGHT: score_large_straight,
    Category.YAHTZEE: score_yahtzee,
    Category.CHANCE: score_chance,
}


def score_category(dice: Sequence[int], category: Category) -> int:
    """Score dice for a given category.

    Args:
        dice: Sequence of 5 dice values (1-6).
        category: The category to score.

    Returns:
        The score for that category.
    """
    return _SCORING_FUNCTIONS[category](dice)


def score_lower(dice: Sequence[int], category: Category) -> int:
    """Score dice for a lower section category.

    Args:
        dice: Sequence of 5 dice values (1-6).
        category: A lower section category.

    Returns:
        The score for that category.
    """
    if category.value < 6:
        raise ValueError(f"Category {category} is not a lower section category")
    return _SCORING_FUNCTIONS[category](dice)


def is_yahtzee(dice: Sequence[int]) -> bool:
    """Check if dice form a Yahtzee (all same value)."""
    return len(set(dice)) == 1


def get_all_scores(dice: Sequence[int]) -> dict[Category, int]:
    """Get scores for all categories.

    Args:
        dice: Sequence of 5 dice values.

    Returns:
        Dict mapping each category to its score.
    """
    return {cat: score_category(dice, cat) for cat in Category}


def yahtzee_die_value(dice: Sequence[int]) -> int | None:
    """Get the die value of a Yahtzee, or None if not a Yahtzee.

    Args:
        dice: Sequence of 5 dice values.

    Returns:
        The die value (1-6) if all dice are the same, None otherwise.
    """
    if len(set(dice)) == 1:
        return dice[0]
    return None


def joker_score(dice: Sequence[int], category: Category) -> int:
    """Get the Joker score for a category when Joker rule applies.

    The Joker rule allows a Yahtzee to score in any lower section category
    with forced scores when the Yahtzee box is filled and the corresponding
    upper section box is also filled.

    Args:
        dice: Sequence of 5 dice values (must be a Yahtzee).
        category: The category to score.

    Returns:
        The Joker score for that category.
    """
    # Upper section: normal scoring (sum of matching dice)
    if category.value < 6:
        return score_category(dice, category)

    # Lower section Joker scores
    if category == Category.THREE_OF_A_KIND:
        return sum(dice)
    elif category == Category.FOUR_OF_A_KIND:
        return sum(dice)
    elif category == Category.FULL_HOUSE:
        return FULL_HOUSE_SCORE  # 25
    elif category == Category.SMALL_STRAIGHT:
        return SMALL_STRAIGHT_SCORE  # 30
    elif category == Category.LARGE_STRAIGHT:
        return LARGE_STRAIGHT_SCORE  # 40
    elif category == Category.YAHTZEE:
        return YAHTZEE_SCORE  # 50
    elif category == Category.CHANCE:
        return sum(dice)

    return 0


def score_category_with_joker(
    dice: Sequence[int],
    category: Category,
    yahtzee_filled: bool,
    upper_for_yahtzee_filled: bool,
) -> int:
    """Score dice for a category, applying Joker rule if applicable.

    The Joker rule applies when:
    1. The dice form a Yahtzee (5 of a kind)
    2. The Yahtzee category is already filled
    3. The corresponding upper section category for the Yahtzee value is filled

    Args:
        dice: Sequence of 5 dice values (1-6).
        category: The category to score.
        yahtzee_filled: Whether the Yahtzee category is already filled.
        upper_for_yahtzee_filled: Whether the upper category matching the
            Yahtzee value is filled (e.g., Threes for [3,3,3,3,3]).

    Returns:
        The score for that category.
    """
    # Check if Joker rule applies
    if is_yahtzee(dice) and yahtzee_filled and upper_for_yahtzee_filled:
        return joker_score(dice, category)

    # Normal scoring
    return score_category(dice, category)
