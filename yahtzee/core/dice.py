"""Dice handling for Yahtzee."""

from __future__ import annotations

import random
from typing import Sequence

from .constants import NUM_DICE, NUM_SIDES


class Dice:
    """Represents the five dice in a Yahtzee game."""

    def __init__(self, values: Sequence[int] | None = None):
        """Initialize dice with optional values.

        Args:
            values: Optional initial dice values (1-6). If None, dice are unrolled.
        """
        if values is not None:
            if len(values) != NUM_DICE:
                raise ValueError(f"Must have exactly {NUM_DICE} dice values")
            if not all(1 <= v <= NUM_SIDES for v in values):
                raise ValueError(f"Dice values must be between 1 and {NUM_SIDES}")
            self._values = list(values)
        else:
            self._values = [0] * NUM_DICE

    @property
    def values(self) -> tuple[int, ...]:
        """Get the current dice values as a tuple."""
        return tuple(self._values)

    @property
    def sorted_values(self) -> tuple[int, ...]:
        """Get dice values sorted in ascending order."""
        return tuple(sorted(self._values))

    def roll_all(self, rng: random.Random | None = None) -> Dice:
        """Roll all five dice.

        Args:
            rng: Optional random number generator for reproducibility.

        Returns:
            Self for method chaining.
        """
        r = rng or random
        self._values = [r.randint(1, NUM_SIDES) for _ in range(NUM_DICE)]
        return self

    def reroll(self, keep_mask: Sequence[bool], rng: random.Random | None = None) -> Dice:
        """Reroll dice not marked as kept.

        Args:
            keep_mask: Boolean mask of length 5, True = keep, False = reroll.
            rng: Optional random number generator for reproducibility.

        Returns:
            Self for method chaining.
        """
        if len(keep_mask) != NUM_DICE:
            raise ValueError(f"Keep mask must have exactly {NUM_DICE} elements")

        r = rng or random
        for i in range(NUM_DICE):
            if not keep_mask[i]:
                self._values[i] = r.randint(1, NUM_SIDES)
        return self

    def reroll_indices(self, reroll_indices: Sequence[int], rng: random.Random | None = None) -> Dice:
        """Reroll dice at specific indices.

        Args:
            reroll_indices: Indices (0-4) of dice to reroll.
            rng: Optional random number generator for reproducibility.

        Returns:
            Self for method chaining.
        """
        keep_mask = [i not in reroll_indices for i in range(NUM_DICE)]
        return self.reroll(keep_mask, rng)

    def keep_indices(self, keep_indices: Sequence[int], rng: random.Random | None = None) -> Dice:
        """Keep dice at specific indices and reroll the rest.

        Args:
            keep_indices: Indices (0-4) of dice to keep.
            rng: Optional random number generator for reproducibility.

        Returns:
            Self for method chaining.
        """
        keep_mask = [i in keep_indices for i in range(NUM_DICE)]
        return self.reroll(keep_mask, rng)

    def counts(self) -> dict[int, int]:
        """Get count of each die value.

        Returns:
            Dict mapping die value (1-6) to count.
        """
        result = {i: 0 for i in range(1, NUM_SIDES + 1)}
        for v in self._values:
            result[v] += 1
        return result

    def count_list(self) -> list[int]:
        """Get counts as a list indexed by value-1.

        Returns:
            List of 6 counts, index 0 = count of 1s, etc.
        """
        counts = [0] * NUM_SIDES
        for v in self._values:
            counts[v - 1] += 1
        return counts

    def sum(self) -> int:
        """Get the sum of all dice values."""
        return sum(self._values)

    def copy(self) -> Dice:
        """Create a copy of this Dice object."""
        return Dice(self._values)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Dice):
            return NotImplemented
        return self._values == other._values

    def __hash__(self) -> int:
        return hash(self.sorted_values)

    def __repr__(self) -> str:
        return f"Dice({self._values})"

    def __str__(self) -> str:
        return f"[{', '.join(str(v) for v in self._values)}]"


def keep_mask_from_int(mask_int: int) -> tuple[bool, ...]:
    """Convert integer bitmask to boolean keep mask.

    Args:
        mask_int: Integer 0-31 representing which dice to keep.

    Returns:
        Tuple of 5 booleans.
    """
    return tuple(bool(mask_int & (1 << i)) for i in range(NUM_DICE))


def keep_mask_to_int(keep_mask: Sequence[bool]) -> int:
    """Convert boolean keep mask to integer bitmask.

    Args:
        keep_mask: Sequence of 5 booleans.

    Returns:
        Integer 0-31.
    """
    result = 0
    for i, keep in enumerate(keep_mask):
        if keep:
            result |= (1 << i)
    return result
