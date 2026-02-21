"""Tests for core Yahtzee game logic."""

import pytest
from yahtzee.core.constants import Category, UPPER_CATEGORIES, LOWER_CATEGORIES
from yahtzee.core.dice import Dice, keep_mask_from_int, keep_mask_to_int
from yahtzee.core.scoring import (
    score_category,
    score_upper,
    score_three_of_a_kind,
    score_four_of_a_kind,
    score_full_house,
    score_small_straight,
    score_large_straight,
    score_yahtzee,
    score_chance,
)
from yahtzee.core.state import GameState


class TestDice:
    def test_init_with_values(self):
        dice = Dice([1, 2, 3, 4, 5])
        assert dice.values == (1, 2, 3, 4, 5)

    def test_init_without_values(self):
        dice = Dice()
        assert dice.values == (0, 0, 0, 0, 0)

    def test_roll_all(self):
        dice = Dice()
        dice.roll_all()
        assert all(1 <= v <= 6 for v in dice.values)

    def test_reroll(self):
        dice = Dice([1, 1, 1, 1, 1])
        # Keep first two dice
        dice.reroll([True, True, False, False, False])
        assert dice.values[0] == 1
        assert dice.values[1] == 1
        # Rerolled dice may or may not have changed

    def test_sorted_values(self):
        dice = Dice([5, 3, 1, 4, 2])
        assert dice.sorted_values == (1, 2, 3, 4, 5)

    def test_counts(self):
        dice = Dice([1, 1, 2, 2, 2])
        counts = dice.counts()
        assert counts[1] == 2
        assert counts[2] == 3
        assert counts[3] == 0

    def test_sum(self):
        dice = Dice([1, 2, 3, 4, 5])
        assert dice.sum() == 15


class TestKeepMask:
    def test_keep_mask_from_int(self):
        assert keep_mask_from_int(0) == (False, False, False, False, False)
        assert keep_mask_from_int(31) == (True, True, True, True, True)
        assert keep_mask_from_int(1) == (True, False, False, False, False)
        assert keep_mask_from_int(5) == (True, False, True, False, False)

    def test_keep_mask_to_int(self):
        assert keep_mask_to_int([False, False, False, False, False]) == 0
        assert keep_mask_to_int([True, True, True, True, True]) == 31
        assert keep_mask_to_int([True, False, False, False, False]) == 1
        assert keep_mask_to_int([True, False, True, False, False]) == 5


class TestScoring:
    def test_score_ones(self):
        assert score_upper([1, 1, 2, 3, 4], 1) == 2
        assert score_upper([2, 3, 4, 5, 6], 1) == 0
        assert score_upper([1, 1, 1, 1, 1], 1) == 5

    def test_score_twos(self):
        assert score_upper([1, 2, 2, 3, 4], 2) == 4
        assert score_upper([1, 3, 4, 5, 6], 2) == 0

    def test_score_three_of_a_kind(self):
        assert score_three_of_a_kind([3, 3, 3, 4, 5]) == 18
        assert score_three_of_a_kind([1, 2, 3, 4, 5]) == 0
        assert score_three_of_a_kind([6, 6, 6, 6, 6]) == 30

    def test_score_four_of_a_kind(self):
        assert score_four_of_a_kind([3, 3, 3, 3, 5]) == 17
        assert score_four_of_a_kind([3, 3, 3, 4, 5]) == 0
        assert score_four_of_a_kind([6, 6, 6, 6, 6]) == 30

    def test_score_full_house(self):
        assert score_full_house([2, 2, 3, 3, 3]) == 25
        assert score_full_house([1, 1, 1, 2, 2]) == 25
        assert score_full_house([1, 2, 3, 4, 5]) == 0
        # Yahtzee is NOT a full house (5 of a kind != 3+2)
        # Joker rule allowing Yahtzee as full house is handled at game level
        assert score_full_house([3, 3, 3, 3, 3]) == 0

    def test_score_small_straight(self):
        assert score_small_straight([1, 2, 3, 4, 6]) == 30
        assert score_small_straight([2, 3, 4, 5, 5]) == 30
        assert score_small_straight([1, 3, 4, 5, 6]) == 30
        assert score_small_straight([1, 1, 2, 3, 4]) == 30
        assert score_small_straight([1, 2, 2, 3, 5]) == 0

    def test_score_large_straight(self):
        assert score_large_straight([1, 2, 3, 4, 5]) == 40
        assert score_large_straight([2, 3, 4, 5, 6]) == 40
        assert score_large_straight([1, 2, 3, 4, 6]) == 0

    def test_score_yahtzee(self):
        assert score_yahtzee([5, 5, 5, 5, 5]) == 50
        assert score_yahtzee([1, 1, 1, 1, 1]) == 50
        assert score_yahtzee([1, 1, 1, 1, 2]) == 0

    def test_score_chance(self):
        assert score_chance([1, 2, 3, 4, 5]) == 15
        assert score_chance([6, 6, 6, 6, 6]) == 30

    def test_score_category(self):
        dice = [1, 1, 1, 2, 3]
        assert score_category(dice, Category.ONES) == 3
        assert score_category(dice, Category.TWOS) == 2
        assert score_category(dice, Category.THREE_OF_A_KIND) == 8
        assert score_category(dice, Category.CHANCE) == 8


class TestGameState:
    def test_initial_state(self):
        state = GameState()
        assert state.rolls_used == 0
        assert len(state.available_categories) == 13
        assert len(state.filled_categories) == 0
        assert state.total_score == 0

    def test_start_turn(self):
        state = GameState()
        state.start_turn()
        assert state.rolls_used == 1
        assert all(1 <= v <= 6 for v in state.dice.values)

    def test_apply_score(self):
        state = GameState()
        state.dice = Dice([1, 1, 1, 2, 3])
        state.rolls_used = 1

        score = state.apply_score(Category.ONES)
        assert score == 3
        assert state.scores[Category.ONES] == 3
        assert Category.ONES in state.filled_categories
        assert state.rolls_used == 0  # Reset for next turn

    def test_upper_bonus(self):
        state = GameState()
        # Fill upper section with enough points for bonus
        state.scores[Category.ONES] = 3
        state.scores[Category.TWOS] = 6
        state.scores[Category.THREES] = 9
        state.scores[Category.FOURS] = 12
        state.scores[Category.FIVES] = 15
        state.scores[Category.SIXES] = 18

        assert state.upper_score == 63
        assert state.upper_bonus == 35

    def test_no_upper_bonus(self):
        state = GameState()
        state.scores[Category.ONES] = 1
        state.scores[Category.TWOS] = 2

        assert state.upper_bonus == 0

    def test_game_over(self):
        state = GameState()
        assert not state.is_game_over

        for cat in Category:
            state.scores[cat] = 0

        assert state.is_game_over

    def test_scorecard_state_bitmask(self):
        state = GameState()
        assert state.get_scorecard_state() == 0

        state.scores[Category.ONES] = 3
        assert state.get_scorecard_state() == 1

        state.scores[Category.TWOS] = 6
        assert state.get_scorecard_state() == 3  # 0b11


class TestCategories:
    def test_upper_categories(self):
        assert len(UPPER_CATEGORIES) == 6
        assert Category.ONES in UPPER_CATEGORIES
        assert Category.SIXES in UPPER_CATEGORIES
        assert Category.YAHTZEE not in UPPER_CATEGORIES

    def test_lower_categories(self):
        assert len(LOWER_CATEGORIES) == 7
        assert Category.THREE_OF_A_KIND in LOWER_CATEGORIES
        assert Category.YAHTZEE in LOWER_CATEGORIES
        assert Category.ONES not in LOWER_CATEGORIES


class TestJokerRule:
    """Tests for Yahtzee Joker rule.

    Joker rule applies when:
    1. Current dice form a Yahtzee (5 of a kind)
    2. Yahtzee category is already filled (with 50 or 0)
    3. The corresponding upper section category is also filled

    When Joker applies, lower section categories get forced scores:
    - Full House: 25
    - Small Straight: 30
    - Large Straight: 40
    - 3/4 of a Kind, Chance: sum of dice
    """

    def _create_joker_state(self, yahtzee_value: int) -> GameState:
        """Create a game state where Joker rule applies for a Yahtzee of given value."""
        state = GameState()
        state.dice = Dice([yahtzee_value] * 5)
        state.rolls_used = 1
        # Fill Yahtzee category with 50 (scored a previous Yahtzee)
        state.scores[Category.YAHTZEE] = 50
        # Fill the corresponding upper category
        upper_cat = Category(yahtzee_value - 1)  # ONES=0, TWOS=1, etc.
        state.scores[upper_cat] = yahtzee_value * 5
        return state

    def test_joker_full_house(self):
        """Yahtzee scores 25 as Full House when Joker applies."""
        state = self._create_joker_state(4)  # Yahtzee of 4s
        assert state.score_for_category(Category.FULL_HOUSE) == 25

    def test_joker_small_straight(self):
        """Yahtzee scores 30 as Small Straight when Joker applies."""
        state = self._create_joker_state(3)  # Yahtzee of 3s
        assert state.score_for_category(Category.SMALL_STRAIGHT) == 30

    def test_joker_large_straight(self):
        """Yahtzee scores 40 as Large Straight when Joker applies."""
        state = self._create_joker_state(5)  # Yahtzee of 5s
        assert state.score_for_category(Category.LARGE_STRAIGHT) == 40

    def test_joker_three_of_a_kind(self):
        """Yahtzee scores sum of dice as Three of a Kind when Joker applies."""
        state = self._create_joker_state(6)  # Yahtzee of 6s
        assert state.score_for_category(Category.THREE_OF_A_KIND) == 30

    def test_joker_four_of_a_kind(self):
        """Yahtzee scores sum of dice as Four of a Kind when Joker applies."""
        state = self._create_joker_state(2)  # Yahtzee of 2s
        assert state.score_for_category(Category.FOUR_OF_A_KIND) == 10

    def test_joker_chance(self):
        """Yahtzee scores sum of dice as Chance when Joker applies."""
        state = self._create_joker_state(1)  # Yahtzee of 1s
        assert state.score_for_category(Category.CHANCE) == 5

    def test_no_joker_yahtzee_not_filled(self):
        """Joker doesn't apply when Yahtzee category is not filled."""
        state = GameState()
        state.dice = Dice([4, 4, 4, 4, 4])
        state.rolls_used = 1
        # Yahtzee NOT filled - scoring normally
        # Full house requires 3+2, Yahtzee (5 of kind) doesn't qualify
        assert state.score_for_category(Category.FULL_HOUSE) == 0
        # Small/Large straight require consecutive values
        assert state.score_for_category(Category.SMALL_STRAIGHT) == 0
        assert state.score_for_category(Category.LARGE_STRAIGHT) == 0

    def test_no_joker_upper_not_filled(self):
        """Joker doesn't apply when corresponding upper category is not filled."""
        state = GameState()
        state.dice = Dice([3, 3, 3, 3, 3])
        state.rolls_used = 1
        # Yahtzee is filled
        state.scores[Category.YAHTZEE] = 50
        # But THREES is NOT filled - Joker doesn't apply
        # Must score in the corresponding upper section first
        assert state.score_for_category(Category.FULL_HOUSE) == 0
        assert state.score_for_category(Category.LARGE_STRAIGHT) == 0

    def test_yahtzee_bonus_with_joker(self):
        """Yahtzee bonus (100 pts) is earned when scoring with Joker."""
        state = self._create_joker_state(5)  # Yahtzee of 5s

        # Score as Full House with Joker - should get 25 + 100 bonus
        score = state.apply_score(Category.FULL_HOUSE)
        assert score == 125  # 25 (full house) + 100 (yahtzee bonus)
        assert state.yahtzee_bonuses == 1
        assert state.scores[Category.FULL_HOUSE] == 25

    def test_no_yahtzee_bonus_if_yahtzee_was_zero(self):
        """No Yahtzee bonus if Yahtzee category was scored as 0."""
        state = GameState()
        state.dice = Dice([6, 6, 6, 6, 6])
        state.rolls_used = 1
        # Yahtzee was scored as 0 (missed it earlier)
        state.scores[Category.YAHTZEE] = 0
        # Upper category for 6s is filled
        state.scores[Category.SIXES] = 18

        # Joker applies for scoring, but no bonus since Yahtzee was 0
        score = state.apply_score(Category.FULL_HOUSE)
        assert score == 25  # Just the full house score, no bonus
        assert state.yahtzee_bonuses == 0

    def test_joker_upper_section_normal_scoring(self):
        """Upper section uses normal scoring even with Joker rule."""
        state = self._create_joker_state(4)  # Yahtzee of 4s, FOURS is filled

        # When Joker applies but we score in a different upper category,
        # we get 0 (no 4s in ONES category, for example)
        assert state.score_for_category(Category.ONES) == 0
        assert state.score_for_category(Category.TWOS) == 0
        # But if we had 4s and scored in FOURS (if it weren't filled),
        # we'd get 20. Since FOURS is filled in our test state, we test
        # a different Yahtzee value:
        state2 = GameState()
        state2.dice = Dice([3, 3, 3, 3, 3])
        state2.rolls_used = 1
        state2.scores[Category.YAHTZEE] = 50
        state2.scores[Category.FOURS] = 12  # Fill a different upper
        # THREES not filled, so Joker doesn't fully apply for lower section
        # but if we score in THREES, it's just normal scoring
        assert state2.score_for_category(Category.THREES) == 15
