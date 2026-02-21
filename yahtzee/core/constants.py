"""Constants for Yahtzee game."""

from enum import IntEnum


class Category(IntEnum):
    """Yahtzee scoring categories."""

    # Upper section
    ONES = 0
    TWOS = 1
    THREES = 2
    FOURS = 3
    FIVES = 4
    SIXES = 5

    # Lower section
    THREE_OF_A_KIND = 6
    FOUR_OF_A_KIND = 7
    FULL_HOUSE = 8
    SMALL_STRAIGHT = 9
    LARGE_STRAIGHT = 10
    YAHTZEE = 11
    CHANCE = 12


UPPER_CATEGORIES = [
    Category.ONES,
    Category.TWOS,
    Category.THREES,
    Category.FOURS,
    Category.FIVES,
    Category.SIXES,
]

LOWER_CATEGORIES = [
    Category.THREE_OF_A_KIND,
    Category.FOUR_OF_A_KIND,
    Category.FULL_HOUSE,
    Category.SMALL_STRAIGHT,
    Category.LARGE_STRAIGHT,
    Category.YAHTZEE,
    Category.CHANCE,
]

ALL_CATEGORIES = list(Category)

CATEGORY_NAMES = {
    Category.ONES: "Ones",
    Category.TWOS: "Twos",
    Category.THREES: "Threes",
    Category.FOURS: "Fours",
    Category.FIVES: "Fives",
    Category.SIXES: "Sixes",
    Category.THREE_OF_A_KIND: "Three of a Kind",
    Category.FOUR_OF_A_KIND: "Four of a Kind",
    Category.FULL_HOUSE: "Full House",
    Category.SMALL_STRAIGHT: "Small Straight",
    Category.LARGE_STRAIGHT: "Large Straight",
    Category.YAHTZEE: "Yahtzee",
    Category.CHANCE: "Chance",
}

# Upper section bonus threshold and value
UPPER_BONUS_THRESHOLD = 63
UPPER_BONUS_VALUE = 35

# Yahtzee bonus value (for additional Yahtzees after first)
YAHTZEE_BONUS_VALUE = 100

# Number of dice
NUM_DICE = 5

# Number of sides on each die
NUM_SIDES = 6

# Maximum number of rolls per turn (initial + 2 rerolls)
MAX_ROLLS = 3

# Number of categories
NUM_CATEGORIES = 13

# Fixed scores
FULL_HOUSE_SCORE = 25
SMALL_STRAIGHT_SCORE = 30
LARGE_STRAIGHT_SCORE = 40
YAHTZEE_SCORE = 50
