"""CLI entry point for Yahtzee."""

import click
from rich.console import Console

console = Console()


@click.group()
@click.version_option(version="0.1.0", prog_name="yahtzee")
def main():
    """Yahtzee - Optimal play calculator and game.

    Play Yahtzee with optimal move recommendations, get advice for
    any game state, or simulate games with different strategies.
    """
    pass


@main.command()
@click.option(
    "-n", "--games",
    default=100,
    type=int,
    help="Number of games to simulate (default: 100)",
)
@click.option(
    "-s", "--strategy",
    type=click.Choice(["optimal", "random"]),
    default="optimal",
    help="Strategy to use (default: optimal)",
)
@click.option(
    "--compare",
    is_flag=True,
    help="Compare optimal vs random strategies",
)
@click.option(
    "--seed",
    type=int,
    default=None,
    help="Random seed for reproducibility",
)
def simulate(games: int, strategy: str, compare: bool, seed: int | None):
    """Simulate Yahtzee games and show statistics.

    Run multiple games with optimal or random play to see
    expected score distributions.

    Examples:

        yahtzee simulate -n 1000

        yahtzee simulate --compare -n 500

        yahtzee simulate -s random -n 100
    """
    from .modes.simulation import Simulator

    simulator = Simulator(seed=seed)

    if compare:
        simulator.compare_strategies(games)
    else:
        stats = simulator.run_simulation(games, strategy)
        simulator.display_stats(stats, strategy)


@main.command()
def tui():
    """Play Yahtzee in a Textual terminal UI.

    A rich interactive terminal interface with clickable dice,
    keyboard shortcuts, and real-time optimal play hints.

    You can either roll dice randomly (R) or enter dice values
    manually to track a physical game.

    Controls:
        R - Roll dice randomly
        S - Score selected category
        N - New game
        1-5 - Toggle keeping that die
        Q - Quit

    Or type dice values (e.g., "12345") and press Enter.
    """
    from .ui.tui import run_tui

    run_tui()


if __name__ == "__main__":
    main()
