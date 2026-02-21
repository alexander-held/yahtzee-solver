"""Simulation mode for Yahtzee - run AI games and gather statistics."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table
from rich import box

from ..core.constants import Category
from ..core.state import GameState
from ..solver.optimal_play import OptimalPlayer


@dataclass
class GameResult:
    """Result of a single simulated game."""

    final_score: int
    upper_score: int
    upper_bonus: int
    lower_score: int
    yahtzee_bonuses: int
    yahtzee_count: int  # Number of Yahtzees rolled
    category_scores: dict[Category, int] = field(default_factory=dict)


@dataclass
class SimulationStats:
    """Aggregate statistics from multiple simulated games."""

    num_games: int = 0
    scores: list[int] = field(default_factory=list)

    @property
    def mean_score(self) -> float:
        if not self.scores:
            return 0.0
        return sum(self.scores) / len(self.scores)

    @property
    def min_score(self) -> int:
        return min(self.scores) if self.scores else 0

    @property
    def max_score(self) -> int:
        return max(self.scores) if self.scores else 0

    @property
    def std_dev(self) -> float:
        if len(self.scores) < 2:
            return 0.0
        mean = self.mean_score
        variance = sum((s - mean) ** 2 for s in self.scores) / len(self.scores)
        return variance ** 0.5

    def percentile(self, p: float) -> int:
        """Get the p-th percentile score."""
        if not self.scores:
            return 0
        sorted_scores = sorted(self.scores)
        idx = int(len(sorted_scores) * p / 100)
        idx = max(0, min(len(sorted_scores) - 1, idx))
        return sorted_scores[idx]


class Simulator:
    """Simulates Yahtzee games with various strategies."""

    def __init__(
        self,
        console: Console | None = None,
        seed: int | None = None,
    ):
        """Initialize the simulator.

        Args:
            console: Optional Rich console for output.
            seed: Random seed for reproducibility.
        """
        self.console = console or Console()
        self.rng = random.Random(seed)
        self._optimal_player: OptimalPlayer | None = None
        self._solver_progress: Progress | None = None
        self._solver_task_id = None

    def _solver_progress_callback(self, current: int, total: int, message: str) -> None:
        """Callback for solver initialization progress."""
        if self._solver_progress is not None and self._solver_task_id is not None:
            # Update the progress bar
            if total > 0:
                self._solver_progress.update(self._solver_task_id, completed=current, total=total, description=message)

    @property
    def optimal_player(self) -> OptimalPlayer:
        """Get the optimal player, initializing with progress display if needed."""
        if self._optimal_player is None:
            # Create player with progress callback
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                console=self.console,
            ) as progress:
                self._solver_progress = progress
                self._solver_task_id = progress.add_task("Initializing solver...", total=13)

                self._optimal_player = OptimalPlayer(
                    verbose=False,
                    progress_callback=self._solver_progress_callback
                )
                self._optimal_player.ensure_initialized()

                self._solver_progress = None
                self._solver_task_id = None

        return self._optimal_player

    def simulate_game_optimal(self) -> GameResult:
        """Simulate a single game with optimal play.

        Returns:
            GameResult with the outcome.
        """
        state = GameState()
        yahtzee_count = 0

        while not state.is_game_over:
            # Start turn
            state.dice.roll_all(self.rng)
            state.rolls_used = 1

            # Make optimal decisions
            while True:
                decision = self.optimal_player.get_decision(state)

                if decision.action_type == "score":
                    # Check for Yahtzee
                    if len(set(state.dice.values)) == 1:
                        yahtzee_count += 1

                    state.apply_score(decision.category)
                    break
                else:
                    # Reroll
                    if decision.keep_mask:
                        actual_keep = self.optimal_player.apply_keep_mask_to_actual_dice(
                            state.dice.sorted_values,
                            state.dice.values,
                            decision.keep_mask,
                        )
                        state.reroll(actual_keep)
                    else:
                        state.reroll((False,) * 5)

        return GameResult(
            final_score=state.total_score,
            upper_score=state.upper_score,
            upper_bonus=state.upper_bonus,
            lower_score=state.lower_score,
            yahtzee_bonuses=state.yahtzee_bonuses,
            yahtzee_count=yahtzee_count,
            category_scores={cat: state.scores[cat] or 0 for cat in Category},
        )

    def simulate_game_random(self) -> GameResult:
        """Simulate a single game with random play.

        Returns:
            GameResult with the outcome.
        """
        state = GameState()
        yahtzee_count = 0

        while not state.is_game_over:
            # Start turn
            state.dice.roll_all(self.rng)
            state.rolls_used = 1

            # Random number of rerolls (0-2)
            num_rerolls = self.rng.randint(0, 2)

            for _ in range(num_rerolls):
                # Random keep pattern
                keep_mask = tuple(self.rng.choice([True, False]) for _ in range(5))
                state.reroll(keep_mask)

            # Random available category
            available = state.available_categories
            category = self.rng.choice(available)

            if len(set(state.dice.values)) == 1:
                yahtzee_count += 1

            state.apply_score(category)

        return GameResult(
            final_score=state.total_score,
            upper_score=state.upper_score,
            upper_bonus=state.upper_bonus,
            lower_score=state.lower_score,
            yahtzee_bonuses=state.yahtzee_bonuses,
            yahtzee_count=yahtzee_count,
            category_scores={cat: state.scores[cat] or 0 for cat in Category},
        )

    def run_simulation(
        self,
        num_games: int = 1000,
        strategy: str = "optimal",
        show_progress: bool = True,
    ) -> SimulationStats:
        """Run multiple simulated games.

        Args:
            num_games: Number of games to simulate.
            strategy: "optimal" or "random".
            show_progress: Whether to show a progress bar.

        Returns:
            SimulationStats with aggregate results.
        """
        stats = SimulationStats(num_games=num_games)

        simulate_fn = (
            self.simulate_game_optimal if strategy == "optimal" else self.simulate_game_random
        )

        if show_progress:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                console=self.console,
            ) as progress:
                task = progress.add_task(
                    f"Simulating {num_games} games ({strategy})...", total=num_games
                )

                for _ in range(num_games):
                    result = simulate_fn()
                    stats.scores.append(result.final_score)
                    progress.update(task, advance=1)
        else:
            for _ in range(num_games):
                result = simulate_fn()
                stats.scores.append(result.final_score)

        return stats

    def display_stats(self, stats: SimulationStats, strategy: str = "optimal") -> None:
        """Display simulation statistics.

        Args:
            stats: Statistics to display.
            strategy: Strategy name for display.
        """
        self.console.print()
        self.console.print(f"[bold cyan]Simulation Results ({strategy.title()} Play)[/bold cyan]")
        self.console.print(f"Games simulated: {stats.num_games}")
        self.console.print()

        table = Table(box=box.ROUNDED)
        table.add_column("Statistic", style="cyan")
        table.add_column("Value", justify="right")

        table.add_row("Mean Score", f"{stats.mean_score:.1f}")
        table.add_row("Std Deviation", f"{stats.std_dev:.1f}")
        table.add_row("Minimum", str(stats.min_score))
        table.add_row("Maximum", str(stats.max_score))
        table.add_row("25th Percentile", str(stats.percentile(25)))
        table.add_row("Median (50th)", str(stats.percentile(50)))
        table.add_row("75th Percentile", str(stats.percentile(75)))
        table.add_row("90th Percentile", str(stats.percentile(90)))

        self.console.print(table)

        # Score distribution
        self.console.print()
        self.console.print("[bold]Score Distribution:[/bold]")

        buckets = [0, 100, 150, 200, 250, 300, 350, 400]
        for i in range(len(buckets) - 1):
            low, high = buckets[i], buckets[i + 1]
            count = sum(1 for s in stats.scores if low <= s < high)
            pct = count / stats.num_games * 100
            bar = "#" * int(pct / 2)
            self.console.print(f"  {low:3d}-{high:3d}: {bar} ({pct:.1f}%)")

        count_400_plus = sum(1 for s in stats.scores if s >= 400)
        pct = count_400_plus / stats.num_games * 100
        bar = "#" * int(pct / 2)
        self.console.print(f"  400+   : {bar} ({pct:.1f}%)")

    def compare_strategies(
        self,
        num_games: int = 1000,
    ) -> None:
        """Compare optimal and random strategies.

        Args:
            num_games: Number of games per strategy.
        """
        self.console.print("[bold cyan]Strategy Comparison[/bold cyan]")
        self.console.print()

        # Run simulations
        optimal_stats = self.run_simulation(num_games, "optimal")
        random_stats = self.run_simulation(num_games, "random")

        # Display comparison
        table = Table(title="Strategy Comparison", box=box.ROUNDED)
        table.add_column("Metric", style="cyan")
        table.add_column("Optimal", justify="right", style="green")
        table.add_column("Random", justify="right", style="yellow")
        table.add_column("Difference", justify="right")

        metrics = [
            ("Mean Score", optimal_stats.mean_score, random_stats.mean_score),
            ("Std Deviation", optimal_stats.std_dev, random_stats.std_dev),
            ("Minimum", float(optimal_stats.min_score), float(random_stats.min_score)),
            ("Maximum", float(optimal_stats.max_score), float(random_stats.max_score)),
            ("Median", float(optimal_stats.percentile(50)), float(random_stats.percentile(50))),
        ]

        for name, opt_val, rand_val in metrics:
            diff = opt_val - rand_val
            diff_str = f"+{diff:.1f}" if diff > 0 else f"{diff:.1f}"
            table.add_row(name, f"{opt_val:.1f}", f"{rand_val:.1f}", diff_str)

        self.console.print(table)


def run_simulation(
    num_games: int = 1000,
    strategy: str = "optimal",
    compare: bool = False,
    seed: int | None = None,
) -> None:
    """Convenience function to run simulations.

    Args:
        num_games: Number of games to simulate.
        strategy: Strategy to use ("optimal" or "random").
        compare: Whether to compare optimal vs random.
        seed: Random seed for reproducibility.
    """
    simulator = Simulator(seed=seed)

    if compare:
        simulator.compare_strategies(num_games)
    else:
        stats = simulator.run_simulation(num_games, strategy)
        simulator.display_stats(stats, strategy)
