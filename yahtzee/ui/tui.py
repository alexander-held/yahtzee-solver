"""Textual TUI for Yahtzee."""

from __future__ import annotations

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, Center
from textual.screen import Screen
from textual.widgets import Button, Static, Header, Footer, Label, DataTable, Input, ProgressBar
from textual.binding import Binding
from textual.message import Message
from textual.validation import Validator, ValidationResult

from ..core.constants import Category, CATEGORY_NAMES, NUM_DICE
from ..core.state import GameState
from ..core.dice import Dice
from ..core.scoring import score_category
from ..solver.optimal_play import OptimalPlayer, Decision


# ASCII dice faces for display
DICE_FACES = {
    0: ["┌───────┐", "│       │", "│       │", "│       │", "└───────┘"],  # Placeholder
    1: ["┌───────┐", "│       │", "│   ●   │", "│       │", "└───────┘"],
    2: ["┌───────┐", "│ ●     │", "│       │", "│     ● │", "└───────┘"],
    3: ["┌───────┐", "│ ●     │", "│   ●   │", "│     ● │", "└───────┘"],
    4: ["┌───────┐", "│ ●   ● │", "│       │", "│ ●   ● │", "└───────┘"],
    5: ["┌───────┐", "│ ●   ● │", "│   ●   │", "│ ●   ● │", "└───────┘"],
    6: ["┌───────┐", "│ ●   ● │", "│ ●   ● │", "│ ●   ● │", "└───────┘"],
}


class DiceValidator(Validator):
    """Validates dice input (5 digits, each 1-6)."""

    def validate(self, value: str) -> ValidationResult:
        digits = value.replace(" ", "").replace(",", "")
        if not digits:
            return self.failure("Enter 5 dice values (1-6)")
        if not digits.isdigit():
            return self.failure("Enter only digits 1-6")
        if len(digits) != 5:
            return self.failure(f"Need exactly 5 dice, got {len(digits)}")
        if not all(c in "123456" for c in digits):
            return self.failure("Each die must be 1-6")
        return self.success()


class DieWidget(Static):
    """A single die that can be clicked to toggle keep status."""

    DEFAULT_CSS = """
    DieWidget {
        width: 11;
        height: 8;
        content-align: center middle;
        border: tall transparent;
    }
    DieWidget.kept {
        background: $success-darken-2;
    }
    DieWidget.recommended {
        border: tall $warning;
    }
    """

    def __init__(self, index: int, value: int = 0, kept: bool = False) -> None:
        super().__init__(id=f"die-{index}")
        self.die_index = index
        self.die_value = value
        self.kept = kept
        self.recommended = False

    def compose(self) -> ComposeResult:
        yield Static(self._render_die(), id=f"die-face-{self.die_index}")

    def _render_die(self) -> str:
        lines = DICE_FACES.get(self.die_value, DICE_FACES[0])
        status = "[KEEP]" if self.kept else f"  {self.die_index + 1}  "
        return "\n".join(lines) + f"\n  {status}  "

    def update_die(self, value: int, kept: bool = False, recommended: bool = False) -> None:
        self.die_value = value
        self.kept = kept
        self.recommended = recommended
        self.set_class(kept, "kept")
        self.set_class(recommended and not kept, "recommended")
        face = self.query_one(f"#die-face-{self.die_index}", Static)
        face.update(self._render_die())

    def on_click(self) -> None:
        self.kept = not self.kept
        self.update_die(self.die_value, self.kept, self.recommended)
        self.post_message(self.Toggled(self.die_index, self.kept))

    class Toggled(Message):
        def __init__(self, index: int, kept: bool) -> None:
            self.index = index
            self.kept = kept
            super().__init__()


class DicePanel(Static):
    """Panel showing all 5 dice."""

    DEFAULT_CSS = """
    DicePanel {
        height: auto;
        padding: 0 1;
        border: round $primary;
    }
    #dice-container {
        layout: horizontal;
        height: auto;
        align: center middle;
    }
    """

    def compose(self) -> ComposeResult:
        yield Label("Dice (click to toggle keep, or press 1-5)", id="dice-label")
        with Horizontal(id="dice-container"):
            for i in range(NUM_DICE):
                yield DieWidget(i, value=1)

    def update_dice(self, values: tuple[int, ...], kept: tuple[bool, ...], recommended: tuple[bool, ...] | None = None) -> None:
        if recommended is None:
            recommended = (False,) * NUM_DICE
        for i in range(NUM_DICE):
            die = self.query_one(f"#die-{i}", DieWidget)
            die.update_die(values[i], kept[i], recommended[i])

    def get_keep_mask(self) -> tuple[bool, ...]:
        return tuple(
            self.query_one(f"#die-{i}", DieWidget).kept
            for i in range(NUM_DICE)
        )

    def reset_kept(self) -> None:
        for i in range(NUM_DICE):
            die = self.query_one(f"#die-{i}", DieWidget)
            die.kept = False
            die.set_class(False, "kept")


class DiceEntryPanel(Static):
    """Panel for entering dice values manually."""

    DEFAULT_CSS = """
    DiceEntryPanel {
        height: auto;
        padding: 0 1;
        border: round $accent;
    }
    #dice-input {
        width: 100%;
    }
    """

    class DiceEntered(Message):
        """Message sent when valid dice are entered."""
        def __init__(self, values: tuple[int, ...]) -> None:
            self.values = values
            super().__init__()

    def __init__(self, id: str | None = None) -> None:
        super().__init__(id=id)

    def compose(self) -> ComposeResult:
        yield Label("Or enter dice manually (e.g., 12345):", id="dice-entry-label")
        yield Input(
            placeholder="Type 5 dice values and press Enter...",
            id="dice-input",
            validators=[DiceValidator()],
        )

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.validation_result and event.validation_result.is_valid:
            digits = event.value.replace(" ", "").replace(",", "")
            values = tuple(int(d) for d in digits)
            self.post_message(self.DiceEntered(values))
            event.input.value = ""


class ScoreValidator(Validator):
    """Validates score input (non-negative integer or empty to clear)."""

    def validate(self, value: str) -> ValidationResult:
        value = value.strip()
        if not value:
            return self.success()  # Empty means unfilled
        if not value.isdigit():
            return self.failure("Enter a non-negative integer or leave empty")
        return self.success()


class EditPanel(Static):
    """Panel for editing game state (scores and rolls)."""

    DEFAULT_CSS = """
    EditPanel {
        height: auto;
        padding: 0 1;
        border: round $warning;
        background: $warning-darken-3;
        display: none;
    }
    EditPanel.visible {
        display: block;
    }
    #edit-category-label {
        margin-bottom: 0;
    }
    #score-input {
        width: 100%;
        margin-bottom: 1;
    }
    #rolls-container {
        layout: horizontal;
        height: auto;
        align: center middle;
    }
    #rolls-container Button {
        margin: 0 1;
        min-width: 6;
    }
    #rolls-container Button.selected {
        background: $success;
    }
    """

    class ScoreSet(Message):
        """Message sent when a score is set for a category."""
        def __init__(self, category: Category, score: int | None) -> None:
            self.category = category
            self.score = score
            super().__init__()

    class RollsSet(Message):
        """Message sent when rolls_used is changed."""
        def __init__(self, rolls_used: int) -> None:
            self.rolls_used = rolls_used
            super().__init__()

    def __init__(self, id: str | None = None) -> None:
        super().__init__(id=id)
        self.selected_category: Category | None = None

    def compose(self) -> ComposeResult:
        yield Label("Edit Mode - Select category to edit", id="edit-category-label")
        yield Input(
            placeholder="Enter score (empty = unfilled)",
            id="score-input",
            validators=[ScoreValidator()],
        )
        yield Label("Rolls used this turn:", id="rolls-label")
        with Horizontal(id="rolls-container"):
            yield Button("0", id="rolls-0")
            yield Button("1", id="rolls-1")
            yield Button("2", id="rolls-2")
            yield Button("3", id="rolls-3")

    def set_category(self, category: Category, current_score: int | None) -> None:
        """Set the category being edited."""
        self.selected_category = category
        label = self.query_one("#edit-category-label", Label)
        label.update(f"Editing: {CATEGORY_NAMES[category]}")

        score_input = self.query_one("#score-input", Input)
        score_input.value = str(current_score) if current_score is not None else ""
        score_input.focus()

    def update_rolls_display(self, rolls_used: int) -> None:
        """Update the rolls buttons to show current selection."""
        for i in range(4):
            btn = self.query_one(f"#rolls-{i}", Button)
            btn.set_class(i == rolls_used, "selected")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "score-input" and self.selected_category is not None:
            if event.validation_result and event.validation_result.is_valid:
                value = event.value.strip()
                score = int(value) if value else None
                self.post_message(self.ScoreSet(self.selected_category, score))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id and event.button.id.startswith("rolls-"):
            rolls = int(event.button.id.split("-")[1])
            self.post_message(self.RollsSet(rolls))


class ScorecardPanel(Static):
    """Panel showing the scorecard."""

    DEFAULT_CSS = """
    ScorecardPanel {
        height: auto;
        padding: 0  1;
        border: round $secondary;
    }
    DataTable {
        height: auto;
        max-height: 20;
    }
    DataTable > .datatable--cursor {
        background: $primary-darken-1;
        color: $text;
    }
    DataTable:focus > .datatable--cursor {
        background: $primary;
        color: $text;
    }
    DataTable > .datatable--hover {
        background: $primary-darken-2;
    }
    """

    def compose(self) -> ComposeResult:
        yield Label("Scorecard", id="scorecard-label")
        yield DataTable(id="scorecard-table")

    def on_mount(self) -> None:
        table = self.query_one("#scorecard-table", DataTable)
        table.add_columns("Category", "Score", "Potential", "EV")
        table.cursor_type = "row"

    def update_scorecard(
        self,
        state: GameState,
        category_evs: list | None = None,
        best_category: Category | None = None,
    ) -> None:
        table = self.query_one("#scorecard-table", DataTable)
        table.clear()

        ev_map = {}
        std_map = {}
        current_score = state.total_score
        if category_evs:
            for cat_idx, score, ev, std_dev in category_evs:
                ev_map[cat_idx] = ev
                std_map[cat_idx] = std_dev

        # Check if dice values are valid (all between 1-6)
        dice_valid = all(1 <= d <= 6 for d in state.dice.values)

        for cat in Category:
            name = CATEGORY_NAMES[cat]
            score = state.scores[cat]
            potential = score_category(state.dice.values, cat) if state.rolls_used > 0 and dice_valid else 0

            if score is not None:
                score_str = str(score)
                potential_str = "-"
                ev_str = "-"
            else:
                score_str = "-"
                potential_str = str(potential) if state.rolls_used > 0 and dice_valid else "-"
                if cat.value in ev_map:
                    ev = ev_map[cat.value]
                    std = std_map.get(cat.value, 0)
                    final_ev = current_score + ev
                    ev_str = f"{final_ev:.1f} \u00b1 {std:.1f}"
                else:
                    ev_str = "-"

            # Highlight best category
            if cat == best_category:
                name = f">>> {name}"

            table.add_row(name, score_str, potential_str, ev_str, key=str(cat.value))

        # Add totals
        table.add_row("-" * 15, "-" * 5, "-" * 8, "-" * 12)
        table.add_row("Upper Bonus", str(state.upper_bonus) if state.upper_bonus else f"({state.upper_score}/63)", "", "")
        table.add_row("Yahtzee Bonus", str(state.yahtzee_bonus_score) if state.yahtzee_bonuses else "-", "", "")
        table.add_row("TOTAL", str(state.total_score), "", "")


class RecommendationPanel(Static):
    """Panel showing optimal play recommendation."""

    DEFAULT_CSS = """
    RecommendationPanel {
        height: auto;
        padding: 0 1;
        border: round $success;
    }
    """

    def compose(self) -> ComposeResult:
        yield Label("Optimal Play", id="rec-title")
        yield Static("Roll the dice to start", id="rec-content")

    def update_recommendation(
        self,
        decision: Decision | None,
        state: GameState,
        state_ev: float | None = None,
        state_std: float | None = None,
    ) -> None:
        content = self.query_one("#rec-content", Static)
        current_score = state.total_score

        if decision is None:
            if state_ev is not None and state_std is not None:
                final_ev = current_score + state_ev
                content.update(f"Roll the dice to start\nEV: {final_ev:.1f} \u00b1 {state_std:.1f}")
            elif state_ev is not None:
                final_ev = current_score + state_ev
                content.update(f"Roll the dice to start\nEV: {final_ev:.1f}")
            else:
                content.update("Roll the dice to start")
            return

        final_ev = current_score + decision.expected_value
        std_dev = decision.std_dev

        if decision.action_type == "keep":
            if decision.keep_mask and any(decision.keep_mask):
                kept_values = [str(v) for v, k in zip(state.dice.sorted_values, decision.keep_mask) if k]
                content.update(f"Keep: {', '.join(kept_values)}\nEV: {final_ev:.1f} \u00b1 {std_dev:.1f}")
            else:
                content.update(f"Reroll all dice\nEV: {final_ev:.1f} \u00b1 {std_dev:.1f}")
        else:
            cat_name = CATEGORY_NAMES[decision.category] if decision.category is not None else "?"
            content.update(f"Score: {cat_name} ({decision.immediate_score} pts)\nEV: {final_ev:.1f} \u00b1 {std_dev:.1f}")


class LoadingScreen(Screen):
    """Loading screen shown during solver initialization."""

    CSS = """
    LoadingScreen {
        align: center middle;
    }
    #loading-container {
        width: 60;
        height: auto;
        padding: 2 4;
        border: round $primary;
        background: $surface;
    }
    #loading-title {
        text-align: center;
        text-style: bold;
        margin-bottom: 1;
    }
    #loading-status {
        text-align: center;
        margin-bottom: 1;
        color: $text-muted;
    }
    #loading-progress {
        margin: 1 0;
    }
    """

    def compose(self) -> ComposeResult:
        with Center():
            with Vertical(id="loading-container"):
                yield Label("Yahtzee Optimal Play Calculator", id="loading-title")
                yield Label("Initializing solver...", id="loading-status")
                yield ProgressBar(total=100, show_eta=False, id="loading-progress")

    def update_progress(self, current: int, total: int, message: str) -> None:
        """Update the progress display."""
        status = self.query_one("#loading-status", Label)
        progress = self.query_one("#loading-progress", ProgressBar)
        status.update(message)
        if total > 0:
            progress.update(progress=(current * 100) // total)


class YahtzeeApp(App):
    """Textual TUI for Yahtzee with optimal play recommendations."""

    CSS = """
    Screen > Horizontal {
        width: 100%;
        height: 1fr;
    }
    #left-panel {
        width: 1fr;
        height: 100%;
    }
    #right-panel {
        width: 1fr;
        height: 100%;
    }
    #game-info {
        height: auto;
        padding: 0 1;
        border: round $primary-darken-2;
        text-align: center;
    }
    #actions {
        height: auto;
        padding: 1;
    }
    #actions Button {
        margin: 0 1;
        min-width: 12;
    }
    Toast {
        padding: 0 1;
        margin: 0 1;
    }
    """

    BINDINGS = [
        Binding("r", "roll", "Roll"),
        Binding("s", "score", "Score"),
        Binding("q", "quit", "Quit"),
        Binding("n", "new_game", "New Game"),
        Binding("e", "toggle_edit_mode", "Edit State"),
        Binding("1", "toggle_die(0)", "Die 1", show=False),
        Binding("2", "toggle_die(1)", "Die 2", show=False),
        Binding("3", "toggle_die(2)", "Die 3", show=False),
        Binding("4", "toggle_die(3)", "Die 4", show=False),
        Binding("5", "toggle_die(4)", "Die 5", show=False),
    ]

    SCREENS = {"loading": LoadingScreen}

    def __init__(self) -> None:
        super().__init__()
        self.state = GameState()
        self.optimal_player: OptimalPlayer | None = None
        self.current_decision: Decision | None = None
        self.kept = [False] * NUM_DICE
        self.edit_mode = False  # For toggling categories as filled/unfilled
        self._solver_ready = False
        self._remembered_dice: Dice | None = None  # Remember dice when setting rolls to 0 in edit mode

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            with Vertical(id="left-panel"):
                yield Static(id="game-info")
                yield DicePanel(id="dice-panel")
                yield DiceEntryPanel(id="dice-entry")
                with Horizontal(id="actions"):
                    yield Button("\\[R]oll", id="btn-roll", variant="primary")
                    yield Button("\\[S]core", id="btn-score", variant="success")
                    yield Button("\\[E]dit", id="btn-edit", variant="warning")
                    yield Button("\\[N]ew", id="btn-new", variant="default")
                yield RecommendationPanel(id="recommendation")
            with Vertical(id="right-panel"):
                yield ScorecardPanel(id="scorecard")
                yield EditPanel(id="edit-panel")
        yield Footer()

    def on_mount(self) -> None:
        self.title = "Yahtzee"
        self.sub_title = "Loading solver..."
        self.push_screen("loading")
        self.run_worker(self._init_solver, thread=True)

    def _progress_callback(self, current: int, total: int, message: str) -> None:
        """Callback for solver progress updates."""
        self.call_from_thread(self._update_loading_progress, current, total, message)

    def _update_loading_progress(self, current: int, total: int, message: str) -> None:
        """Update the loading screen progress (called from main thread)."""
        try:
            loading_screen = self.get_screen("loading")
            if isinstance(loading_screen, LoadingScreen):
                loading_screen.update_progress(current, total, message)
        except Exception:
            pass  # Screen might not be mounted yet

    def _init_solver(self) -> None:
        """Initialize the solver in a background thread."""
        self.optimal_player = OptimalPlayer(verbose=False, progress_callback=self._progress_callback)
        self.optimal_player.ensure_initialized()
        self.call_from_thread(self._on_solver_ready)

    def _on_solver_ready(self) -> None:
        """Called when solver initialization is complete."""
        self._solver_ready = True
        self.pop_screen()
        self.sub_title = "Press R to roll or type dice values"
        self._update_display()

    def _update_display(self) -> None:
        # Update game info
        info = self.query_one("#game-info", Static)
        turn = len(self.state.filled_categories) + 1
        rolls_text = f"Roll {self.state.rolls_used}/3" if self.state.rolls_used > 0 else "Not rolled"
        edit_text = " [EDIT MODE]" if self.edit_mode else ""
        info.update(
            f"Turn: {turn}/13 | {rolls_text} | "
            f"Upper: {self.state.upper_score}/63 | Score: {self.state.total_score}{edit_text}"
        )

        # Update dice
        dice_panel = self.query_one("#dice-panel", DicePanel)
        recommended_keep = (False,) * NUM_DICE

        # Check if dice are valid (all values 1-6)
        dice_valid = (
            len(self.state.dice.values) == NUM_DICE
            and all(1 <= d <= 6 for d in self.state.dice.values)
        )

        # Get recommendation (only if dice are valid and solver is ready)
        if self.state.rolls_used > 0 and dice_valid and self._solver_ready:
            self.current_decision = self.optimal_player.get_decision(self.state)
            if self.current_decision.action_type == "keep" and self.current_decision.keep_mask:
                recommended_keep = self.optimal_player.apply_keep_mask_to_actual_dice(
                    self.state.dice.sorted_values,
                    self.state.dice.values,
                    self.current_decision.keep_mask,
                )
        else:
            self.current_decision = None

        dice_panel.update_dice(
            self.state.dice.values,
            tuple(self.kept),
            recommended_keep,
        )

        # Update scorecard and get category EVs
        scorecard = self.query_one("#scorecard", ScorecardPanel)
        category_evs = None
        best_cat = None
        if self.state.rolls_used > 0 and dice_valid and self._solver_ready:
            category_evs = self.optimal_player.get_category_recommendations(self.state)
            cat_evs_raw = [(cev.category.value, cev.immediate_score, cev.expected_value, cev.std_dev) for cev in category_evs]
            if self.current_decision and self.current_decision.action_type == "score":
                best_cat = self.current_decision.category
            scorecard.update_scorecard(self.state, cat_evs_raw, best_cat)

            # Auto-select the optimal category row
            if best_cat is not None:
                table = scorecard.query_one("#scorecard-table", DataTable)
                table.move_cursor(row=best_cat.value)
        else:
            scorecard.update_scorecard(self.state)

        # Update recommendation panel
        rec_panel = self.query_one("#recommendation", RecommendationPanel)
        state_ev = None
        state_std = None
        if self._solver_ready and self.current_decision is None:
            # Show starting EV when no dice have been rolled yet
            categories_mask = self.state.get_scorecard_state()
            upper_score = self.state.upper_score
            yahtzee_50 = self.state.scores[Category.YAHTZEE] == 50
            state_ev = self.optimal_player.solver.get_state_ev(categories_mask, upper_score, yahtzee_50)
            state_std = self.optimal_player.solver.get_state_std(categories_mask, upper_score, yahtzee_50)
        rec_panel.update_recommendation(self.current_decision, self.state, state_ev, state_std)

        # Update button states
        btn_roll = self.query_one("#btn-roll", Button)
        btn_score = self.query_one("#btn-score", Button)
        btn_edit = self.query_one("#btn-edit", Button)
        btn_roll.disabled = self.edit_mode or not self.state.can_roll or self.state.is_game_over
        btn_score.disabled = self.edit_mode or self.state.rolls_used == 0 or self.state.is_game_over
        btn_edit.label = "Don\\[e]" if self.edit_mode else "\\[E]dit"

        # Update edit panel visibility and rolls display
        edit_panel = self.query_one("#edit-panel", EditPanel)
        edit_panel.set_class(self.edit_mode, "visible")
        if self.edit_mode:
            edit_panel.update_rolls_display(self.state.rolls_used)

        # Update subtitle
        if self.edit_mode:
            if not dice_valid and self.state.rolls_used > 0:
                self.sub_title = "EDIT MODE: Enter dice values to see recommendations. Click categories to set scores."
            else:
                self.sub_title = "EDIT MODE: Click category to set score, use buttons to set rolls. Press E when done."
        elif self.state.is_game_over:
            self.sub_title = f"Game Over! Final score: {self.state.total_score}"
        elif self.state.rolls_used == 0:
            self.sub_title = "Press R to roll or type dice values"
        elif self.state.must_score:
            self.sub_title = "Select a category to score (click row or press S)"
        else:
            self.sub_title = f"Rolls left: {self.state.rolls_remaining} - Roll, enter dice, or score"

    def action_roll(self) -> None:
        if self.state.is_game_over:
            return

        if self.state.rolls_used == 0:
            self.state.start_turn()
            self.kept = [False] * NUM_DICE
        elif self.state.can_roll:
            keep_mask = self.query_one("#dice-panel", DicePanel).get_keep_mask()
            self.state.reroll(keep_mask)
            self.kept = [False] * NUM_DICE

        self.query_one("#dice-panel", DicePanel).reset_kept()
        self._update_display()

    def on_dice_entry_panel_dice_entered(self, event: DiceEntryPanel.DiceEntered) -> None:
        """Handle manual dice entry."""
        if self.state.is_game_over:
            self.notify("Game is over! Start a new game.", severity="warning", timeout=1)
            return

        # Set dice values manually
        self.state.dice = Dice(event.values)
        self.state.rolls_used = min(self.state.rolls_used + 1, 3)
        self.kept = [False] * NUM_DICE
        self.query_one("#dice-panel", DicePanel).reset_kept()
        self._update_display()
        self.notify(f"Dice entered: {' '.join(str(d) for d in event.values)}", timeout=1)

    def action_score(self) -> None:
        if self.state.rolls_used == 0 or self.state.is_game_over:
            return

        # Get selected row from scorecard
        table = self.query_one("#scorecard-table", DataTable)
        if table.cursor_row is not None and table.cursor_row < len(table.rows):
            try:
                # Get the row key at cursor position
                row_key = list(table.rows.keys())[table.cursor_row]
                cat_idx = int(row_key.value)
                cat = Category(cat_idx)
                if self.state.scores[cat] is None:
                    points = self.state.apply_score(cat)
                    self.notify(f"Scored {points} in {CATEGORY_NAMES[cat]}", timeout=1)
                    self.kept = [False] * NUM_DICE
                    self.state.dice = Dice()  # Reset dice to placeholder

                    if self.state.is_game_over:
                        self.notify(f"Game Over! Final score: {self.state.total_score}", severity="information", timeout=1)

                    self.query_one("#dice-panel", DicePanel).reset_kept()
                    self._update_display()
            except (ValueError, KeyError, IndexError):
                pass

    def action_new_game(self) -> None:
        self.state = GameState()
        self.kept = [False] * NUM_DICE
        self.edit_mode = False
        self.query_one("#dice-panel", DicePanel).reset_kept()
        self._update_display()
        self.notify("New game started!", timeout=1)

    def action_toggle_edit_mode(self) -> None:
        """Toggle edit mode for setting up custom game states."""
        self.edit_mode = not self.edit_mode
        if self.edit_mode:
            self.notify("Edit mode: Click categories to toggle filled/unfilled", timeout=1)
        else:
            self.notify("Edit mode off", timeout=1)
        self._update_display()

    def action_edit_category(self) -> None:
        """Open the edit panel for the selected category (in edit mode)."""
        table = self.query_one("#scorecard-table", DataTable)
        if table.cursor_row is not None and table.cursor_row < 13:  # Only category rows
            try:
                row_key = list(table.rows.keys())[table.cursor_row]
                cat_idx = int(row_key.value)
                cat = Category(cat_idx)

                # Set up the edit panel with this category
                edit_panel = self.query_one("#edit-panel", EditPanel)
                edit_panel.set_category(cat, self.state.scores[cat])
            except (ValueError, KeyError, IndexError):
                pass

    def on_edit_panel_score_set(self, event: EditPanel.ScoreSet) -> None:
        """Handle score being set from edit panel."""
        self.state.scores[event.category] = event.score
        if event.score is not None:
            self.notify(f"Set {CATEGORY_NAMES[event.category]} = {event.score}", timeout=1)
        else:
            self.notify(f"Cleared {CATEGORY_NAMES[event.category]}", timeout=1)
        self._update_display()

    def on_edit_panel_rolls_set(self, event: EditPanel.RollsSet) -> None:
        """Handle rolls_used being set from edit panel."""
        dice_valid = all(1 <= d <= 6 for d in self.state.dice.values)

        if event.rolls_used == 0:
            # Remember dice before resetting (if valid)
            if dice_valid:
                self._remembered_dice = self.state.dice.copy()
            self.state.dice = Dice()
            self.kept = [False] * NUM_DICE
            self.query_one("#dice-panel", DicePanel).reset_kept()
        else:
            # Restore remembered dice when setting rolls to non-zero
            if not dice_valid and self._remembered_dice is not None:
                self.state.dice = self._remembered_dice.copy()

        self.state.rolls_used = event.rolls_used
        self.notify(f"Set rolls used = {event.rolls_used}", timeout=1)
        self._update_display()

    def action_toggle_die(self, index: int) -> None:
        if self.state.rolls_used > 0 and self.state.can_roll:
            self.kept[index] = not self.kept[index]
            dice_panel = self.query_one("#dice-panel", DicePanel)
            die = dice_panel.query_one(f"#die-{index}", DieWidget)
            die.kept = self.kept[index]
            die.update_die(die.die_value, die.kept, die.recommended)

    def on_die_widget_toggled(self, message: DieWidget.Toggled) -> None:
        self.kept[message.index] = message.kept

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-roll":
            self.action_roll()
        elif event.button.id == "btn-score":
            self.action_score()
        elif event.button.id == "btn-edit":
            self.action_toggle_edit_mode()
        elif event.button.id == "btn-new":
            self.action_new_game()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if self.edit_mode:
            # Open edit panel for the selected category
            self.action_edit_category()
        else:
            # Auto-score when row is double-clicked
            self.action_score()


def run_tui() -> None:
    """Run the Textual TUI."""
    app = YahtzeeApp()
    app.run()
