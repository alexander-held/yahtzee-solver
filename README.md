# Yahtzee Optimal Play Calculator

TUI advisor for optimal play in Yahtzee (maximizing single player expectation value).
Largely written by Claude Opus 4.5 as an experiment.
The results agree with this web interface: https://www-set.win.tue.nl/~wstomv/misc/yahtzee/osyp.php.
Optimal score: 254.59 +/- 60, using the [rules available online](https://www.hasbro.com/common/instruct/Yahtzee.pdf).

The main functionality is all in the TUI:
```bash
pixi run tui
```
to get started.
There is also a simulation mode (`pixi run simulate`).

### TUI Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `R` | Roll dice |
| `S` | Score in selected category |
| `N` | New game |
| `E` | Toggle edit mode |
| `1-5` | Toggle keep/reroll for each die |
| `Q` | Quit |

### Manual Dice Entry

Type 5 digits (e.g., `12345` or `66631`) and press Enter to set dice values manually instead of rolling.

### Edit Mode

Press `E` to enter edit mode for analyzing any game state:

1. **Set scores**: Click a category row, enter the exact score (or leave empty to mark unfilled), press Enter
2. **Set rolls**: Click the 0/1/2/3 buttons to set how many rolls have been used
3. **Set dice**: Type dice values and press Enter

The EV calculations correctly account for:
- **Upper score**: Affects upper bonus probability (35 points if upper section ≥ 63)
- **Rolls remaining**: Affects keep/reroll recommendations

Press `E` again to exit edit mode.

### Cache Files

The solver uses cached precomputed data stored in `.cache/`:

| File | Size | Description |
|------|------|-------------|
| `dice_cache.npz` | ~16 MB | Dice probability data: transition matrices (252x32x252), scores for all outcomes (252x13), Yahtzee flags |
| `optimal_solver_ev_cache.npz` | ~16 MB | Optimal play EVs for all 1,048,576 game states (8192 category masks x 64 upper scores x 2 Yahtzee states) |

Cache files are generated automatically on first run and loaded on subsequent runs for instant startup.
This can take a few minutes.

To regenerate caches (e.g., after code changes), delete the `.cache/` directory:
```bash
rm -rf .cache/
```
