# CFR + Opponent-Modeling Poker Bot (Bayou Poker Server, CSC 4444)

A no-limit Texas Hold'em bot for the class's `ai-poker-server`. It combines:

1. **Counterfactual Regret Minimization (CFR)**: a strategy trained offline by
   Monte Carlo CFR on an abstracted 2–6 player version of the game. This is the bot's
   "game theory" baseline.
2. **An opponent aggressiveness learning system**: per-opponent statistics
   learned live (VPIP, PFR, aggression frequency, fold-to-bet, bluff rate). The bot uses
   them to estimate each opponent's hand range and shift the CFR strategy toward the
   most profitable play against that specific player.

See **HOW_IT_WORKS.md** for a full explanation that you can build the presentation from.

---

## 1. Setup (once)

You need Python 3.11+.

```sh
# put this folder next to the server repo, e.g.
#   projects/ai-poker-server/
#   projects/poker_bot/
cd poker_bot
python -m pip install -r requirements.txt
```

The trained strategy is already included (`data/strategy.json.gz`), so you can play right away.

## 2. Play a game locally

Terminal 1, the server (from the `ai-poker-server` folder):

```sh
python -m uvicorn app.server:app --host 0.0.0.0 --port 8000
```

Terminal 2, our bot (from `poker_bot`):

```sh
python bot.py group-1 --name "Group 1 CFR"
```

Terminal 3, some opponents (from `ai-poker-server`):

```sh
python scripts/demo_bots.py --count 5
```

Open http://localhost:8000 and click **Start**. The bot prints one line per decision,
showing its cards, hand bucket, the CFR probabilities, the adjusted probabilities and
the action it picked.

## 3. Competition day

```sh
python bot.py YOUR-GROUP-ID ws://SERVER_HOST:8000/ws --name "Your Team Name"
```

* Use the exact player ID your instructor assigns. If the bot disconnects it reconnects
  automatically with the same ID, and the server keeps its seat and chips.
* Opponent profiles are saved to `data/opponents.json` after every hand, so whatever the
  bot learns about the other groups carries over into later matches. To start fresh,
  delete that file.
* `--quiet` hides the per-decision log. `--no-exploit` plays pure CFR, which is handy
  for comparisons in the presentation.

## 4. Test the bot

**Offline simulator.** This runs full 100-hand, 6-player matches on the server's own
rules engine, with no network:

```sh
python simulate.py --server ../ai-poker-server --matches 10
python simulate.py --server ../ai-poker-server --matches 10 --lineup cfr,cfr-noexploit,maniac,station,rock,tag
```

Available opponents: `station` (the demo bot: always check/call), `maniac` (raises
constantly), `rock` (only plays premium hands), `tag` (a sensible rule-based player),
`random`, plus `cfr` and `cfr-noexploit`.

**Live match on the real server.** Start the server and the bots as in section 2, then:

```sh
python tests/live_match.py
```

This presses Start, speeds up the table and prints the final stacks.

**Evaluator check.** This confirms our fast hand evaluator agrees with the server's:

```sh
python tests/test_evaluator.py ../ai-poker-server
```

## 5. Retraining (optional)

```sh
python -m pokerbot.cfr_train --minutes 60          # longer training = more refined strategy
python -m pokerbot.cfr_train --iterations 300000   # or a fixed count per worker
```

The first run builds `data/deal_pool.npz`, about 3 minutes of precomputed card math.
Training uses all but one CPU core by default (`--workers N` to change). It overwrites
`data/strategy.json.gz`, so copy the old file first if you want to compare versions.

## 6. Files

| File | What it does |
|---|---|
| `bot.py` | WebSocket client: joins, reads state, avoids duplicate actions, falls back safely on rejected actions, reconnects |
| `pokerbot/agent.py` | Decision pipeline: features → bucket → CFR lookup → exploitation → legal action |
| `pokerbot/cfr_train.py` | Offline Monte Carlo CFR trainer (deal pool, abstract game, external sampling) |
| `pokerbot/abstraction.py` | Card buckets, the 5 abstract actions and the infoset key (shared by trainer and bot) |
| `pokerbot/strategy.py` | Loads the trained strategy; falls back to the nearest well-trained situation |
| `pokerbot/opponent_model.py` | Opponent aggressiveness learning: stats, Bayesian smoothing, style labels, range and fold estimates |
| `pokerbot/tracker.py` | Rebuilds each hand's action history from the server's state broadcasts |
| `pokerbot/equity.py` | Monte Carlo hand strength and range-weighted multiway equity |
| `pokerbot/cards.py` | Card encoding and a vectorized numpy 5–7 card hand evaluator |
| `simulate.py` | Offline test bench vs baseline bots |
| `tests/` | Evaluator check and the live-match driver |
| `data/` | Trained strategy, preflop equity table, opponent profiles |

## 7. Tuning knobs

* `EXPLOIT_BASE` and `EXPLOIT_GAIN` in `pokerbot/agent.py` control how strongly the bot
  departs from CFR to exploit opponents (base strength, plus extra as confidence grows).
* `PRIORS` in `pokerbot/opponent_model.py` sets the "typical player" assumptions used
  before any hands have been seen.
* `MIN_VISITS` in `pokerbot/strategy.py` sets how much training data an infoset needs
  before the bot trusts it.

## Troubleshooting

* **`ModuleNotFoundError: websockets` or `numpy`**: run `pip install -r requirements.txt`.
* **"no trained strategy found"**: `data/strategy.json.gz` is missing. Copy it back or
  run the trainer.
* **Decisions feel slow**: each decision normally takes well under 0.1 s. The bot warns
  if one takes over 3.5 s (the limit is 5 s).
