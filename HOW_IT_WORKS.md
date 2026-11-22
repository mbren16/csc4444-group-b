# How the Bot Works

This is a plain-language explanation of the bot. Use it as the source for the
presentation.

## The big picture

```
                 ┌──────────── OFFLINE (before the competition) ────────────┐
                 │  Monte Carlo CFR self-play on an abstracted 6-max game    │
                 │      → data/strategy.json.gz  (≈ "how to play well")     │
                 └──────────────────────────────┬───────────────────────────┘
                                                │
 server state ──► Hand tracker ──► Features ──► CFR lookup ──► Exploitation ──► legal action ──► server
   (WebSocket)        │            + bucket      (baseline      (opponent-        (raise sizes,
                      │                           strategy)      specific shifts)   clamping)
                      ▼                                            ▲
               Opponent model  ────── ranges, fold rates ──────────┘
            (learns every hand)
```

Two systems work together:

* **CFR** answers: *"What is a strong, hard-to-exploit way to play this spot?"*
  It is trained before the match and never changes during it.
* **The opponent aggressiveness model** answers: *"Given how THIS player has
  been playing, how should we bend that strategy to win more?"* It learns
  during the match.

Pure CFR is safe but leaves money on the table against weak bots. Pure
exploitation is profitable but can be fooled and has no answer for unknown
opponents. Together, CFR is the default and exploitation adjusts it in
proportion to how much evidence we have.

---

## Part 1: Counterfactual Regret Minimization

### The idea of regret
After each decision, ask: *"How much better would I have done if I had
always taken action A here?"* That difference is the **regret** for A.
**Regret matching** then plays each action in proportion to its positive
regret. Actions that would have done better get played more.

If a player keeps doing this in self-play, the **average** strategy over all
iterations converges to a Nash equilibrium in two-player zero-sum games. With
6 players there is no such guarantee, but it works very well in practice:
Pluribus, the 2019 AI that beat professional players at 6-max no-limit
hold'em, used this same algorithm family (Monte Carlo CFR).

"Counterfactual" means each regret is weighted by the probability that the
*other* players' choices (and the cards) lead to that decision point, as if
we had tried to get there.

### Monte Carlo CFR (external sampling)
Visiting the whole game tree every iteration is impossible, so we sample
(`pokerbot/cfr_train.py`):

1. Pick a random deal, a table size (2–6 players) and random stack sizes.
2. For each player in turn (the **traverser**), walk the game tree:
   * at the traverser's decisions, **try every action** and measure the result;
   * at opponents' decisions, **sample one action** from their current strategy;
   * at the end, compute chips won or lost (side pots included).
3. Update the traverser's regrets, and add the opponents' current strategies
   to the running **average strategy**.

Speed-ups borrowed from Pluribus:
* **Linear CFR**: early iterations are discounted, because the strategy was
  still bad then.
* **Regret-based pruning**: actions with very negative regret are usually
  skipped, saving most of the work.
* **Precomputed deal pool**: hand strengths for 30,000 random 6-player deals are
  computed once, so training never does card math.

### Abstraction: making the game small enough
No-limit hold'em has more decision points than atoms in the universe. We
shrink it in three ways (`pokerbot/abstraction.py`):

| Abstraction | Real game | Our version |
|---|---|---|
| **Cards** | 1,326 starting hands × thousands of boards | 10 preflop / 8 postflop **buckets** by hand strength (chance to beat one random hand) |
| **Bet sizes** | any integer | 5 actions: fold, check/call, raise ½ pot, raise pot, all-in |
| **Situations** | full betting history | infoset key = street, bucket, opponents left, players still to act behind, raises this street, price to call, stack-to-pot ratio, who had the initiative on the previous street |

The situation key is designed so the bot can compute it at a real table with
any number of players. That's why one strategy works heads-up and 6-handed.
Training produced about 24,000 distinct situations.

If the bot meets a situation that training rarely visited, it uses the
nearest well-trained neighbor (e.g. a similar stack depth), and as a last
resort simple pot-odds rules.

---

## Part 2: The opponent aggressiveness learning system

`pokerbot/opponent_model.py` and `pokerbot/tracker.py`

### What gets learned
The tracker rebuilds every hand from the server's broadcasts, including the
final action that the server hides behind the payout event. After each hand,
each opponent's counts are updated:

| Stat | Meaning | What it tells us |
|---|---|---|
| VPIP | % of hands they voluntarily put chips in | loose vs tight |
| PFR | % of hands they raise preflop | preflop aggression |
| AFq | bets+raises ÷ all postflop actions | postflop aggression |
| Fold-to-bet | how often they fold when facing a bet | can we bluff them? |
| Preflop fold-to-raise | how often they fold to a raise | can we steal blinds? |
| Bluff rate | weak hands shown at showdown after betting turn/river | can we call them down? |

### Bayesian smoothing
Each rate starts from a prior ("a typical player") worth a few imaginary
hands:

    rate = (observed_hits + prior × weight) / (observations + weight)

After 2 hands the bot barely moves. After 40 hands the real data dominates. This
matters because a match is only 100 hands.

### Aggression score and styles
    aggression = 0.45·(AFq / 0.30) + 0.35·(PFR / 0.15) + 0.20·(bluff / 0.30)

1.0 is a typical player. Combined with VPIP this gives a label: *rock*,
*calling station*, *tight-aggressive*, *maniac*, *balanced*. In testing the bot
correctly labeled the repo's demo bots "calling station" within a few hands.

### How the profile is used
1. **Range estimation.** A player who raises preflop 10% of the time and
   raises now is assumed to hold roughly their top 10% of hands. A player who
   bets postflop with AFq 0.6 is betting a wide range; one with AFq 0.1 who
   suddenly bets is very strong. The postflop narrowing is applied *within*
   the hands they play preflop (a tight player's betting range is the top of
   an already-strong range), and players who have shown few bluffs at
   showdown get narrower betting ranges. We then compute our **range equity** by
   Monte Carlo: deal thousands of possible opponent hands, weight each by how
   well it fits their range, and count how often we win.
2. **Fold prediction.** The chance that everyone folds to a bet is the product of
   each remaining opponent's fold rate. Multiway pots get very hard to bluff,
   and the bot learns that automatically.

### Exploitation: bending the CFR strategy
`pokerbot/agent.py` (`_exploit`). The CFR probabilities are shifted by an
amount `alpha = 0.25 + 0.55 × confidence`, where confidence grows with hands
observed:

| Situation | Adjustment |
|---|---|
| Facing a bet, range equity > pot odds | move probability from fold → call (call down maniacs) |
| Facing a bet, range equity < pot odds | move from call → fold (respect rocks) |
| Facing an all-in | mostly decided by equity vs their range (no future streets to worry about) |
| Strong hand, opponents rarely fold | bet bigger and more often for value |
| Weak hand, opponents fold a lot | bluff more |
| Weak hand, opponents never fold | stop bluffing (calling stations) |
| Very strong hand, aggressive player behind | check to let them bet (trap) |
| Preflop, unopened, table folds a lot | open more hands (steal blinds) |
| Bluffing at all | each bet size is only kept if the predicted fold rate beats its break-even point, bet ÷ (pot + bet) |
| Last 10 hands of the match | more aggression if behind, less risk if leading |
| Risk control (always on) | an all-in bigger than 2.5× the pot needs ≥ 70% equity; otherwise it becomes a pot-sized raise |

Then an action is **sampled** from the final probabilities, so the bot stays
unpredictable, which is itself a CFR principle.

---

## Part 3: Engineering details worth mentioning

* **Fast hand evaluator.** `pokerbot/cards.py` is a vectorized numpy
  evaluator, about 900k seven-card hands/second, checked against the server's own
  evaluator on 20,000 random hands with zero mismatches. Every decision runs
  thousands of Monte Carlo simulations and still takes only tens of
  milliseconds (limit: 5 s).
* **Robust client.** It ignores repeated broadcasts, never acts out of turn,
  sends a safe fallback if an action is rejected, and reconnects with the
  same ID (the server keeps the seat).
* **Legal bet sizing.** Abstract sizes are converted into the server's "total
  street bet" format and clamped to the minimum raise and stack.

---

## Part 4: Results

All results come from `simulate.py`: full 100-hand matches, 6 players, 1000-chip
stacks, 10/20 blinds, on the server's own rules engine. "cfr" is our full bot;
"cfr-noexploit" is the same CFR strategy with the opponent model turned off.

**Mixed table** (30 matches): calling station, maniac, rock, rule-based TAG, both bot versions

| Bot | Avg profit / match | Matches finished 1st |
|---|---|---|
| **cfr (CFR + opponent model)** | **+2,065** | **16 / 30** |
| rock | +344 | 6 / 30 |
| cfr-noexploit (CFR only) | −268 | 4 / 30 |
| tag | −541 | 2 / 30 |
| maniac | −600 | 2 / 30 |
| station | −1,000 | 0 / 30 |

**Tough table** (30 matches): two TAGs, rock, random, both bot versions

| Bot | Avg profit / match | Matches finished 1st |
|---|---|---|
| tag #1 | +922 | 10 / 30 |
| **cfr (CFR + opponent model)** | **+642** | **8 / 30** |
| cfr-noexploit (CFR only) | +267 | 7 / 30 |
| rock | −197 | 3 / 30 |
| tag #2 | −634 | 2 / 30 |
| random | −1,000 | 0 / 30 |

(The two identical TAG bots finishing +922 and −634 shows how much luck there is
in 100-hand matches.)

**Live server test.** On the real WebSocket server against the repo's 4 demo bots
plus a CFR-only copy of our bot, the full bot won every chip in 39 hands with
zero rejected actions.

Takeaways for the presentation:
* Adding the opponent model improved results on both tables. It mattered most where
  opponents had clear tendencies (stations, maniacs).
* The opponent model correctly labeled the demo bots "calling station" within
  a few hands, after which the bot stopped bluffing them and value-bet harder.

**Training.** About 3.3 million MCCFR iterations (about 30 minutes on 2 CPU cores)
produced about 24,000 trained situations. Learned opening ranges match poker
intuition: first to act opens about the top 22% of hands, the cutoff about 30%,
the button about 55%.

### A real decision, step by step (from the live log)
```
[hand 39 FLOP] Kd 4c | 8d Kh 9s  pot=120 call=0  strength=0.79 bucket=6 eq=0.77
   cfr(exact)={C:0.87 R½:0.13 Rp:0.00 AI:0.00}
   final     ={C:0.43 R½:0.13 Rp:0.45 AI:0.00} -> raise 120   notes: value bet vs callers
```
1. Top pair, weak kicker: 79% to beat one random hand, so bucket 6.
2. CFR alone mostly checks here (87%), which is a balanced, cautious line.
3. The opponent model knows the remaining players are calling stations
   (they fold to bets about 28% of the time), and our equity against their wide
   range is 77%. Betting for value is clearly better, so a large share of the check
   probability moves to a pot-sized bet.
4. The bot sampled "raise pot" and bet 120 into 120.

---

## Part 5: Code walkthrough, file by file

The code only has short comments that label each part. This section explains
what those parts do. Headings in **bold** match the comment labels in the code.

### `bot.py`: WebSocket client
* **One connection.** Joins the table with the player ID, then reads every
  message from the server.
* **Server error / Result of our action.** If the server rejects an action, the
  bot immediately sends a safe fallback, so it never sits there until the
  5-second timeout. The fallback is check if that's free; otherwise call if it
  wanted to raise, or fold.
* **Game state.** Every state goes to the agent's `observe()`, so it learns from
  all actions, not only its own turns. It acts only when `current_turn` is its
  ID *and* the turn is new. The server sometimes re-sends identical states, and
  `turn_signature` prevents acting twice on one.
* **Decide.** If the agent ever crashes, the bot checks or folds instead of
  timing out. It also warns if a decision took more than 3.5 s.
* **Reconnect loop.** If the connection drops, the bot rejoins with the same ID
  every 2 s. The server keeps the seat and chips.

### `pokerbot/agent.py`: the decision pipeline
* **Read the table into features.** Works out the action order for the street:
  preflop starts left of the big blind, postflop left of the dealer. From that
  it gets who is still in, how many players act after us (position), raises this
  street, the price to call, the effective stack, and who had the initiative on
  the previous street. These are exactly the features the CFR trainer used.
* **Legal abstract actions.** The same rules as training: fold only when facing
  a bet; raises only when someone else can still act; at most 3 sized raises
  per street, then only all-in.
* **Bucket the hand / CFR lookup.** Strength → bucket → trained probabilities.
* **Fallback rules.** Simple pot-odds rules, used only if the strategy file has
  no entry for the situation.
* **Exploitation layer.** Explained in Part 2. `alpha` sets how far it moves
  away from CFR.
* **Risk control (always on).** Never fold when checking is free, never fold a
  near-certain winner, and keep huge overbet shoves for very strong hands.
* **Abstract action → legal server message.** Converts "raise pot" into the
  server's *total street bet* number, then clamps it between the minimum raise
  and all-in.
* **`_move` helper.** Every exploitation rule is written as "move X% of the
  probability from action A to action B", which keeps the adjustments easy to read.

### `pokerbot/abstraction.py`: the shared abstraction
* **Abstract actions.** Raise sizes are pot-sized raises:
  `raise_to = current_bet + fraction × (pot + to_call)`, with fraction ½ or 1.
* **Card buckets.** Boundaries are percentiles of hand strength. The top buckets
  are narrower, for example the top preflop bucket is the best 4% of hands, so
  strong hands are told apart more finely.
* **Situation features.** The call price and stack-to-pot ratio are grouped
  into a few classes.
* **Infoset key.** All features are packed into one integer, used as the
  dictionary key in training and at the table.
* **Bet sizing.** If a raise would use 85% or more of the stack, the bot just
  goes all-in.

### `pokerbot/cfr_train.py`: the trainer
1. **Deal pool.** 30,000 random 6-player deals. For each player and street it
   stores the hand's bucket (Monte Carlo strength), plus every player's final
   7-card score for showdowns. Training then never evaluates cards.
2. **Abstract game.** A small poker engine in big-blind units with blinds,
   action order, raises, all-ins, street changes and side-pot payouts. `need[]`
   marks who still has to act. A raise sets it for everyone else.
3. **External-sampling MCCFR.** The `Trainer` class:
   * **Regret matching:** play each action in proportion to its positive regret.
   * **Tree walk:** at an opponent's decision, record their strategy into the
     average and sample one action. At the traverser's decision, try every
     action (skipping hopeless ones most of the time once pruning is on), then
     add `action value − node value` to each action's regret.
   * **One iteration:** a random deal, table size (2–6) and stacks (12–110
     big blinds), with every seat taking a turn as the traverser.
   * **Linear CFR discount:** early sums are scaled down, because early
     strategies are poor.
4. **Training loop, workers, saving.** Each CPU core trains independently, and
   their average strategies are added together and normalized into
   `strategy.json.gz`.

### `pokerbot/strategy.py`: strategy lookup
Loads the trained file. If a situation was visited fewer than 30 times in
training, it tries nearby situations (different stack depth, initiative, or
one more or fewer player behind) and uses the best-trained one.

### `pokerbot/tracker.py`: hand history
The server only reports the latest event, sometimes repeats a state, and
replaces the action that ends a hand with a `payout` event. The tracker:
* skips duplicate states,
* records each action with its context (street, pot, price to call, raises
  before it),
* works out the hidden final action by comparing the states before and after:
  folded flag set means fold, chips dropped means call, otherwise check,
* saves revealed showdown cards so the opponent model can spot bluffs.

### `pokerbot/opponent_model.py`: opponent learning
* **Priors / raw counts / profile.** Explained in Part 2.
* **Learn from a finished hand.** Updates every opponent's counts. A bluff
  counts when a player who bet the turn or river shows down a hand with less
  than 50% strength.
* **Estimate ranges.** Preflop width depends on how they entered the pot:
  raised means their PFR%, re-raised means a fraction of that, called means
  their VPIP%. Postflop width depends on what they did this street. A bet
  narrows the range based on their aggression and bluffing history; a call
  narrows it based on how rarely they fold.
* **Chance everyone folds.** Multiplies each remaining opponent's fold rate.

### `pokerbot/equity.py`: equity math
* **hu_strength.** Preflop comes from a 169-hand table. The river is exact
  (every possible opponent hand). The flop and turn use Monte Carlo
  (random runouts and opponent hands).
* **range_equity.** Deals thousands of possible opponent hands and gives each a
  weight for how well it fits that opponent's estimated range, using a soft
  cutoff so narrow ranges still work. The postflop range is ranked *within*
  the hands they'd play preflop. The result is the weighted win rate.

### `pokerbot/cards.py`: hand evaluator
Each hand becomes rank counts and suit counts, then 13-bit masks ("which ranks
appear at least 1, 2, 3, 4 times"). Lookup tables over those masks find
straights and kickers instantly. The final score packs category + main rank +
kickers into one integer, so comparing hands is just comparing numbers. It runs
on whole numpy arrays of hands at once, about 900k hands/second.

### `simulate.py` and `tests/`
* **Baseline opponents.** Calling station, random, maniac, rock and TAG bots
  for testing.
* **Match runner.** Drives the server's own `PokerEngine` directly with no
  network, shows every bot its view after each action (as the server would),
  and reports average profit and match wins.
* `tests/test_evaluator.py` checks our evaluator against the server's.
  `tests/live_match.py` acts as the instructor console for a real-server test.

---

## Limitations and possible improvements
* The card abstraction ignores *how* a hand is strong (made hand vs draw).
  Bucketing by E[HS²] or by hand-strength distributions would help.
* The situation key forgets most of the earlier betting (imperfect recall).
* Opponent ranges are modeled with simple "top X%" thresholds.
* Real-time search (like Pluribus's depth-limited search) would refine
  decisions further, but is much harder to fit into Python and 5 seconds.

## Suggested presentation outline (≈ 8–10 slides)
1. Problem: 6-max no-limit hold'em, 100 hands, 5 s per move
2. Architecture diagram (above)
3. What CFR is: regret and regret matching, with a tiny rock-paper-scissors example
4. Monte Carlo CFR and the Pluribus connection
5. Abstraction: buckets, 5 actions, situation key
6. Opponent model: stats, Bayesian smoothing, aggression score
7. Exploitation: ranges, pot odds, the adjustment table, alpha growing with confidence
8. A real decision from the log, walked through step by step
9. Results vs baseline bots, CFR alone vs CFR + exploitation
10. Limitations and what we'd do next
