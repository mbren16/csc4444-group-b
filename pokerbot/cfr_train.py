# Offline trainer: external-sampling Monte Carlo CFR on the abstract 2-6 player game.
#   python -m pokerbot.cfr_train --minutes 30
#   python -m pokerbot.cfr_train --iterations 200000
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import random
import time
from pathlib import Path

import numpy as np

from . import abstraction as A
from .cards import evaluate
from .equity import hand_class, preflop_table

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
POOL_FILE = DATA_DIR / "deal_pool.npz"
STRATEGY_FILE = DATA_DIR / "strategy.json.gz"
MAX_PLAYERS = 6


# =====================================================================
# 1. Deal pool: precomputed buckets and showdown scores
# =====================================================================

def _hu_strength_batch(holes: np.ndarray, boards: np.ndarray, samples: int, rng) -> np.ndarray:
    # Heads-up strength for many (hole, board) pairs at once
    d, b = boards.shape
    need = 5 - b
    dead = np.hstack([holes, boards])
    keys = rng.random((d, samples, 52))
    rows = np.arange(d)[:, None]
    for j in range(dead.shape[1]):
        keys[rows[:, 0], :, dead[:, j]] = 2.0          # never draw dead cards
    pick = np.argpartition(keys, need + 1, axis=2)[:, :, :need + 2]
    runout, opp = pick[:, :, :need], pick[:, :, need:]
    full_board = np.concatenate([np.repeat(boards[:, None, :], samples, 1), runout], axis=2)
    mine = evaluate(np.concatenate([np.repeat(holes[:, None, :], samples, 1), full_board], 2).reshape(-1, 7))
    theirs = evaluate(np.concatenate([opp, full_board], 2).reshape(-1, 7))
    mine, theirs = mine.reshape(d, samples), theirs.reshape(d, samples)
    return ((mine > theirs) + 0.5 * (mine == theirs)).mean(1)


def build_pool(n_deals: int, samples: int = 150, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    table = preflop_table()

    # Deal hole cards for 6 players + a board
    cards = np.argsort(rng.random((n_deals, 52)), axis=1)[:, :2 * MAX_PLAYERS + 5]
    holes = cards[:, :2 * MAX_PLAYERS].reshape(n_deals, MAX_PLAYERS, 2)
    board = cards[:, 2 * MAX_PLAYERS:]

    # Strength per player per street
    strength = np.zeros((n_deals, MAX_PLAYERS, 4))
    for p in range(MAX_PLAYERS):
        strength[:, p, 0] = [table[hand_class(a, b)] for a, b in holes[:, p]]
    chunk = 400
    t0 = time.time()
    for start in range(0, n_deals, chunk):
        sl = slice(start, min(n_deals, start + chunk))
        for p in range(MAX_PLAYERS):
            for street, nb in ((1, 3), (2, 4), (3, 5)):
                strength[sl, p, street] = _hu_strength_batch(holes[sl, p], board[sl, :nb], samples, rng)
        if start % (chunk * 10) == 0:
            print(f"  pool {start}/{n_deals} deals ({time.time() - t0:.0f}s)", flush=True)

    # Final 7-card scores for showdowns
    scores = np.zeros((n_deals, MAX_PLAYERS), dtype=np.int64)
    for p in range(MAX_PLAYERS):
        scores[:, p] = evaluate(np.hstack([holes[:, p], board]))

    # Bucket thresholds (percentiles) and buckets
    combos_strength = np.sort([table[hand_class(a, b)] for a in range(52) for b in range(a + 1, 52)])
    pre_t = [float(np.quantile(combos_strength, q)) for q in A.PREFLOP_QUANTILES]
    post_t = [[float(np.quantile(strength[:, :, s], q)) for q in A.POSTFLOP_QUANTILES] for s in (1, 2, 3)]
    thresholds = [pre_t] + post_t
    buckets = np.zeros((n_deals, MAX_PLAYERS, 4), dtype=np.int8)
    for s in range(4):
        buckets[:, :, s] = np.searchsorted(np.array(thresholds[s]), strength[:, :, s], side="right")
    return {"buckets": buckets, "scores": scores, "thresholds": thresholds}


def load_or_build_pool(n_deals: int) -> dict:
    if POOL_FILE.exists():
        z = np.load(POOL_FILE, allow_pickle=False)
        if z["buckets"].shape[0] >= n_deals:
            return {"buckets": z["buckets"], "scores": z["scores"],
                    "thresholds": json.loads(str(z["thresholds"]))}
    print(f"Building deal pool with {n_deals} deals (one-time, a few minutes)...", flush=True)
    pool = build_pool(n_deals)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(POOL_FILE, buckets=pool["buckets"], scores=pool["scores"],
                        thresholds=json.dumps(pool["thresholds"]))
    return pool


# =====================================================================
# 2. Abstract game (chips in big blinds)
# =====================================================================

class GameState:
    __slots__ = ("n", "stack", "bet", "contrib", "folded", "allin", "need", "street",
                 "cur_bet", "min_raise", "n_raises", "last_aggr", "prev_aggr", "order", "ptr")

    def copy(self) -> "GameState":
        g = GameState.__new__(GameState)
        g.n, g.street, g.cur_bet, g.min_raise = self.n, self.street, self.cur_bet, self.min_raise
        g.n_raises, g.last_aggr, g.prev_aggr, g.ptr = self.n_raises, self.last_aggr, self.prev_aggr, self.ptr
        g.stack, g.bet, g.contrib = self.stack[:], self.bet[:], self.contrib[:]
        g.folded, g.allin, g.need = self.folded[:], self.allin[:], self.need[:]
        g.order = self.order
        return g


# ---- Seating / action order (seat 0 = SB, 1 = BB, n-1 = button; heads-up: seat 0 = SB + button) ----

def preflop_order(n: int) -> list[int]:
    return [0, 1] if n == 2 else list(range(2, n)) + [0, 1]


def postflop_order(n: int) -> list[int]:
    return [1, 0] if n == 2 else list(range(n))


# ---- Hand setup ----

def new_hand(n: int, stacks: list[float]) -> GameState:
    g = GameState.__new__(GameState)
    g.n = n
    g.stack = list(stacks)
    g.bet = [0.0] * n
    g.contrib = [0.0] * n
    g.folded = [False] * n
    g.allin = [False] * n
    g.street = 0
    for seat, blind in ((0, 0.5), (1, 1.0)):
        _commit(g, seat, blind)
    g.cur_bet, g.min_raise, g.n_raises = 1.0, 1.0, 0
    g.last_aggr, g.prev_aggr = None, None
    g.order = preflop_order(n)
    g.need = [not g.allin[i] for i in range(n)]
    g.ptr = 0
    return g


def _commit(g: GameState, i: int, amount: float) -> None:
    amount = min(amount, g.stack[i])
    g.stack[i] -= amount
    g.bet[i] += amount
    g.contrib[i] += amount
    if g.stack[i] <= 1e-9:
        g.stack[i] = 0.0
        g.allin[i] = True


# ---- Turn order and legal actions ----

def can_act(g: GameState, i: int) -> bool:
    return not g.folded[i] and not g.allin[i]


def current_player(g: GameState):
    # Seat to act, or None if the street is over
    order = g.order
    for k in range(len(order)):
        i = order[(g.ptr + k) % len(order)]
        if g.need[i] and can_act(g, i):
            g.ptr = (g.ptr + k) % len(order)
            return i
    return None


def legal_actions(g: GameState, i: int) -> list[int]:
    to_call = g.cur_bet - g.bet[i]
    acts = [A.FOLD, A.CALL] if to_call > 1e-9 else [A.CALL]
    others_can_act = any(can_act(g, j) for j in range(g.n) if j != i)
    if others_can_act and g.stack[i] > to_call + 1e-9 and g.n_raises < A.MAX_RAISES_ALLIN:
        pot = sum(g.contrib)
        if g.n_raises < A.MAX_RAISES:
            for a in (A.RAISE_HALF, A.RAISE_POT):
                t = A.raise_target(a, g.cur_bet, g.bet[i], g.stack[i], pot, g.min_raise)
                if t is not None and t < g.bet[i] + g.stack[i] - 1e-9:
                    acts.append(a)
        acts.append(A.ALL_IN)
    return acts


# ---- Applying actions / advancing streets ----

def apply_action(g: GameState, i: int, a: int) -> None:
    if a == A.FOLD:
        g.folded[i] = True
    elif a == A.CALL:
        _commit(g, i, g.cur_bet - g.bet[i])
    else:
        target = A.raise_target(a, g.cur_bet, g.bet[i], g.stack[i], sum(g.contrib), g.min_raise)
        _commit(g, i, target - g.bet[i])
        size = g.bet[i] - g.cur_bet
        if size > 0:
            if size >= g.min_raise:
                g.min_raise = size
            g.cur_bet = g.bet[i]
            g.n_raises += 1
            g.last_aggr = i
            for j in range(g.n):                 # everyone else must respond
                if j != i and can_act(g, j):
                    g.need[j] = True
    g.need[i] = False
    g.ptr = (g.order.index(i) + 1) % len(g.order)


def contenders(g: GameState) -> list[int]:
    return [i for i in range(g.n) if not g.folded[i]]


def next_street(g: GameState) -> bool:
    # Returns False if the hand goes straight to showdown
    if g.street == 3:
        return False
    g.street += 1
    g.bet = [0.0] * g.n
    g.cur_bet, g.min_raise, g.n_raises = 0.0, 1.0, 0
    g.prev_aggr, g.last_aggr = g.last_aggr, None
    g.order = postflop_order(g.n)
    g.ptr = 0
    g.need = [can_act(g, i) for i in range(g.n)]
    return sum(g.need) >= 2


# ---- Payouts (side pots by contribution layers) ----

def payout(g: GameState, scores) -> list[float]:
    alive = contenders(g)
    won = [0.0] * g.n
    if len(alive) == 1:
        won[alive[0]] = sum(g.contrib)
        return won
    prev = 0.0
    for level in sorted({c for c in g.contrib if c > 0}):
        layer = sum(min(c, level) - min(c, prev) for c in g.contrib)
        eligible = [i for i in alive if g.contrib[i] >= level - 1e-9] or alive
        best = max(scores[i] for i in eligible)
        winners = [i for i in eligible if scores[i] == best]
        for w in winners:
            won[w] += layer / len(winners)
        prev = level
    return won


# ---- Infoset key for a seat (same features the live bot computes) ----

def features(g: GameState, i: int, bucket: int) -> int:
    others = [j for j in contenders(g) if j != i]
    pos = g.order.index(i)
    behind = sum(1 for j in g.order[pos + 1:] if can_act(g, j))
    to_call = g.cur_bet - g.bet[i]
    pot = sum(g.contrib)
    eff = min(g.stack[i], max((g.stack[j] for j in others), default=0.0))
    init = 0 if g.prev_aggr is None or g.street == 0 else (1 if g.prev_aggr == i else 2)
    return A.infoset_key(g.street, bucket, len(others), behind, g.n_raises, to_call, pot, eff, init)


# =====================================================================
# 3. External-sampling MCCFR
# =====================================================================

class Trainer:
    def __init__(self, pool: dict, seed: int = 0):
        self.buckets = pool["buckets"]
        self.scores = pool["scores"]
        self.regret: dict[int, list[float]] = {}   # cumulative regrets
        self.strat: dict[int, list[float]] = {}    # cumulative strategy (for the average)
        self.visits: dict[int, int] = {}
        self.rng = random.Random(seed)
        self.iteration = 0
        self.prune = False

    # ---- Regret matching ----
    def strategy(self, key: int, legal: list[int]) -> list[float]:
        r = self.regret.get(key)
        if r is None:
            r = self.regret[key] = [0.0] * A.N_ACTIONS
        pos = [r[a] if r[a] > 0 else 0.0 for a in legal]
        s = sum(pos)
        if s > 0:
            return [p / s for p in pos]
        return [1.0 / len(legal)] * len(legal)

    # ---- Tree walk; returns the traverser's utility ----
    def traverse(self, g: GameState, traverser: int, deal: int) -> float:
        # Advance through street ends / terminal states
        while True:
            alive = contenders(g)
            if len(alive) == 1:
                return payout(g, None)[traverser] - g.contrib[traverser]
            i = current_player(g)
            if i is None:
                if not next_street(g):
                    sc = self.scores[deal]
                    return payout(g, sc)[traverser] - g.contrib[traverser]
                continue
            break

        legal = legal_actions(g, i)
        key = features(g, i, int(self.buckets[deal, i, g.street]))
        sigma = self.strategy(key, legal)

        # Opponent node: add to average strategy, sample one action
        if i != traverser:
            st = self.strat.get(key)
            if st is None:
                st = self.strat[key] = [0.0] * A.N_ACTIONS
            for a, p in zip(legal, sigma):
                st[a] += p
            self.visits[key] = self.visits.get(key, 0) + 1
            a = self.rng.choices(legal, sigma)[0]
            child = g.copy()
            apply_action(child, i, a)
            return self.traverse(child, traverser, deal)

        # Traverser node: try every action (with pruning), update regrets
        regrets = self.regret[key]
        utils = {}
        node_util = 0.0
        explored = []
        for a, p in zip(legal, sigma):
            if self.prune and regrets[a] < -300 and g.street < 3 and self.rng.random() < 0.95:
                continue
            child = g.copy()
            apply_action(child, i, a)
            utils[a] = self.traverse(child, traverser, deal)
            explored.append((a, p))
        if not explored:
            return 0.0
        total_p = sum(p for _, p in explored) or 1.0
        for a, p in explored:
            node_util += p / total_p * utils[a]
        for a, _ in explored:
            regrets[a] = max(regrets[a] + utils[a] - node_util, -1e6)
        return node_util

    # ---- One iteration: random deal, table size, stacks; every seat traverses ----
    def run_iteration(self) -> None:
        self.iteration += 1
        n = self.rng.choices([6, 5, 4, 3, 2], [0.5, 0.15, 0.12, 0.12, 0.11])[0]
        deal = self.rng.randrange(len(self.buckets))
        stacks = [self.rng.uniform(12, 110) for _ in range(n)]
        for traverser in range(n):
            g = new_hand(n, stacks)
            self.traverse(g, traverser, deal)

    # ---- Linear CFR discount ----
    def discount(self, factor: float) -> None:
        for d in (self.regret, self.strat):
            for v in d.values():
                for a in range(A.N_ACTIONS):
                    v[a] *= factor


# =====================================================================
# 4. Training loop, workers, saving
# =====================================================================

def train_worker(args) -> tuple:
    seed, iterations, seconds, n_deals = args
    pool = load_or_build_pool(n_deals)
    t = Trainer(pool, seed)
    start = time.time()
    discount_every, last_discount = 2000, 0
    report = time.time()
    while True:
        elapsed = time.time() - start
        if (iterations and t.iteration >= iterations) or (seconds and elapsed >= seconds):
            break
        t.run_iteration()
        frac_done = (t.iteration / iterations) if iterations else (elapsed / seconds)
        # Discount during the first 40%
        if frac_done < 0.4 and t.iteration - last_discount >= discount_every:
            k = t.iteration // discount_every
            t.discount(k / (k + 1))
            last_discount = t.iteration
        # Pruning after the first 15%
        t.prune = frac_done > 0.15
        if seed == 0 and time.time() - report > 30:
            report = time.time()
            print(f"  worker0: {t.iteration} iterations, {len(t.regret)} infosets, "
                  f"{100 * frac_done:.0f}% done", flush=True)
    return t.strat, t.visits, t.iteration, pool["thresholds"]


def save_strategy(strat: dict, visits: dict, thresholds, iterations: int, path: Path) -> None:
    # Normalize cumulative strategies into probabilities
    out = {}
    for key, s in strat.items():
        total = sum(s)
        if total <= 0:
            continue
        out[str(key)] = [round(x / total, 4) for x in s] + [int(visits.get(key, 0))]
    meta = {"thresholds": thresholds, "iterations": iterations, "n_infosets": len(out),
            "actions": A.ACTION_NAMES, "format": "key -> [p_fold, p_call, p_half, p_pot, p_allin, visits]"}
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump({"meta": meta, "strategy": out}, f)
    print(f"Saved {len(out)} infosets from {iterations} iterations to {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the CFR strategy for the poker bot.")
    ap.add_argument("--iterations", type=int, default=0, help="iterations per worker (0 = use --minutes)")
    ap.add_argument("--minutes", type=float, default=20.0, help="training time if --iterations is 0")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--deals", type=int, default=30000, help="size of the precomputed deal pool")
    ap.add_argument("--out", type=Path, default=STRATEGY_FILE)
    args = ap.parse_args()

    # Build pool once, then run workers in parallel
    load_or_build_pool(args.deals)
    seconds = 0 if args.iterations else args.minutes * 60
    jobs = [(w, args.iterations, seconds, args.deals) for w in range(args.workers)]
    print(f"Training with {args.workers} worker(s)...", flush=True)
    if args.workers == 1:
        results = [train_worker(jobs[0])]
    else:
        with mp.Pool(args.workers) as p:
            results = p.map(train_worker, jobs)

    # Merge workers' average strategies
    strat, visits, total_it = {}, {}, 0
    for s, v, it, thresholds in results:
        total_it += it
        for k, arr in s.items():
            acc = strat.setdefault(k, [0.0] * A.N_ACTIONS)
            for a in range(A.N_ACTIONS):
                acc[a] += arr[a]
        for k, c in v.items():
            visits[k] = visits.get(k, 0) + c
    save_strategy(strat, visits, thresholds, total_it, args.out)


if __name__ == "__main__":
    main()
