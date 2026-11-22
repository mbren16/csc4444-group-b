# Hand strength and equity (Monte Carlo, vectorized with numpy).
#   hu_strength  -> chance to beat ONE random hand (used for CFR buckets)
#   range_equity -> chance to win vs the actual opponents' estimated ranges (used for exploitation)
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from .cards import evaluate

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PREFLOP_FILE = DATA_DIR / "preflop_equity.npy"

_rng = np.random.default_rng()


# ---- Preflop: 169 starting-hand classes ----

def hand_class(c1: int, c2: int) -> int:
    # 13x13 grid index: pairs on the diagonal, suited [hi][lo], offsuit [lo][hi]
    r1, r2 = c1 // 4, c2 // 4
    hi, lo = max(r1, r2), min(r1, r2)
    if r1 == r2:
        return hi * 13 + hi
    if c1 % 4 == c2 % 4:
        return hi * 13 + lo
    return lo * 13 + hi


def _compute_preflop_table(samples: int = 6000) -> np.ndarray:
    table = np.zeros(169)
    for hi in range(13):
        for lo in range(13):
            if hi == lo:                 # pair
                c1, c2 = hi * 4, hi * 4 + 1
            elif hi > lo:                # suited
                c1, c2 = hi * 4, lo * 4
            else:                        # offsuit
                c1, c2 = lo * 4, hi * 4 + 1
            table[hand_class(c1, c2)] = hu_strength([c1, c2], [], samples)
    return table


_PREFLOP = None
_COMBO_PCT = None


def preflop_table() -> np.ndarray:
    # Load (or build once and save) the preflop strength table
    global _PREFLOP
    if _PREFLOP is None:
        if PREFLOP_FILE.exists():
            _PREFLOP = np.load(PREFLOP_FILE)
        else:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            _PREFLOP = _compute_preflop_table()
            np.save(PREFLOP_FILE, _PREFLOP)
    return _PREFLOP


def combo_percentile() -> np.ndarray:
    # pct[c1, c2] = share of all 1326 starting hands that are weaker
    global _COMBO_PCT
    if _COMBO_PCT is None:
        table = preflop_table()
        combos = list(itertools.combinations(range(52), 2))
        eq = np.array([table[hand_class(a, b)] for a, b in combos])
        order = eq.argsort(kind="stable")
        pct = np.empty(len(combos))
        pct[order] = np.arange(len(combos)) / (len(combos) - 1)
        mat = np.zeros((52, 52))
        for (a, b), p in zip(combos, pct):
            mat[a, b] = mat[b, a] = p
        _COMBO_PCT = mat
    return _COMBO_PCT


# ---- Sampling helpers ----

def _deck_without(dead) -> np.ndarray:
    mask = np.ones(52, dtype=bool)
    mask[list(dead)] = False
    return np.nonzero(mask)[0]


def _sample_rows(deck: np.ndarray, rows: int, k: int, rng=None) -> np.ndarray:
    # rows x k cards, no repeats within a row
    rng = rng or _rng
    keys = rng.random((rows, deck.size))
    idx = np.argpartition(keys, k - 1, axis=1)[:, :k] if k < deck.size else np.argsort(keys, 1)
    return deck[idx]


# ---- Heads-up strength (bucket metric) ----

def hu_strength(hole, board, samples: int = 1000, rng=None) -> float:
    hole, board = list(hole), list(board)

    # Preflop: table lookup
    if not board and _PREFLOP is not None and samples <= 6000:
        return float(_PREFLOP[hand_class(*hole)])
    deck = _deck_without(hole + board)
    need = 5 - len(board)

    # River: exact, every opponent hand
    if need == 0:
        opp = np.array(list(itertools.combinations(deck, 2)))
        n = len(opp)
        mine = evaluate(np.array([hole + board]))[0]
        theirs = evaluate(np.hstack([opp, np.tile(board, (n, 1))]))
        return float(((mine > theirs) + 0.5 * (mine == theirs)).mean())

    # Flop/turn: random runouts and opponent hands
    draw = _sample_rows(deck, samples, need + 2, rng)
    runout = draw[:, :need]
    opp = draw[:, need:]
    base = np.tile(np.array(board, dtype=np.int64), (samples, 1)) if board else np.zeros((samples, 0), np.int64)
    full_board = np.hstack([base, runout])
    mine = evaluate(np.hstack([np.tile(hole, (samples, 1)), full_board]))
    theirs = evaluate(np.hstack([opp, full_board]))
    return float(((mine > theirs) + 0.5 * (mine == theirs)).mean())


# ---- Range-weighted multiway equity (exploitation metric) ----

def range_equity(hole, board, opponents: list[dict], samples: int = 2500, rng=None) -> float:
    # opponents: [{"pre_width": 0..1, "post_width": 0..1}, ...]
    rng = rng or _rng
    hole, board = list(hole), list(board)
    k = max(1, len(opponents))
    need = 5 - len(board)

    # Deal runouts + opponent hands, score our hand
    deck = _deck_without(hole + board)
    draw = _sample_rows(deck, samples, need + 2 * k, rng)
    runout = draw[:, :need]
    base = np.tile(np.array(board, dtype=np.int64), (samples, 1)) if board else np.zeros((samples, 0), np.int64)
    full_board = np.hstack([base, runout])
    mine = evaluate(np.hstack([np.tile(hole, (samples, 1)), full_board]))
    pct = combo_percentile()

    weight = np.ones(samples)
    best_opp = np.full(samples, -1, dtype=np.int64)
    street_now = np.array(board, dtype=np.int64)
    for j, opp in enumerate(opponents or [{}]):
        oh = draw[:, need + 2 * j: need + 2 * j + 2]
        score = evaluate(np.hstack([oh, full_board]))
        pre_w = float(opp.get("pre_width", 1.0))
        post_w = float(opp.get("post_width", 1.0))

        # Weight by preflop range
        pre_pct = pct[oh[:, 0], oh[:, 1]]
        w = _soft_keep(pre_pct, pre_w)

        # Weight by postflop betting range (relative to their preflop range)
        if post_w < 0.999:
            if len(board) >= 3:
                now = evaluate(np.hstack([oh, np.tile(street_now, (samples, 1))]))
                mix = {3: 0.6, 4: 0.8, 5: 1.0}[len(board)]
                strength = mix * _rank_pct(now) + (1 - mix) * pre_pct
            else:
                strength = pre_pct
            w = w * _soft_keep(_weighted_pct(strength, w), post_w)
        weight *= w
        best_opp = np.maximum(best_opp, score)

    # Weighted win rate (ties count half)
    win = (mine > best_opp).astype(float) + 0.5 * (mine == best_opp)
    total = weight.sum()
    if total < 1e-6:
        return float(win.mean())
    return float((win * weight).sum() / total)


# ---- Range-weighting helpers ----

def _rank_pct(scores: np.ndarray) -> np.ndarray:
    order = scores.argsort(kind="stable")
    pct = np.empty(len(scores))
    pct[order] = np.arange(len(scores)) / max(1, len(scores) - 1)
    return pct


def _weighted_pct(strength: np.ndarray, weight: np.ndarray) -> np.ndarray:
    order = strength.argsort(kind="stable")
    cum = np.cumsum(weight[order])
    pct = np.empty(len(strength))
    pct[order] = cum / max(cum[-1], 1e-9)
    return pct


def _soft_keep(strength: np.ndarray, width: float) -> np.ndarray:
    # ~1 for the top `width` share of hands, fading to ~0 below
    width = min(max(width, 0.02), 1.0)
    softness = 0.01 + 0.12 * width
    if width >= 0.999:
        return np.ones_like(strength)
    cut = 1.0 - width
    return 1.0 / (1.0 + np.exp(-(strength - cut) / softness))
