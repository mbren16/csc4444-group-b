# Card encoding and a fast vectorized (numpy) hand evaluator.
# Cards are ints 0..51: rank = card // 4 (0 = deuce .. 12 = ace), suit = card % 4.
from __future__ import annotations

import numpy as np

SUITS = {"hearts": 0, "diamonds": 1, "clubs": 2, "spades": 3}
RANK_CHARS = "23456789TJQKA"
SUIT_CHARS = "hdcs"


# ---- Card conversions ----

def make_card(rank: int, suit: int) -> int:
    # rank 2..14, suit 0..3 -> card id
    return (rank - 2) * 4 + suit


def from_server(card: dict) -> int:
    # server card {"rank": 14, "suit": "spades"} -> card id
    return make_card(int(card["rank"]), SUITS[card["suit"]])


def card_str(card: int) -> str:
    return RANK_CHARS[card // 4] + SUIT_CHARS[card % 4]


def parse(text: str) -> list[int]:
    # "As Kd 7h" -> card ids (used in tests)
    out = []
    for token in text.split():
        out.append(RANK_CHARS.index(token[0].upper()) * 4 + SUIT_CHARS.index(token[1].lower()))
    return out


# ---- Lookup tables over 13-bit rank masks ----

def _build_tables():
    high = np.full(8192, -1, dtype=np.int64)      # highest set bit
    straight = np.full(8192, -1, dtype=np.int64)  # high card of best straight
    top = np.zeros((6, 8192), dtype=np.int64)      # mask keeping only the top n bits
    for m in range(1, 8192):
        high[m] = m.bit_length() - 1
        for h in range(12, 3, -1):
            window = 0b11111 << (h - 4)
            if m & window == window:
                straight[m] = h
                break
        else:
            if m & 0b1000000001111 == 0b1000000001111:   # A-2-3-4-5 wheel
                straight[m] = 3
        for n in range(1, 6):
            kept, x = 0, m
            for _ in range(n):
                if not x:
                    break
                b = 1 << (x.bit_length() - 1)
                kept |= b
                x &= ~b
            top[n, m] = kept
    return high, straight, top


HIGH, STRAIGHT, TOP = _build_tables()
_SHIFT = np.int64(1) << np.arange(13, dtype=np.int64)
_POP = np.array([bin(i).count("1") for i in range(8192)], dtype=np.int64)   # popcount table

CAT_NAMES = ["high card", "pair", "two pair", "trips", "straight", "flush",
             "full house", "quads", "straight flush"]


# ---- Evaluator: (N, 5..7) cards -> (N,) scores, higher is better ----

def evaluate(cards: np.ndarray) -> np.ndarray:
    cards = np.asarray(cards, dtype=np.int64)
    if cards.ndim == 1:
        cards = cards[None, :]
    ranks = cards // 4
    suits = cards % 4
    n = cards.shape[0]

    # Count ranks and suits per hand
    rc = np.zeros((n, 13), dtype=np.int64)
    sc = np.zeros((n, 4), dtype=np.int64)
    rows = np.arange(n)
    for j in range(cards.shape[1]):
        rc[rows, ranks[:, j]] += 1
        sc[rows, suits[:, j]] += 1

    # Rank masks: present / paired / tripled / quadded
    m1 = ((rc >= 1) * _SHIFT).sum(1)
    m2 = ((rc >= 2) * _SHIFT).sum(1)
    m3 = ((rc >= 3) * _SHIFT).sum(1)
    m4 = ((rc >= 4) * _SHIFT).sum(1)

    # Flush detection and the ranks in the flush suit
    flush_suit = sc.argmax(1)
    is_flush = sc[rows, flush_suit] >= 5
    in_suit = suits == flush_suit[:, None]
    fmask = (np.where(in_suit, np.int64(1) << ranks, 0)).sum(1)
    fmask = np.where(is_flush, fmask, 0)

    # Straights
    sf_high = np.where(is_flush, STRAIGHT[fmask], -1)
    st_high = STRAIGHT[m1]

    # Group ranks used for pairs / trips / quads / full house
    q = HIGH[m4]
    t = HIGH[m3]
    t_bit = np.where(t >= 0, np.int64(1) << np.maximum(t, 0), 0)
    pair_after_trip = HIGH[m2 & ~t_bit]
    p = HIGH[m2]
    p_bit = np.where(p >= 0, np.int64(1) << np.maximum(p, 0), 0)
    two_pairs = TOP[2][m2]
    n_pairs = _POP[m2]

    # Score = category | primary | kicker; apply weakest to strongest so stronger overwrites
    cat = np.zeros(n, dtype=np.int64)
    a = TOP[5][m1]
    b = np.zeros(n, dtype=np.int64)

    # One pair
    pair = p >= 0
    cat = np.where(pair, 1, cat)
    a = np.where(pair, p, a)
    b = np.where(pair, TOP[3][m1 & ~p_bit], b)

    # Two pair
    tp = n_pairs >= 2
    cat = np.where(tp, 2, cat)
    a = np.where(tp, two_pairs, a)
    b = np.where(tp, TOP[1][m1 & ~two_pairs], b)

    # Trips
    trips = t >= 0
    cat = np.where(trips, 3, cat)
    a = np.where(trips, t, a)
    b = np.where(trips, TOP[2][m1 & ~t_bit], b)

    # Straight
    st = st_high >= 0
    cat = np.where(st, 4, cat)
    a = np.where(st, st_high, a)
    b = np.where(st, 0, b)

    # Flush
    cat = np.where(is_flush, 5, cat)
    a = np.where(is_flush, TOP[5][fmask], a)
    b = np.where(is_flush, 0, b)

    # Full house
    fh = trips & (pair_after_trip >= 0)
    cat = np.where(fh, 6, cat)
    a = np.where(fh, t, a)
    b = np.where(fh, pair_after_trip, b)

    # Quads
    quads = q >= 0
    q_bit = np.where(quads, np.int64(1) << np.maximum(q, 0), 0)
    cat = np.where(quads, 7, cat)
    a = np.where(quads, q, a)
    b = np.where(quads, TOP[1][m1 & ~q_bit], b)

    # Straight flush
    sf = sf_high >= 0
    cat = np.where(sf, 8, cat)
    a = np.where(sf, sf_high, a)
    b = np.where(sf, 0, b)

    return (cat << 28) | (a << 14) | b


def category(score: int) -> str:
    return CAT_NAMES[int(score) >> 28]
