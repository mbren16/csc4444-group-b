# Game abstraction shared by the CFR trainer and the live bot:
# card buckets, the 5 abstract actions, and the infoset key.
from __future__ import annotations

# ---- Abstract actions ----
FOLD, CALL, RAISE_HALF, RAISE_POT, ALL_IN = range(5)
N_ACTIONS = 5
ACTION_NAMES = ["fold", "check/call", "raise 1/2 pot", "raise pot", "all-in"]
RAISE_FRACTIONS = {RAISE_HALF: 0.5, RAISE_POT: 1.0}
MAX_RAISES = 3          # after this many raises on a street, only all-in can re-raise
MAX_RAISES_ALLIN = 4    # after this, no more raising

# ---- Card buckets (percentiles of hand strength) ----
PREFLOP_QUANTILES = [0.15, 0.30, 0.45, 0.60, 0.70, 0.78, 0.85, 0.91, 0.96]     # 10 buckets
POSTFLOP_QUANTILES = [0.20, 0.40, 0.55, 0.70, 0.80, 0.88, 0.94]               # 8 buckets


def bucket_of(strength: float, thresholds: list[float]) -> int:
    b = 0
    for t in thresholds:
        if strength >= t:
            b += 1
        else:
            break
    return b


# ---- Situation features ----

def call_price_class(to_call: float, pot: float) -> int:
    # 0 = free, 1..4 = increasingly expensive vs the pot
    if to_call <= 0:
        return 0
    r = to_call / max(pot, 1e-9)
    if r <= 0.25:
        return 1
    if r <= 0.40:
        return 2
    if r <= 0.58:
        return 3
    return 4


def spr_class(eff_stack: float, pot: float) -> int:
    # stack-to-pot ratio class
    r = eff_stack / max(pot, 1e-9)
    if r < 1.0:
        return 0
    if r < 2.5:
        return 1
    if r < 6.0:
        return 2
    return 3


# ---- Infoset key ----

def infoset_key(street: int, bucket: int, n_opp: int, behind: int, n_raises: int,
                to_call: float, pot: float, eff_stack: float, initiative: int) -> int:
    # initiative: 0 = none/preflop, 1 = we bet last street, 2 = someone else did
    k = street
    k = k * 10 + bucket
    k = k * 4 + min(max(n_opp, 1), 3)       # opponents in hand (cap 3)
    k = k * 5 + min(behind, 4)              # opponents to act after us (cap 4)
    k = k * 4 + min(n_raises, 3)            # raises this street (cap 3)
    k = k * 5 + call_price_class(to_call, pot)
    k = k * 4 + spr_class(eff_stack, pot)
    k = k * 3 + initiative
    return k


def describe_key(k: int) -> str:
    # readable version of a key (debugging / presentation)
    initiative = k % 3; k //= 3
    spr = k % 4; k //= 4
    price = k % 5; k //= 5
    raises = k % 4; k //= 4
    behind = k % 5; k //= 5
    n_opp = k % 4; k //= 4
    bucket = k % 10; k //= 10
    street = k
    return (f"{['preflop', 'flop', 'turn', 'river'][street]} bucket={bucket} opps={n_opp} "
            f"behind={behind} raises={raises} price={price} spr={spr} init={['none', 'me', 'other'][initiative]}")


# ---- Bet sizing ----

def raise_target(action: int, cur_bet: float, my_bet: float, my_stack: float,
                 pot: float, min_raise: float) -> float | None:
    # Street-total bet for an abstract raise; None if raising isn't possible
    to_call = cur_bet - my_bet
    max_total = my_bet + my_stack
    if my_stack <= to_call:
        return None
    if action == ALL_IN:
        return max_total
    target = cur_bet + RAISE_FRACTIONS[action] * (pot + to_call)
    target = max(target, cur_bet + min_raise)
    if target - my_bet >= 0.85 * my_stack:   # nearly all-in anyway: shove
        return max_total
    return target
