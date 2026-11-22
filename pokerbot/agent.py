# Decision agent: CFR baseline strategy + opponent-model exploitation.
# Pipeline: read table -> bucket hand -> CFR lookup -> exploit -> risk control -> sample action.
from __future__ import annotations

import math
import random
from pathlib import Path

from . import abstraction as A
from .cards import card_str, from_server
from .equity import hu_strength, preflop_table, hand_class, range_equity
from .opponent_model import OpponentModel, PROFILE_FILE
from .strategy import CFRStrategy, DEFAULT_PATH
from .tracker import STREETS, HandTracker

# ---- Tuning ----
EXPLOIT_BASE = 0.25      # exploitation strength with no observations
EXPLOIT_GAIN = 0.65      # extra strength as confidence grows

# Bucket thresholds used only if the strategy file is missing
FALLBACK_THRESHOLDS = [
    [0.39, 0.44, 0.48, 0.525, 0.553, 0.578, 0.597, 0.632, 0.661],
    [0.31, 0.42, 0.51, 0.60, 0.69, 0.77, 0.85],
    [0.26, 0.40, 0.51, 0.64, 0.74, 0.83, 0.90],
    [0.19, 0.39, 0.54, 0.71, 0.81, 0.90, 0.95],
]


class Agent:
    # ---- Setup ----
    def __init__(self, player_id: str, strategy_path: Path = DEFAULT_PATH,
                 profile_path: Path | None = PROFILE_FILE, exploit: bool = True,
                 log=print, seed: int | None = None, verbose: bool = True):
        self.me = player_id
        self.cfr = CFRStrategy(strategy_path)
        self.thresholds = self.cfr.thresholds or FALLBACK_THRESHOLDS
        self.model = OpponentModel(player_id, profile_path)
        self.tracker = HandTracker(player_id)
        self.exploit = exploit
        self.log = log if verbose else (lambda *a, **k: None)
        self.rng = random.Random(seed)
        preflop_table()
        if not self.cfr.loaded:
            self.log("WARNING: no trained strategy found; using the fallback heuristic. "
                     "Run: python -m pokerbot.cfr_train")

    # ---- Watch every state (learning) ----
    def observe(self, state: dict) -> None:
        self.tracker.observe(state)
        for hand in self.tracker.pop_completed():
            self.model.update_hand(hand)

    # ---- Make a decision ----
    def act(self, state: dict) -> dict:
        self.observe(state)
        ctx = self._context(state)
        legal = self._legal(ctx)

        # Bucket the hand
        if ctx["street"] == 0:
            strength = float(preflop_table()[hand_class(*ctx["hole"])])
        else:
            strength = hu_strength(ctx["hole"], ctx["board"], samples=1500)
        bucket = A.bucket_of(strength, self.thresholds[ctx["street"]])

        # CFR lookup (heuristic if missing)
        probs, key, source = self.cfr.lookup(ctx["street"], bucket, ctx["n_opp"], ctx["behind"], ctx["n_raises"],
                                            ctx["to_call"], ctx["pot"], ctx["eff"], ctx["init"], legal)
        if probs is None:
            probs = self._heuristic(strength, ctx, legal)
            source = "heuristic"
        dist = {a: p for a, p in zip(legal, probs)}
        cfr_dist = dict(dist)

        # Exploitation + risk control
        notes = []
        eq = None
        if self.exploit:
            dist, eq, notes = self._exploit(dist, ctx, legal, bucket)
        dist = self._safety(dist, ctx, eq if eq is not None else strength, legal)

        # Sample an action and convert to a server message
        actions = list(dist)
        weights = [max(dist[a], 0.0) for a in actions]
        choice = self.rng.choices(actions, weights)[0] if sum(weights) > 0 else A.CALL
        msg = self._to_message(choice, ctx)

        # Log the decision
        self.log(f"[hand {state.get('hand_number')} {['PRE', 'FLOP', 'TURN', 'RIVER'][ctx['street']]}] "
                 f"{' '.join(card_str(c) for c in ctx['hole'])} | {' '.join(card_str(c) for c in ctx['board'])} "
                 f"pot={ctx['pot']} call={ctx['to_call']} strength={strength:.2f} bucket={bucket} "
                 f"{'eq=%.2f ' % eq if eq is not None else ''}cfr({source})={_fmt(cfr_dist)} "
                 f"final={_fmt(dist)} -> {msg['action']}{' ' + str(msg.get('amount')) if msg.get('amount') else ''}"
                 + (f"  notes: {'; '.join(notes)}" if notes else ""))
        return msg

    # ---- Read the table into features ----
    def _context(self, s: dict) -> dict:
        players = s["players"]
        me = next(p for p in players if p["id"] == self.me)
        street = STREETS[s["phase"]]
        bb = s.get("big_blind", 20)

        # Action order this street (preflop starts left of BB, postflop left of dealer)
        seats = [p["id"] for p in players if p["hole_cards"]]
        anchor = s.get("big_blind_player") if street == 0 else s.get("dealer")
        if anchor in seats:
            k = seats.index(anchor)
            order = seats[k + 1:] + seats[:k + 1]
        else:
            order = seats

        # Opponents still in, and how many act after us
        by_id = {p["id"]: p for p in players}
        opp_in = [pid for pid in seats if pid != self.me and not by_id[pid]["folded"]]
        others_can_act = [pid for pid in opp_in if not by_id[pid]["all_in"]]
        my_pos = order.index(self.me) if self.me in order else 0
        behind = sum(1 for pid in order[my_pos + 1:] if pid in others_can_act)

        # Raises / initiative from the hand tracker
        hand = self.tracker.hand
        if hand is not None and hand.hand_number == s["hand_number"]:
            n_raises = hand.raises[street]
            prev_aggr = hand.last_aggressor[street - 1] if street > 0 else None
            aggressor = hand.last_aggressor[street]
        else:
            hand = None
            n_raises = int(s["current_bet"] > (bb if street == 0 else 0))
            prev_aggr, aggressor = None, None
        init = 0 if prev_aggr is None else (1 if prev_aggr == self.me else 2)

        # Money
        to_call = max(0, s["current_bet"] - me["bet"])
        eff = min(me["stack"], max((by_id[pid]["stack"] for pid in opp_in), default=0))

        # Who entered the pot voluntarily preflop
        voluntary = set()
        if hand is not None and street == 0:
            voluntary = {e["player"] for e in hand.events if e["street"] == 0 and e["action"] in ("call", "raise")}

        return {
            "state": s, "street": street, "bb": bb, "me": me, "hole": [from_server(c) for c in me["hole_cards"]],
            "board": [from_server(c) for c in s["community_cards"]], "pot": s["pot"], "to_call": to_call,
            "cur_bet": s["current_bet"], "min_raise": s["minimum_raise"], "stack": me["stack"], "bet": me["bet"],
            "opp_in": opp_in, "others_can_act": others_can_act, "behind": behind, "order": order,
            "behind_ids": [pid for pid in order[my_pos + 1:] if pid in others_can_act],
            "n_opp": len(opp_in), "n_raises": n_raises, "init": init, "eff": eff, "hand": hand,
            "aggressor": aggressor, "voluntary": voluntary,
            "unopened": street == 0 and s["current_bet"] <= bb,
        }

    # ---- Legal abstract actions (same rules as training) ----
    def _legal(self, ctx) -> list[int]:
        acts = [A.FOLD, A.CALL] if ctx["to_call"] > 0 else [A.CALL]
        if ctx["others_can_act"] and ctx["stack"] > ctx["to_call"] and ctx["n_raises"] < A.MAX_RAISES_ALLIN:
            if ctx["n_raises"] < A.MAX_RAISES:
                for a in (A.RAISE_HALF, A.RAISE_POT):
                    t = A.raise_target(a, ctx["cur_bet"], ctx["bet"], ctx["stack"], ctx["pot"], ctx["min_raise"])
                    if t is not None and t < ctx["bet"] + ctx["stack"]:
                        acts.append(a)
            acts.append(A.ALL_IN)
        return acts

    # ---- Fallback rules if CFR has no entry ----
    def _heuristic(self, strength, ctx, legal):
        n = max(1, ctx["n_opp"])
        eq = strength ** n
        d = {a: 0.0 for a in legal}
        value = A.RAISE_POT if A.RAISE_POT in d else (A.RAISE_HALF if A.RAISE_HALF in d else None)
        if ctx["to_call"] > 0:
            req = ctx["to_call"] / (ctx["pot"] + ctx["to_call"])
            if eq > req + 0.2 and value is not None:
                d[value], d[A.CALL] = 0.4, 0.6
            elif eq > req:
                d[A.CALL] = 1.0
            else:
                d[A.FOLD] = 1.0
        else:
            if eq > 0.6 and value is not None:
                d[value], d[A.CALL] = 0.6, 0.4
            else:
                d[A.CALL] = 1.0
        return [d[a] for a in legal]

    # ---- Exploitation layer ----
    def _exploit(self, dist, ctx, legal, bucket):
        notes = []
        street, hand = ctx["street"], ctx["hand"]

        # Which opponents matter, and how much we trust their profiles
        if street == 0:
            relevant = [pid for pid in ctx["opp_in"] if pid in ctx["voluntary"]]
            if not relevant and not ctx["unopened"]:
                relevant = ctx["opp_in"]
        else:
            relevant = ctx["opp_in"]
        conf_ids = relevant or ctx["opp_in"]
        conf = sum(self.model.get(p).confidence for p in conf_ids) / max(1, len(conf_ids))
        alpha = EXPLOIT_BASE + EXPLOIT_GAIN * conf

        value_act = next((a for a in (A.RAISE_POT, A.RAISE_HALF, A.ALL_IN) if a in dist), None)
        bluff_act = next((a for a in (A.RAISE_HALF, A.RAISE_POT) if a in dist), None)
        raises = [a for a in (A.RAISE_HALF, A.RAISE_POT, A.ALL_IN) if a in dist]

        # Preflop, unopened pot: steal / tighten / size up
        if ctx["unopened"] and ctx["to_call"] > 0:
            fold_all = self.model.fold_probability(ctx["behind_ids"] or ctx["opp_in"], 0)
            if fold_all > 0.35 and bucket >= 3 and bluff_act is not None:
                f = alpha * min(1.0, (fold_all - 0.35) / 0.25)
                _move(dist, A.FOLD, bluff_act, f)
                notes.append(f"steal: table folds {fold_all:.0%} to raises")
            if fold_all < 0.12 and bucket <= 4:
                for a in raises:
                    _move(dist, a, A.FOLD, alpha * 0.5)
                notes.append("callers behind: tighten opens")
            if fold_all < 0.20 and bucket >= 7 and A.RAISE_POT in dist and A.RAISE_HALF in dist:
                _move(dist, A.RAISE_HALF, A.RAISE_POT, alpha)
                notes.append("raise bigger for value vs callers")
            return dist, None, notes

        # Equity vs estimated ranges
        ranges = self.model.ranges(hand, relevant, street) if relevant else []
        if not ranges:
            return dist, None, notes
        eq = range_equity(ctx["hole"], ctx["board"], ranges, samples=4000)

        if ctx["to_call"] > 0:
            # Facing a bet: equity vs pot odds
            req = ctx["to_call"] / (ctx["pot"] + ctx["to_call"])
            margin = eq - req
            scale = 0.6 if street == 0 else 1.0
            aggr_id = ctx["aggressor"]
            aggr = self.model.get(aggr_id) if aggr_id and aggr_id != self.me else None

            # Calling would put us all-in
            if ctx["to_call"] >= ctx["stack"]:
                target_call = 1.0 / (1.0 + math.exp(-(margin - 0.02) / 0.03))
                a2 = 0.5 + 0.4 * conf
                tot_fold = dist.get(A.FOLD, 0.0) + dist.get(A.CALL, 0.0)
                cur_call = dist.get(A.CALL, 0.0) / tot_fold if tot_fold > 0 else 0.5
                new_call = (1 - a2) * cur_call + a2 * target_call
                dist[A.CALL], dist[A.FOLD] = tot_fold * new_call, tot_fold * (1 - new_call)
                notes.append(f"all-in call: need {req:.0%}, have {eq:.0%}")
            # Profitable call
            elif margin > 0.04:
                _move(dist, A.FOLD, A.CALL, alpha * scale * min(1.0, margin / 0.12))
                notes.append(f"call: equity {eq:.0%} beats price {req:.0%}"
                             + (f" vs {aggr.style}" if aggr else ""))
            # Unprofitable call
            elif margin < -0.04:
                _move(dist, A.CALL, A.FOLD, alpha * min(1.0, -margin / 0.12))
                notes.append(f"fold: equity {eq:.0%} below price {req:.0%}")

            # Bluff-raises only if they fold enough
            if eq < 0.40 and raises:
                fold_all = self.model.fold_probability(ctx["opp_in"], street)
                for a in raises:
                    be = self._breakeven(a, ctx)
                    if fold_all < be:
                        _move(dist, a, A.FOLD if margin < 0 else A.CALL, min(1.0, 1.2 * alpha) * min(1.0, (be - fold_all) / 0.10))
                if fold_all < self._breakeven(raises[0], ctx):
                    notes.append(f"fewer bluff-raises: they fold only {fold_all:.0%}")

            # Value raise with a strong hand
            if eq > 0.68 and value_act is not None and ctx["to_call"] < ctx["stack"]:
                _move(dist, A.CALL, value_act, alpha * min(1.0, (eq - 0.68) / 0.2))
                notes.append("raise for value")
        else:
            # Free to check or bet
            fold_all = self.model.fold_probability(ctx["opp_in"], street)

            # Weak hand: bluff only when the fold rate beats break-even
            if eq < 0.35:
                for a in raises:
                    be = self._breakeven(a, ctx)
                    if fold_all < be:
                        _move(dist, a, A.CALL, min(1.0, 1.2 * alpha) * min(1.0, (be - fold_all) / 0.10))
                if raises and fold_all < self._breakeven(raises[0], ctx):
                    notes.append(f"fewer bluffs: opponents fold only {fold_all:.0%}")
                if bluff_act is not None and fold_all > self._breakeven(bluff_act, ctx) + 0.10:
                    _move(dist, A.CALL, bluff_act, 0.6 * alpha * min(1.0, (fold_all - self._breakeven(bluff_act, ctx)) / 0.2))
                    notes.append(f"bluff: opponents fold {fold_all:.0%} to bets")

            # Strong hand: value bet vs callers, trap vs aggressors behind
            elif eq > 0.60 and value_act is not None:
                if fold_all < 0.35:
                    _move(dist, A.CALL, value_act, alpha * min(1.0, (eq - 0.60) / 0.25))
                    notes.append("value bet vs callers")
                behind_aggr = max((self.model.get(p).aggression for p in ctx["behind_ids"]), default=0)
                if eq > 0.75 and behind_aggr > 1.3:
                    for a in raises:
                        _move(dist, a, A.CALL, alpha * 0.4)
                    notes.append("trap: aggressive player behind will bet for us")

        self._match_situation(dist, ctx, eq, notes)
        return dist, eq, notes

    def _breakeven(self, a, ctx) -> float:
        # Fold rate a pure bluff of this size needs: bet / (pot + bet)
        t = A.raise_target(a, ctx["cur_bet"], ctx["bet"], ctx["stack"], ctx["pot"], ctx["min_raise"])
        if t is None:
            return 1.0
        b = t - ctx["bet"]
        return b / (ctx["pot"] + b)

    # ---- End-of-match adjustments (last 10 hands) ----
    def _match_situation(self, dist, ctx, eq, notes):
        s = ctx["state"]
        left = s.get("max_hands", 100) - s.get("hands_completed", 0)
        if left > 10:
            return
        mine = ctx["me"]["stack"] + ctx["me"]["bet"]
        best_other = max((p["stack"] + p["bet"] for p in s["players"] if p["id"] != self.me), default=0)
        raises = [a for a in (A.RAISE_HALF, A.RAISE_POT, A.ALL_IN) if a in dist]
        if mine < best_other and raises and eq is not None and eq > 0.45:
            _move(dist, A.CALL, raises[0], 0.2)
            notes.append("behind late in the match: more aggression")
        elif mine > best_other + 0.25 * s.get("starting_stack", 1000) and A.ALL_IN in dist and (eq or 0) < 0.75:
            _move(dist, A.ALL_IN, A.CALL, 0.5)
            notes.append("leading late: avoid big risks")

    # ---- Risk control (always on) ----
    def _safety(self, dist, ctx, eq, legal):
        # Never fold when checking is free
        if ctx["to_call"] == 0 and A.FOLD in dist:
            _move(dist, A.FOLD, A.CALL, 1.0)
        # Never fold a near-certain winner
        if eq > 0.92 and A.FOLD in dist:
            _move(dist, A.FOLD, A.CALL, 1.0)
        # Huge overbet shoves only with strong hands
        if A.ALL_IN in dist and dist[A.ALL_IN] > 0:
            shove = ctx["stack"] - ctx["to_call"]
            if shove > 2.5 * (ctx["pot"] + ctx["to_call"]) and eq < 0.70:
                fallback = A.RAISE_POT if A.RAISE_POT in dist else (A.RAISE_HALF if A.RAISE_HALF in dist else A.CALL)
                _move(dist, A.ALL_IN, fallback, 0.85)
        return dist

    # ---- Abstract action -> legal server message ----
    def _to_message(self, a: int, ctx) -> dict:
        if a == A.FOLD:
            return {"type": "action", "action": "check" if ctx["to_call"] == 0 else "fold"}
        if a == A.CALL:
            return {"type": "action", "action": "check" if ctx["to_call"] == 0 else "call"}
        target = A.raise_target(a, ctx["cur_bet"], ctx["bet"], ctx["stack"], ctx["pot"], ctx["min_raise"])
        hi = ctx["bet"] + ctx["stack"]
        if target is None:
            return {"type": "action", "action": "check" if ctx["to_call"] == 0 else "call"}
        target = int(round(target))
        lo = ctx["cur_bet"] + ctx["min_raise"]
        target = min(max(target, lo), hi)        # clamp to min-raise .. all-in
        if target <= ctx["cur_bet"]:
            return {"type": "action", "action": "check" if ctx["to_call"] == 0 else "call"}
        return {"type": "action", "action": "raise", "amount": target}


# ---- Helpers ----

def _move(dist: dict, frm: int, to: int, frac: float) -> None:
    # Shift a fraction of probability from one action to another
    if frm not in dist or to not in dist or frm == to:
        return
    frac = min(max(frac, 0.0), 1.0)
    amount = dist[frm] * frac
    dist[frm] -= amount
    dist[to] += amount


def _fmt(d: dict) -> str:
    short = {A.FOLD: "F", A.CALL: "C", A.RAISE_HALF: "R½", A.RAISE_POT: "Rp", A.ALL_IN: "AI"}
    return "{" + " ".join(f"{short[a]}:{p:.2f}" for a, p in d.items()) + "}"
