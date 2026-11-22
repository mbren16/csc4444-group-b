# Rebuilds each hand's action history from the server's state broadcasts.
from __future__ import annotations

import json

from .cards import from_server

STREETS = {"PREFLOP": 0, "FLOP": 1, "TURN": 2, "RIVER": 3}


def _signature(s: dict):
    # Used to skip repeated (identical) broadcasts
    return (s.get("hand_number"), s.get("phase"), s.get("current_turn"), s.get("pot"),
            json.dumps(s.get("last_action"), sort_keys=True),
            tuple((p["id"], p["bet"], p["stack"], p["folded"]) for p in s.get("players", [])))


# ---- One hand's record ----

class HandRecord:
    def __init__(self, state: dict):
        self.hand_number = state["hand_number"]
        self.big_blind = state.get("big_blind", 20)
        self.participants = [p["id"] for p in state["players"] if p["hole_cards"]]
        self.start_stacks = {p["id"]: p["stack"] + p["bet"] for p in state["players"]}
        self.dealer = state.get("dealer")
        self.sb = state.get("small_blind_player")
        self.bb = state.get("big_blind_player")
        self.events: list[dict] = []
        self.raises = [0, 0, 0, 0]               # raises per street (blinds excluded)
        self.last_aggressor = [None] * 4         # last raiser per street
        self.acted = [set(), set(), set(), set()]
        self.showdown: dict[str, list[int]] = {}  # revealed opponent cards
        self.board: list[int] = []
        self.finished = False
        self.payout = None

    def add(self, ev: dict) -> None:
        self.events.append(ev)
        st = ev["street"]
        self.acted[st].add(ev["player"])
        if ev["action"] == "raise":
            self.raises[st] += 1
            self.last_aggressor[st] = ev["player"]


# ---- Tracker ----

class HandTracker:
    def __init__(self, me: str | None = None):
        self.me = me
        self.hand: HandRecord | None = None
        self.prev: dict | None = None
        self.prev_sig = None
        self.completed: list[HandRecord] = []    # finished hands waiting to be learned from

    def observe(self, state: dict) -> None:
        # Skip duplicate broadcasts
        sig = _signature(state)
        if sig == self.prev_sig:
            return

        # New hand started
        hn = state.get("hand_number", 0)
        if self.hand is None or hn != self.hand.hand_number:
            if self.hand is not None and not self.hand.finished:
                self._finish(self.prev)
            if state.get("phase") in STREETS and any(p["hole_cards"] for p in state["players"]):
                self.hand = HandRecord(state)
            else:
                self.hand = None
            self.prev, self.prev_sig = state, sig
            return

        # Record the action that produced this state
        h = self.hand
        la = state.get("last_action") or {}
        prev = self.prev
        if prev is not None and not h.finished:
            kind = la.get("type")
            if kind in ("check", "call", "raise", "fold") and prev.get("phase") in STREETS:
                self._record(prev, la)
            elif kind == "payout" or state.get("phase") in ("SHOWDOWN", "WAITING"):
                self._infer_last(prev, state)

        # Showdown cards and board
        if state.get("phase") == "SHOWDOWN":
            for p in state["players"]:
                if not p["folded"] and p["hole_cards"] and p["hole_cards"][0]["rank"] != "?":
                    h.showdown[p["id"]] = [from_server(c) for c in p["hole_cards"]]
        if state.get("community_cards"):
            h.board = [from_server(c) for c in state["community_cards"]]

        # Hand over
        if la.get("type") == "payout":
            h.payout = la
            if state.get("phase") == "WAITING":
                self._finish(state)
        self.prev, self.prev_sig = state, sig

    # ---- Helpers ----

    def _context(self, prev: dict, player_id: str) -> dict:
        # Situation the player faced when acting
        me = next((p for p in prev["players"] if p["id"] == player_id), None)
        bet = me["bet"] if me else 0
        street = STREETS[prev["phase"]]
        return {"street": street, "pot": prev["pot"], "to_call": max(0, prev["current_bet"] - bet),
                "cur_bet": prev["current_bet"], "raises_before": self.hand.raises[street],
                "big_blind": prev.get("big_blind", 20),
                "stack": me["stack"] if me else 0}

    def _record(self, prev: dict, la: dict) -> None:
        pid = la.get("player")
        if pid is None:
            return
        ev = self._context(prev, pid)
        ev.update({"player": pid, "action": la["type"], "amount": la.get("amount", 0),
                   "target": la.get("target"), "timeout": bool(la.get("timeout"))})
        self.hand.add(ev)

    def _infer_last(self, prev: dict, new: dict) -> None:
        # The hand-ending action is hidden behind the payout event; work it out
        pid = prev.get("current_turn")
        if pid is None or prev.get("phase") not in STREETS:
            return
        before = next((p for p in prev["players"] if p["id"] == pid), None)
        after = next((p for p in new["players"] if p["id"] == pid), None)
        if before is None or after is None:
            return
        if after["folded"] and not before["folded"]:
            action = "fold"
        elif new.get("phase") == "SHOWDOWN" and after["stack"] < before["stack"]:
            action = "call"
        else:
            action = "check" if prev["current_bet"] == before["bet"] else "call"
        ev = self._context(prev, pid)
        ev.update({"player": pid, "action": action, "amount": max(0, before["stack"] - after["stack"]),
                   "target": None, "timeout": False, "inferred": True})
        self.hand.add(ev)

    def _finish(self, state) -> None:
        if self.hand is None or self.hand.finished:
            return
        self.hand.finished = True
        self.completed.append(self.hand)

    def pop_completed(self) -> list[HandRecord]:
        done, self.completed = self.completed, []
        return done
