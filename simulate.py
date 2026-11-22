# Offline test bench: full matches on the server's own rules engine (no network).
#   python simulate.py --server ../ai-poker-server --matches 5
#   python simulate.py --server ../ai-poker-server --lineup cfr,cfr-noexploit,maniac,station,rock,tag
from __future__ import annotations

import argparse
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pokerbot.agent import Agent  # noqa: E402
from pokerbot.cards import from_server  # noqa: E402
from pokerbot.equity import combo_percentile, hu_strength  # noqa: E402


# =====================================================================
# Baseline opponents
# =====================================================================

class SimpleBot:
    # Shared helpers for the rule-based bots
    def __init__(self, pid, seed=0):
        self.pid, self.rng = pid, random.Random(seed)

    def observe(self, state):
        pass

    def _me(self, s):
        return next(p for p in s["players"] if p["id"] == self.pid)

    def _strength(self, s):
        me = self._me(s)
        hole = [from_server(c) for c in me["hole_cards"]]
        board = [from_server(c) for c in s["community_cards"]]
        if not board:
            return combo_percentile()[hole[0], hole[1]]
        return hu_strength(hole, board, samples=300)

    def _raise(self, s, frac):
        me = self._me(s)
        to_call = s["current_bet"] - me["bet"]
        target = int(s["current_bet"] + frac * (s["pot"] + to_call))
        target = max(target, s["current_bet"] + s["minimum_raise"])
        target = min(target, me["bet"] + me["stack"])
        if target <= s["current_bet"]:
            return self._call(s)
        return {"action": "raise", "amount": target}

    def _call(self, s):
        me = self._me(s)
        return {"action": "check" if me["bet"] == s["current_bet"] else "call"}

    def _fold(self, s):
        me = self._me(s)
        return {"action": "check" if me["bet"] == s["current_bet"] else "fold"}


class CallingStation(SimpleBot):
    # Same as the repo's demo bot: always check/call
    def act(self, s):
        return self._call(s)


class RandomBot(SimpleBot):
    def act(self, s):
        r = self.rng.random()
        if r < 0.15:
            return self._fold(s)
        if r < 0.75:
            return self._call(s)
        return self._raise(s, self.rng.choice([0.5, 1.0, 2.0]))


class Maniac(SimpleBot):
    # Raises constantly, almost never folds
    def act(self, s):
        if self.rng.random() < 0.45:
            return self._raise(s, self.rng.choice([0.75, 1.0, 1.5]))
        return self._call(s)


class Rock(SimpleBot):
    # Plays only strong hands
    def act(self, s):
        st = self._strength(s)
        if s["phase"] == "PREFLOP":
            if st > 0.95:
                return self._raise(s, 1.0)
            return self._call(s) if st > 0.85 else self._fold(s)
        if st > 0.80:
            return self._raise(s, 0.75)
        return self._call(s) if st > 0.60 else self._fold(s)


class TagBot(SimpleBot):
    # Reasonable tight-aggressive rules with pot odds
    def act(self, s):
        st = self._strength(s)
        me = self._me(s)
        to_call = s["current_bet"] - me["bet"]
        n_opp = sum(1 for p in s["players"] if p["hole_cards"] and not p["folded"] and p["id"] != self.pid)
        if s["phase"] == "PREFLOP":
            if st > 0.88:
                return self._raise(s, 1.0)
            if st > 0.70 and s["current_bet"] <= s["big_blind"]:
                return self._raise(s, 0.75)
            if st > 0.75 and to_call <= 3 * s["big_blind"]:
                return self._call(s)
            return self._fold(s)
        eq = st ** max(1, n_opp)
        price = to_call / (s["pot"] + to_call) if to_call else 0
        if eq > 0.65:
            return self._raise(s, 0.66)
        if to_call == 0:
            return self._raise(s, 0.5) if self.rng.random() < 0.15 else self._call(s)
        return self._call(s) if eq > price + 0.05 else self._fold(s)


class AgentBot:
    # Wraps our agent (profiles kept in memory only)
    def __init__(self, pid, exploit=True, seed=0):
        self.pid = pid
        self.agent = Agent(pid, profile_path=None, exploit=exploit, seed=seed, verbose=False)

    def observe(self, state):
        self.agent.observe(state)

    def act(self, state):
        return self.agent.act(state)


FACTORY = {
    "cfr": lambda pid, s: AgentBot(pid, True, s),
    "cfr-noexploit": lambda pid, s: AgentBot(pid, False, s),
    "station": lambda pid, s: CallingStation(pid, s),
    "random": lambda pid, s: RandomBot(pid, s),
    "maniac": lambda pid, s: Maniac(pid, s),
    "rock": lambda pid, s: Rock(pid, s),
    "tag": lambda pid, s: TagBot(pid, s),
}


# =====================================================================
# Match runner
# =====================================================================

def run(server: Path, lineup: list[str], matches: int, hands: int, seed: int) -> None:
    sys.path.insert(0, str(server))
    from app.engine import PokerEngine

    rng = random.Random(seed)
    ids = [f"{kind}-{i}" for i, kind in enumerate(lineup)]
    bots = {pid: FACTORY[kind](pid, seed + i) for i, (pid, kind) in enumerate(zip(ids, lineup))}
    totals, wins = defaultdict(float), defaultdict(float)
    think, decisions = 0.0, 0

    for m in range(matches):
        # New match with shuffled seats
        random.seed(seed * 1000 + m)
        eng = PokerEngine(starting_stack=1000, small_blind=10, big_blind=20, max_hands=hands)
        seats = ids[:]
        rng.shuffle(seats)
        for pid in seats:
            eng.add_player(pid, pid)

        def broadcast():
            # Every bot sees its own view of the table after each change
            for pid, bot in bots.items():
                bot.observe(eng.snapshot(pid))

        # Play hands until the match ends
        while not eng.match_complete:
            eng.start_hand()
            broadcast()
            guard = 0
            while eng.phase not in ("WAITING",):
                if eng.phase == "SHOWDOWN":
                    eng.finalize_showdown()
                    broadcast()
                    break
                pid = eng.current_turn
                bot = bots[pid]
                snap = eng.snapshot(pid)
                t0 = time.time()
                msg = bot.act(snap)
                if isinstance(bot, AgentBot):
                    think += time.time() - t0
                    decisions += 1
                # Apply the action (fallback to check/call/fold if rejected)
                res = eng.place_action(pid, msg["action"], int(msg.get("amount", 0) or 0))
                if not res["ok"]:
                    me = next(p for p in snap["players"] if p["id"] == pid)
                    res = eng.place_action(pid, "check" if me["bet"] == snap["current_bet"] else "call")
                    if not res["ok"]:
                        eng.place_action(pid, "fold")
                broadcast()
                guard += 1
                assert guard < 500

        # Score the match
        stacks = {p.player_id: p.stack for p in eng.players.values()}
        best = max(stacks.values())
        leaders = [pid for pid, st in stacks.items() if st == best]
        for pid, st in stacks.items():
            totals[pid] += st - 1000
            if pid in leaders:
                wins[pid] += 1 / len(leaders)
        print(f"match {m + 1}: " + "  ".join(f"{pid}={stacks[pid]}" for pid in ids), flush=True)

    # Summary
    print("\nAverage profit per match (chips) and match wins:")
    for pid in sorted(ids, key=lambda p: -totals[p]):
        print(f"  {pid:18s} {totals[pid] / matches:+8.1f}   wins {wins[pid]:.1f}/{matches}")
    if decisions:
        print(f"\nCFR bot average decision time: {1000 * think / decisions:.0f} ms over {decisions} decisions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", type=Path, default=Path("../ai-poker-server"), help="path to the ai-poker-server repo")
    ap.add_argument("--lineup", default="cfr,station,maniac,rock,tag,random")
    ap.add_argument("--matches", type=int, default=5)
    ap.add_argument("--hands", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    run(a.server, a.lineup.split(","), a.matches, a.hands, a.seed)
