# Opponent aggressiveness learning system: per-opponent stats, Bayesian smoothing,
# aggression score / style, range estimates and fold predictions.
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .equity import hu_strength

PROFILE_FILE = Path(__file__).resolve().parent.parent / "data" / "opponents.json"

# ---- Priors: (typical rate, weight in imaginary observations) ----
PRIORS = {
    "vpip": (0.32, 8), "pfr": (0.15, 8), "threebet": (0.08, 6), "afq": (0.30, 10),
    "ftb": (0.42, 8), "pftr": (0.55, 6), "bluff": (0.30, 3),
}


# ---- Raw counts per opponent ----

@dataclass
class Counts:
    hands: int = 0
    vpip: int = 0            # voluntarily put chips in preflop
    pfr: int = 0             # raised preflop
    faced_raise: int = 0     # faced a preflop raise
    fold_to_raise: int = 0
    threebet: int = 0
    post_actions: int = 0    # postflop decisions
    post_aggr: int = 0       # postflop bets/raises
    faced_bet: int = 0       # faced a postflop bet
    fold_to_bet: int = 0
    showdowns: int = 0
    sd_after_aggr: int = 0   # showdowns after betting turn/river
    bluffs: int = 0          # ...that turned out weak
    timeouts: int = 0


# ---- Profile: smoothed rates + derived scores ----

class Profile:
    def __init__(self, pid: str, counts: Counts | None = None):
        self.pid = pid
        self.c = counts or Counts()

    @staticmethod
    def _rate(hits: int, trials: int, name: str) -> float:
        # Bayesian-smoothed rate
        prior, weight = PRIORS[name]
        return (hits + prior * weight) / (trials + weight)

    @property
    def vpip(self): return self._rate(self.c.vpip, self.c.hands, "vpip")
    @property
    def pfr(self): return self._rate(self.c.pfr, self.c.hands, "pfr")
    @property
    def threebet(self): return self._rate(self.c.threebet, self.c.faced_raise, "threebet")
    @property
    def afq(self): return self._rate(self.c.post_aggr, self.c.post_actions, "afq")
    @property
    def fold_to_bet(self): return self._rate(self.c.fold_to_bet, self.c.faced_bet, "ftb")
    @property
    def pf_fold_to_raise(self): return self._rate(self.c.fold_to_raise, self.c.faced_raise, "pftr")
    @property
    def bluff(self): return self._rate(self.c.bluffs, self.c.sd_after_aggr, "bluff")

    @property
    def aggression(self) -> float:
        # 1.0 = typical; >1.25 aggressive, <0.8 passive
        return (0.45 * self.afq / PRIORS["afq"][0] + 0.35 * self.pfr / PRIORS["pfr"][0]
                + 0.20 * self.bluff / PRIORS["bluff"][0])

    @property
    def confidence(self) -> float:
        # 0 = no data, approaches 1 with more hands
        return self.c.hands / (self.c.hands + 12.0)

    @property
    def style(self) -> str:
        loose, agg = self.vpip, self.aggression
        if agg >= 1.25:
            return "maniac (loose-aggressive)" if loose >= 0.40 else "tight-aggressive"
        if agg <= 0.80:
            return "calling station (loose-passive)" if loose >= 0.40 else "rock (tight-passive)"
        return "loose-balanced" if loose >= 0.45 else ("tight-balanced" if loose <= 0.20 else "balanced")

    def summary(self) -> dict:
        return {"hands": self.c.hands, "style": self.style, "aggression": round(self.aggression, 2),
                "vpip": round(self.vpip, 2), "pfr": round(self.pfr, 2), "afq": round(self.afq, 2),
                "fold_to_bet": round(self.fold_to_bet, 2), "pf_fold_to_raise": round(self.pf_fold_to_raise, 2),
                "bluff": round(self.bluff, 2), "confidence": round(self.confidence, 2)}


# ---- Model: all opponents ----

class OpponentModel:
    # ---- Load / save profiles ----
    def __init__(self, me: str, path: Path | None = PROFILE_FILE):
        self.me = me
        self.path = path
        self.profiles: dict[str, Profile] = {}
        if path is not None and Path(path).exists():
            try:
                raw = json.loads(Path(path).read_text())
                for pid, counts in raw.items():
                    self.profiles[pid] = Profile(pid, Counts(**counts))
            except (ValueError, TypeError):
                self.profiles = {}

    def get(self, pid: str) -> Profile:
        if pid not in self.profiles:
            self.profiles[pid] = Profile(pid)
        return self.profiles[pid]

    def save(self) -> None:
        if self.path is None:
            return
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.path).write_text(json.dumps({pid: asdict(p.c) for pid, p in self.profiles.items()}, indent=1))

    # ---- Learn from a finished hand ----
    def update_hand(self, hand) -> None:
        bb = hand.big_blind
        vpip_seen, pfr_seen, late_aggr = set(), set(), set()
        for pid in hand.participants:
            if pid != self.me:
                self.get(pid).c.hands += 1

        for ev in hand.events:
            pid = ev["player"]
            if pid == self.me:
                continue
            c = self.get(pid).c
            act = ev["action"]
            if ev.get("timeout"):
                c.timeouts += 1

            # Preflop stats
            if ev["street"] == 0:
                if act in ("call", "raise") and (ev["to_call"] > 0 or act == "raise"):
                    vpip_seen.add(pid)
                if act == "raise":
                    pfr_seen.add(pid)
                if ev["cur_bet"] > bb:          # facing a raise
                    c.faced_raise += 1
                    if act == "fold":
                        c.fold_to_raise += 1
                    elif act == "raise":
                        c.threebet += 1

            # Postflop stats
            else:
                c.post_actions += 1
                if act == "raise":
                    c.post_aggr += 1
                    if ev["street"] >= 2:
                        late_aggr.add(pid)
                if ev["to_call"] > 0:
                    c.faced_bet += 1
                    if act == "fold":
                        c.fold_to_bet += 1

        for pid in vpip_seen:
            self.get(pid).c.vpip += 1
        for pid in pfr_seen:
            self.get(pid).c.pfr += 1

        # Showdown: were their late bets bluffs?
        if len(hand.board) == 5:
            for pid, cards in hand.showdown.items():
                if pid == self.me:
                    continue
                c = self.get(pid).c
                c.showdowns += 1
                if pid in late_aggr:
                    c.sd_after_aggr += 1
                    if hu_strength(cards, hand.board) < 0.5:
                        c.bluffs += 1
        self.save()

    # ---- Estimate ranges during a hand ----
    def ranges(self, hand, opponents: list[str], street: int) -> list[dict]:
        out = []
        for pid in opponents:
            p = self.get(pid)
            evs = [e for e in hand.events if e["player"] == pid] if hand else []
            pre = [e for e in evs if e["street"] == 0]

            # Preflop width from how they entered the pot
            n_raises = sum(1 for e in pre if e["action"] == "raise")
            if n_raises >= 2:
                pre_w = p.pfr * 0.3
            elif n_raises == 1:
                faced = any(e["action"] == "raise" and e["cur_bet"] > e["big_blind"] for e in pre)
                pre_w = p.pfr * (0.5 if faced else 1.0)
            elif any(e["action"] == "call" and e["to_call"] > 0 for e in pre):
                pre_w = p.vpip
            else:
                pre_w = 1.0           # checked the big blind / hasn't acted

            # Postflop width from this street's actions
            post_w = 1.0
            if street >= 1:
                cur = [e for e in evs if e["street"] == street]
                aggr_now = sum(1 for e in cur if e["action"] == "raise")
                if aggr_now:
                    honesty = min(1.4, max(0.6, 0.6 + 0.4 * p.bluff / PRIORS["bluff"][0]))
                    post_w = min(0.9, max(0.08, p.afq * 1.3 * honesty)) * (0.55 ** (aggr_now - 1))
                elif any(e["action"] == "call" and e["to_call"] > 0 for e in cur):
                    post_w = min(0.95, max(0.25, 1.0 - p.fold_to_bet))
                else:
                    earlier = [e for e in evs if 1 <= e["street"] < street and e["action"] == "raise"]
                    if earlier:
                        post_w = min(0.95, max(0.25, p.afq * 1.3)) ** 0.5
            out.append({"pid": pid, "pre_width": min(1.0, max(0.03, pre_w)), "post_width": post_w})
        return out

    # ---- Chance everyone folds to a bet ----
    def fold_probability(self, opponents: list[str], street: int) -> float:
        prob = 1.0
        for pid in opponents:
            p = self.get(pid)
            prob *= p.pf_fold_to_raise if street == 0 else p.fold_to_bet
        return prob
