# Loads the trained CFR strategy and looks up action probabilities.
from __future__ import annotations

import gzip
import json
from pathlib import Path

from . import abstraction as A

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "strategy.json.gz"
MIN_VISITS = 30          # fewer training visits than this = too noisy to trust


class CFRStrategy:
    # ---- Load strategy file ----
    def __init__(self, path: Path = DEFAULT_PATH):
        self.loaded = False
        self.table: dict[int, list[float]] = {}
        self.thresholds = None
        if Path(path).exists():
            with gzip.open(path, "rt") as f:
                data = json.load(f)
            self.table = {int(k): v for k, v in data["strategy"].items()}
            self.thresholds = data["meta"]["thresholds"]
            self.meta = data["meta"]
            self.loaded = True

    # ---- Lookup: returns (probs for `legal`, key, source) ----
    def lookup(self, street, bucket, n_opp, behind, n_raises, to_call, pot, eff, init, legal):
        key = A.infoset_key(street, bucket, n_opp, behind, n_raises, to_call, pot, eff, init)
        best = self._get(key)
        source = "exact"

        # Rarely-trained spot: try nearby situations, keep the best-trained one
        if best is None or best[5] < MIN_VISITS:
            candidates = []
            spr_values = [0.2, 1.5, 4.0, 10.0]   # one ratio per SPR class
            for spr_r in spr_values:
                for ini in {init, 0, 1, 2}:
                    for bh in {behind, max(0, behind - 1), min(4, behind + 1)}:
                        k2 = A.infoset_key(street, bucket, n_opp, bh, n_raises, to_call, pot, spr_r * pot, ini)
                        e = self._get(k2)
                        if e is not None:
                            candidates.append((e[5], k2, e))
            if candidates:
                visits, k2, e = max(candidates)
                if best is None or visits > best[5]:
                    best, key, source = e, k2, "neighbor"

        # Nothing usable
        if best is None or best[5] < 5:
            return None, key, "missing"

        # Keep only legal actions and renormalize
        probs = [max(best[a], 0.0) for a in legal]
        s = sum(probs)
        if s <= 0:
            return None, key, "missing"
        return [p / s for p in probs], key, source

    def _get(self, key):
        return self.table.get(key)
