# Checks our fast evaluator against the server's evaluator on random 7-card hands.
#   python tests/test_evaluator.py PATH_TO/ai-poker-server
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pokerbot.cards import evaluate  # noqa: E402


def main(server_path: str, trials: int = 20000) -> None:
    sys.path.insert(0, server_path)
    from app.engine import Card, PokerEngine, Suit  # noqa: E402

    # Random hands scored by both evaluators
    suits = [Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS, Suit.SPADES]
    rng = random.Random(1)
    hands = [rng.sample(range(52), 7) for _ in range(trials)]
    ours = evaluate(np.array(hands))
    theirs = [PokerEngine.evaluate_best_hand([Card(c // 4 + 2, suits[c % 4]) for c in h]) for h in hands]

    # Compare which of each consecutive pair wins (score scales differ)
    bad = 0
    for i in range(trials - 1):
        a = int(ours[i] > ours[i + 1]) - int(ours[i] < ours[i + 1])
        t1 = (theirs[i][0], tuple(theirs[i][1]))
        t2 = (theirs[i + 1][0], tuple(theirs[i + 1][1]))
        b = (t1 > t2) - (t1 < t2)
        if a != b:
            bad += 1
            if bad < 5:
                print("mismatch", hands[i], hands[i + 1], ours[i], ours[i + 1], theirs[i], theirs[i + 1])

    # Hand categories must match too
    cats_ok = all((ours[i] >> 28) == theirs[i][0] for i in range(trials))
    print(f"ordering mismatches: {bad} / {trials - 1}; categories match: {cats_ok}")
    assert bad == 0 and cats_ok


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../ai-poker-server")
