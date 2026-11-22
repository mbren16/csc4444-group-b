# Bayou Poker bot client (CFR + opponent modeling).
#   python bot.py PLAYER_ID [WS_URL] [--name NAME] [--no-exploit] [--quiet]
from __future__ import annotations

import argparse
import asyncio
import json
import time
import traceback

import websockets

from pokerbot.agent import Agent


def turn_signature(state: dict):
    # Identifies a turn so repeated broadcasts don't trigger a second action
    return (state["hand_number"], state["phase"], state["current_bet"],
            tuple((p["id"], p["bet"], p["folded"], p["all_in"]) for p in state["players"]))


# ---- One connection: join, then handle messages ----

async def play(agent: Agent, player_id: str, name: str, url: str) -> None:
    async with websockets.connect(url, ping_interval=20) as ws:
        await ws.send(json.dumps({"type": "join", "player_id": player_id, "name": name}))
        print(f"Joined {url} as {player_id}", flush=True)
        pending, last_turn, last_msg, last_state = False, None, None, None
        async for raw in ws:
            message = json.loads(raw)
            kind = message.get("type")

            # Server error
            if kind == "error":
                print("Server error:", message.get("message"), flush=True)
                pending = False

            # Result of our action; on rejection send a safe fallback
            elif kind == "action_result":
                pending = False
                payload = message["payload"]
                if not payload.get("ok"):
                    print("Rejected:", payload.get("error"), "- sending safe fallback", flush=True)
                    if last_state is not None and last_state.get("current_turn") == player_id:
                        me = next(p for p in last_state["players"] if p["id"] == player_id)
                        wanted_raise = last_msg and last_msg.get("action") == "raise"
                        if me["bet"] == last_state["current_bet"]:
                            fallback = "check"
                        else:
                            fallback = "call" if wanted_raise else "fold"
                        await ws.send(json.dumps({"type": "action", "action": fallback}))
                        pending = True

            # Game state
            elif kind == "state":
                state = message["payload"]
                last_state = state
                try:
                    agent.observe(state)          # learn from every update
                except Exception:
                    traceback.print_exc()
                if state.get("hand_number") == 0:  # match restarted
                    pending, last_turn = False, None
                if state.get("match_complete"):
                    mine = next((p for p in state["players"] if p["id"] == player_id), None)
                    if mine:
                        print(f"Match complete. Final stack: {mine['stack']}", flush=True)

                # Only act on our own, new turn
                if pending or state.get("current_turn") != player_id:
                    continue
                turn = turn_signature(state)
                if turn == last_turn:
                    continue

                # Decide (fall back to check/fold if anything breaks)
                started = time.time()
                try:
                    msg = agent.act(state)
                except Exception:
                    traceback.print_exc()
                    me = next(p for p in state["players"] if p["id"] == player_id)
                    msg = {"type": "action", "action": "check" if me["bet"] == state["current_bet"] else "fold"}
                if time.time() - started > 3.5:
                    print(f"warning: decision took {time.time() - started:.1f}s", flush=True)
                await ws.send(json.dumps(msg))
                pending, last_turn, last_msg = True, turn, msg


# ---- Reconnect loop ----

async def main_loop(args) -> None:
    agent = Agent(args.player_id, exploit=not args.no_exploit, verbose=not args.quiet)
    while True:
        try:
            await play(agent, args.player_id, args.name or args.player_id, args.url)
            print("Connection closed; reconnecting in 2s...", flush=True)
        except (OSError, websockets.exceptions.WebSocketException) as e:
            print(f"Connection problem ({e}); retrying in 2s...", flush=True)
        await asyncio.sleep(2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="CFR + opponent-modeling poker bot")
    ap.add_argument("player_id")
    ap.add_argument("url", nargs="?", default="ws://localhost:8000/ws")
    ap.add_argument("--name", default=None, help="display name (max 24 chars)")
    ap.add_argument("--no-exploit", action="store_true", help="pure CFR, no opponent adjustments")
    ap.add_argument("--quiet", action="store_true", help="don't print each decision")
    try:
        asyncio.run(main_loop(ap.parse_args()))
    except KeyboardInterrupt:
        pass
