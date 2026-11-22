# Acts as the instructor console: speeds up the table, presses Start, prints final stacks.
#   python tests/live_match.py [ws://localhost:8000/ws]
import asyncio
import json
import sys

import websockets


async def main(url: str) -> None:
    async with websockets.connect(url) as ws:
        # Join as observer, speed up, start continuous play
        await ws.send(json.dumps({"type": "observe"}))
        await ws.send(json.dumps({"type": "set_speed", "action_delay": 0, "showdown_reveal": 0.2}))
        await asyncio.sleep(0.5)
        await ws.send(json.dumps({"type": "resume"}))

        # Watch until the match ends
        last = None
        while True:
            msg = json.loads(await ws.recv())
            if msg.get("type") != "state":
                if msg.get("type") == "error":
                    print("error:", msg.get("message"))
                continue
            s = msg["payload"]
            if s.get("hands_completed") != last:
                last = s.get("hands_completed")
                if last and last % 10 == 0:
                    print(f"{last} hands done", flush=True)
            if s.get("match_complete"):
                for p in sorted(s["players"], key=lambda p: -p["stack"]):
                    print(f"  {p['id']:16s} {p['stack']}")
                return


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "ws://localhost:8000/ws"))
