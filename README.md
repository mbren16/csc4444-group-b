# CFR Poker Bot

No-limit Texas Hold'em bot for the CSC 4444 Bayou Poker server. It uses Counterfactual
Regret Minimization (CFR) plus an opponent aggressiveness model.

## Setup (once)

Requires Python 3.11+ and Git. Put this repo next to the server repo:

```powershell
git clone https://github.com/mbren16/csc4444-group-b.git
git clone https://github.com/binaya07/ai-poker-server.git

python -m venv venv
& .\venv\Scripts\Activate.ps1
pip install -r ai-poker-server\requirements.txt
pip install -r csc4444-group-b\requirements.txt
```

If activation fails with "running scripts is disabled", run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

## Run locally

Use three terminals, and activate the venv in each.

```powershell
# 1. Server
cd ai-poker-server
python -m uvicorn app.server:app --host 0.0.0.0 --port 8000

# 2. Our bot
cd csc4444-group-b
python bot.py group-1 --name "Our Bot"

# 3. Opponents
cd ai-poker-server
python scripts\demo_bots.py --count 5
```

Open http://localhost:8000 and click **Start**.

## Competition

```powershell
python bot.py YOUR-GROUP-ID ws://SERVER_HOST:8000/ws --name "Team Name"
```

Options: `--quiet` hides the decision log; `--no-exploit` plays pure CFR.

Before the competition, delete `data\opponents.json` (opponent profiles learned
during testing) so the bot starts fresh.

## Test without the server

```powershell
cd csc4444-group-b
python simulate.py --server ..\ai-poker-server --matches 10
python tests\test_evaluator.py ..\ai-poker-server
```

## Retrain (optional)

```powershell
python -m pokerbot.cfr_train --minutes 60
```

This overwrites `data\strategy.json.gz`. Let the team know before committing a new one.
