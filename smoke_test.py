"""Verify the ARC-AGI-1 environment: dataset loads and the local LLM endpoint answers."""
import json
import os
from pathlib import Path

from openai import OpenAI

DATASETS = {"ARC-AGI-1": "data/ARC-AGI/data", "ARC-AGI-2": "data/ARC-AGI-2/data"}
BASE_URL = os.environ["LLM_BASE_URL"]  # remote OpenAI-compatible server, e.g. http://host:8000/v1
MODEL = os.environ["LLM_MODEL"]
API_KEY = os.environ.get("LLM_API_KEY", "none")

for name, rel in DATASETS.items():
    for split in ("training", "evaluation"):
        tasks = list((Path(__file__).parent / rel / split).glob("*.json"))
        task = json.loads(tasks[0].read_text())
        print(f"{name} {split}: {len(tasks)} tasks, e.g. {tasks[0].stem} "
              f"({len(task['train'])} train pairs, {len(task['test'])} test)")

import arc_agi
from arcengine import GameAction

env = arc_agi.Arcade().make("ls20")  # ARC-AGI-3: downloads the game and runs it locally
obs = env.step(GameAction.ACTION1)
print(f"ARC-AGI-3 ls20: actions {[a.name for a in env.action_space]}, "
      f"state {obs.state.name}, levels {obs.levels_completed}/{obs.win_levels}")

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
reply = client.chat.completions.create(
    model=MODEL, messages=[{"role": "user", "content": "Reply with just: ok"}]
)
print(f"LLM {MODEL} @ {BASE_URL}: {reply.choices[0].message.content.strip()!r}")
