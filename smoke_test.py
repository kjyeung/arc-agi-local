"""Verify the ARC-AGI-1 environment: dataset loads and the local LLM endpoint answers."""
import json
import os
from pathlib import Path

from openai import OpenAI

DATA = Path(__file__).parent / "data/ARC-AGI/data"
BASE_URL = os.environ["LLM_BASE_URL"]  # remote OpenAI-compatible server, e.g. http://host:8000/v1
MODEL = os.environ["LLM_MODEL"]
API_KEY = os.environ.get("LLM_API_KEY", "none")

for split in ("training", "evaluation"):
    tasks = list((DATA / split).glob("*.json"))
    task = json.loads(tasks[0].read_text())
    print(f"{split}: {len(tasks)} tasks, e.g. {tasks[0].stem} "
          f"({len(task['train'])} train pairs, {len(task['test'])} test)")

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
reply = client.chat.completions.create(
    model=MODEL, messages=[{"role": "user", "content": "Reply with just: ok"}]
)
print(f"LLM {MODEL} @ {BASE_URL}: {reply.choices[0].message.content.strip()!r}")
