"""Claude engine: sends each transcript with the analyst prompt and parses the JSON.

Needs `pip install anthropic` and the ANTHROPIC_API_KEY environment variable.
Results are cached in outputs/claude_cache/ so a rerun costs nothing.
Model can be changed with CLAUDE_MODEL (default: claude-opus-5-5).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from parse import Call
from score_lexicon import score_call as lexicon_score

ROOT = Path(__file__).resolve().parents[1]
PROMPT = (ROOT / "prompt" / "analyst_prompt.txt").read_text().strip()
CACHE = ROOT / "outputs" / "claude_cache"
MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")


def _render(call: Call, max_chars: int = 120_000) -> str:
    lines = []
    for t in call.turns:
        ts = f" [{t.timestamp}]" if t.timestamp else ""
        lines.append(f"{t.speaker} ({t.role}, {t.section}){ts}: {t.text}")
    return "\n\n".join(lines)[:max_chars]


def score_call_claude(call: Call, prior: Call | None = None) -> dict:
    import anthropic

    CACHE.mkdir(parents=True, exist_ok=True)
    key = CACHE / f"{call.ticker}_{call.date:%Y-%m-%d}.json"
    if key.exists():
        out = json.loads(key.read_text())
    else:
        prior_txt = _render(prior, 40_000) if prior else "No prior quarter transcript available."
        msg = anthropic.Anthropic().messages.create(
            model=MODEL,
            max_tokens=2000,
            system=PROMPT,
            messages=[{"role": "user", "content":
                       f"PRIOR QUARTER TRANSCRIPT (for the narrative-shift field only):\n{prior_txt}\n\n"
                       f"TRANSCRIPT TO ANALYZE: {call.title} ({call.ticker}, {call.date:%Y-%m-%d})\n{_render(call)}"}],
        )
        text = "".join(b.text for b in msg.content if b.type == "text").strip()
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        out = json.loads(text)
        key.write_text(json.dumps(out, indent=1))
    # keep the lexicon diagnostics (word counts, hedge density) for the regressions
    out["_diagnostics"] = lexicon_score(call, prior)["_diagnostics"]
    out.setdefault("hedge_word_count", 0)
    return out
