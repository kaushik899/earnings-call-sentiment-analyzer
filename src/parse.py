"""Parse Thomson Reuters StreetEvents transcripts into speaker turns.

Each turn is a dict: section ("presentation" | "qa"), speaker, role
("management" | "analyst" | "operator"), text, and the first timestamp
found in the turn (some transcripts carry <Sync time="hh:mm:ss"/> tags).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

DASH = re.compile(r"^-{20,}\s*$")
EQ = re.compile(r"^={20,}\s*$")
SYNC = re.compile(r'<Sync id="[^"]*"\s*time="([0-9:]+)"\s*/>')
HEADER = re.compile(r"^(?P<name>[^,\[]+?)(?:,\s*(?P<org>.+?))?\s*\[\d+\]\s*$")


@dataclass
class Turn:
    section: str
    speaker: str
    role: str
    text: str
    timestamp: str | None = None
    sentences: list[tuple[str, str | None]] = field(default_factory=list)


@dataclass
class Call:
    ticker: str
    date: datetime
    title: str
    turns: list[Turn]

    def text(self, section: str | None = None, role: str | None = None) -> str:
        return "\n".join(
            t.text for t in self.turns
            if (section is None or t.section == section) and (role is None or t.role == role)
        )


def _corporate_names(lines: list[str]) -> set[str]:
    names, inside = set(), False
    for ln in lines:
        s = ln.strip()
        if s.lower().startswith("corporate participants"):
            inside = True
            continue
        if inside and s.lower().startswith("conference call particip"):
            break
        if inside and s.startswith("* "):
            names.add(s[2:].strip().lower())
    return names


def _split_sentences(raw: str) -> list[tuple[str, str | None]]:
    """Return (sentence, timestamp) pairs, keeping Sync timestamps when present."""
    out: list[tuple[str, str | None]] = []
    if SYNC.search(raw):
        parts = SYNC.split(raw)
        # parts = [pre, t1, chunk1, t2, chunk2, ...]
        for i in range(1, len(parts), 2):
            ts, chunk = parts[i], parts[i + 1]
            for s in re.split(r"(?<=[.!?])\s+", chunk.strip()):
                if s:
                    out.append((s.strip(), ts))
    else:
        for s in re.split(r"(?<=[.!?])\s+", raw.strip()):
            if s:
                out.append((s.strip(), None))
    return out


def parse_file(path: Path) -> Call:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    lines = raw.splitlines()
    stem = path.stem  # e.g. 2019-Jan-29-AAPL
    date = datetime.strptime("-".join(stem.split("-")[:3]), "%Y-%b-%d")
    ticker = stem.split("-")[-1]
    title = next((l.strip() for l in lines[:12] if "Earnings" in l or "Call" in l), stem)
    corp = _corporate_names(lines)

    section = None
    turns: list[Turn] = []
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        low = s.lower()
        if EQ.match(s) and i + 1 < len(lines):
            nxt = lines[i + 1].strip().lower()
            if nxt == "presentation":
                section = "presentation"
            elif nxt in ("questions and answers",):
                section = "qa"
            elif nxt in ("presentation summary", "overview", "financial data"):
                section = None
            elif nxt.startswith("the information contained") or nxt.startswith("definitions"):
                section = None
        if low.startswith("the information contained in event transcripts"):
            break
        if section and DASH.match(s) and i + 2 < len(lines) and DASH.match(lines[i + 2].strip()):
            m = HEADER.match(lines[i + 1].strip())
            if m:
                name = m.group("name").strip()
                j, body = i + 3, []
                while j < len(lines) and not DASH.match(lines[j].strip()) and not EQ.match(lines[j].strip()):
                    body.append(lines[j])
                    j += 1
                text_raw = " ".join(b.strip() for b in body if b.strip())
                if name.lower() == "operator":
                    role = "operator"
                elif name.lower() in corp or (m.group("org") and ticker_company_hint(m.group("org"), corp_org(lines))):
                    role = "management"
                else:
                    role = "analyst"
                sents = _split_sentences(text_raw)
                clean = SYNC.sub("", text_raw)
                ts = next((t for _, t in sents if t), None)
                turns.append(Turn(section, name, role, re.sub(r"\s+", " ", clean).strip(), ts, sents))
                i = j
                continue
        i += 1
    return Call(ticker, date, title, turns)


_ORG_CACHE: dict[int, str] = {}


def corp_org(lines: list[str]) -> str:
    """Company name as printed under Corporate Participants (first org line)."""
    key = id(lines)
    if key in _ORG_CACHE:
        return _ORG_CACHE[key]
    org, inside = "", False
    for ln in lines:
        s = ln.strip()
        if s.lower().startswith("corporate participants"):
            inside = True
            continue
        if inside and s and not s.startswith("*") and not s.startswith("="):
            org = s.split(" - ")[0].strip()
            break
    _ORG_CACHE[key] = org
    return org


def ticker_company_hint(org: str, company: str) -> bool:
    if not company:
        return False
    a = org.split(" - ")[0].lower().replace(".", "")
    b = company.lower().replace(".", "")
    return a[:12] == b[:12]


def load_all(root: Path) -> list[Call]:
    calls = [parse_file(p) for p in sorted(root.glob("*/*.txt"))]
    return sorted(calls, key=lambda c: (c.ticker, c.date))
