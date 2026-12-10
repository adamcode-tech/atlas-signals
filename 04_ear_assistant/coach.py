"""Decision layer of the ear assistant: *when* to speak, and *what* to say.

The hard product problem for an always-on earable is not generating text, it is
restraint. This module is deliberately plain Python (no ML, no network) so that
its behaviour can be unit-tested and reasoned about. A language model, if
used, only rephrases an already-decided nudge (see `render`).

This is a wellness assistant. It never diagnoses; messages are framed as
suggestions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Optional

STRESS_THRESHOLD = 0.70        # model probability
SUSTAINED_MIN = 10             # minutes above threshold before we speak
COOLDOWN_MIN = 45              # minimum gap between spoken nudges
QUIET_START, QUIET_END = 22, 7  # no spoken nudges at night


@dataclass
class Sample:
    t: datetime
    stress: float                   # 0..1 from the stress model
    in_conversation: bool = False   # detected from voice activity / call state


@dataclass
class Nudge:
    t: datetime
    kind: str
    text: str
    channel: str = "voice"          # "voice" (bone conduction) or "haptic"


@dataclass
class CoachState:
    last_nudge: Optional[datetime] = None
    history: list = field(default_factory=list)


def _quiet(t: datetime) -> bool:
    return t.hour >= QUIET_START or t.hour < QUIET_END


def decide(window: list[Sample], state: CoachState) -> Optional[Nudge]:
    """Look at the most recent samples (1/min) and decide whether to speak."""
    if len(window) < SUSTAINED_MIN:
        return None
    recent = window[-SUSTAINED_MIN:]
    now = recent[-1].t
    if not all(s.stress >= STRESS_THRESHOLD for s in recent):
        return None
    if state.last_nudge and now - state.last_nudge < timedelta(minutes=COOLDOWN_MIN):
        return None
    if _quiet(now):
        return None
    # never talk into someone's ear while they are talking: wait it out
    if recent[-1].in_conversation:
        return None
    n = Nudge(now, "stress_break",
              "Your heart rate has been elevated for about ten minutes. "
              "Want a two-minute breathing pause?")
    state.last_nudge = now
    state.history.append(n)
    return n


def morning_brief(sleep_hours: float, deep_fraction: float, now: datetime) -> Optional[Nudge]:
    if _quiet(now):
        return None
    if sleep_hours < 6:
        msg = f"You slept about {sleep_hours:.1f} hours. Maybe keep today's hardest task for late morning."
    elif deep_fraction < 0.10:
        msg = "Sleep was long enough but light. An easy evening could help."
    else:
        return None
    return Nudge(now, "morning_brief", msg)


def render(nudge: Nudge, llm: Optional[Callable[[str], str]] = None) -> str:
    """Optionally let an LLM rephrase; fall back to the template on any problem."""
    if llm is None:
        return nudge.text
    prompt = ("Rephrase in one calm sentence, max 20 words. Keep the meaning. "
              "Do not diagnose or mention illness.\n\n" + nudge.text)
    try:
        out = llm(prompt).strip()
        return out if 0 < len(out.split()) <= 25 else nudge.text
    except Exception:
        return nudge.text
