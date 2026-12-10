import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from datetime import datetime, timedelta
from coach import Sample, CoachState, decide, render, morning_brief, Nudge


def run(start, levels, conv_last=False):
    w = [Sample(start + timedelta(minutes=i), s) for i, s in enumerate(levels)]
    if conv_last:
        w[-1].in_conversation = True
    return decide(w, CoachState()), w


D = datetime(2026, 12, 9, 10, 0)


def test_sustained_stress_triggers():
    n, _ = run(D, [0.9] * 10)
    assert n and n.kind == "stress_break"


def test_short_spike_is_ignored():
    n, _ = run(D, [0.9] * 6 + [0.2] * 4)
    assert n is None


def test_quiet_hours_never_speak():
    n, _ = run(D.replace(hour=23), [0.95] * 10)
    assert n is None


def test_does_not_interrupt_conversation():
    n, _ = run(D, [0.9] * 10, conv_last=True)
    assert n is None


def test_cooldown():
    st = CoachState()
    w = [Sample(D + timedelta(minutes=i), 0.9) for i in range(10)]
    assert decide(w, st)
    w2 = [Sample(D + timedelta(minutes=10 + i), 0.9) for i in range(10)]
    assert decide(w2, st) is None


def test_llm_failure_falls_back():
    n = Nudge(D, "x", "template text")
    assert render(n, llm=lambda p: 1 / 0) == "template text"
    assert render(n, llm=lambda p: "word " * 80) == "template text"
    assert render(n, llm=lambda p: "Breathe for two minutes?") == "Breathe for two minutes?"


def test_morning_brief_short_sleep():
    assert morning_brief(4.8, 0.2, D)
    assert morning_brief(8, 0.2, D) is None
