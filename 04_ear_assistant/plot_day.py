import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as md
from datetime import datetime

d = json.load(open(pathlib.Path(__file__).with_name("state.json")))
t = [datetime.fromisoformat(s["t"]) for s in d["samples"]]
y = [s["stress"] for s in d["samples"]]
conv = [s["in_conversation"] for s in d["samples"]]
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(t, y, color="#334155", lw=1.6, label="stress estimate")
ax.axhline(0.7, color="#f97316", ls="--", lw=1, label="threshold")
ax.fill_between(t, 0, 1, where=conv, color="#94a3b8", alpha=.25, label="in conversation (assistant stays silent)")
for n in d["nudges"]:
    if n["kind"] == "stress_break":
        x = datetime.fromisoformat(n["t"]); ax.axvline(x, color="#2dd4bf", lw=2)
        ax.annotate("assistant speaks", (x, 1.02), ha="center", fontsize=9, color="#0f766e")
ax.set(ylim=(0, 1.12), ylabel="probability", title="Simulated morning: when the earable decides to speak")
ax.xaxis.set_major_formatter(md.DateFormatter("%H:%M")); ax.legend(loc="lower right", fontsize=8)
plt.tight_layout(); plt.savefig(pathlib.Path(__file__).parent / "day_timeline.png", dpi=130)
