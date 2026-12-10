# 04 · The assistant in the ear

- `coach.py`: decides **when** to speak. Rules: stress ≥ 0.7 for 10 consecutive minutes, 45 min cooldown, no speech 22:00 to 07:00, never while the wearer is in a conversation. Pure Python, 7 unit tests (`pytest`).
- `render()`: an optional LLM may rephrase a nudge in one calm sentence; any failure or over-long output falls back to the template. No API key is needed or used by default.
- `demo_day.py`: end-to-end on a simulated morning: PPG → HRV → personalised stress model (project 1) → coach. Writes `state.json`.
- `mcp_server.py`: exposes `get_stress_now`, `get_stress_timeline`, `get_sleep_summary`, `get_nudges` over MCP, so any LLM client can ask about the wearer's state without seeing raw signals.

In the timeline above, the 8-minute spike at 10:30 is ignored, the 09:46 stress episode triggers a nudge, and the 11:05 episode waits until the conversation ends (11:21).

Messages are suggestions, never diagnoses. Everything here runs on synthetic data.
