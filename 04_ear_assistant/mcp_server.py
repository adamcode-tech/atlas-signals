"""MCP server exposing the wearable's derived signals to any LLM client.

Atlas publishes an API/MCP for its sensor; this is the same idea for the
ear-assistant prototype: the model never sees raw signals, only a few
well-defined tools with small, typed answers.

Run:  python mcp_server.py        (stdio transport, e.g. for Claude Desktop)
"""
import json, pathlib
from mcp.server.fastmcp import FastMCP

STATE = pathlib.Path(__file__).with_name("state.json")
mcp = FastMCP("ear-assistant")


def _state() -> dict:
    if not STATE.exists():
        raise RuntimeError("state.json missing - run `python demo_day.py` first")
    return json.loads(STATE.read_text())


@mcp.tool()
def get_stress_now() -> dict:
    """Latest stress estimate (0-1) and whether the wearer is in a conversation."""
    s = _state()["samples"][-1]
    level = "high" if s["stress"] >= 0.7 else "moderate" if s["stress"] >= 0.4 else "low"
    return {**s, "level": level, "note": "wellness estimate from heart-rate variability, not a medical measure"}


@mcp.tool()
def get_stress_timeline(last_minutes: int = 60) -> list[dict]:
    """Stress estimates for the last N minutes (one point per minute)."""
    return _state()["samples"][-max(1, min(last_minutes, 720)):]


@mcp.tool()
def get_sleep_summary() -> dict:
    """Last night: hours asleep and the share of deep and REM sleep."""
    return _state()["sleep"]


@mcp.tool()
def get_nudges() -> list[dict]:
    """Messages the assistant has decided to speak today, with timestamps."""
    return _state()["nudges"]


if __name__ == "__main__":
    mcp.run()
