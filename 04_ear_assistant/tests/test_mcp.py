import sys, pathlib, asyncio, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pytest

STATE = pathlib.Path(__file__).resolve().parents[1] / "state.json"
pytestmark = pytest.mark.skipif(not STATE.exists(), reason="run demo_day.py first")


def test_tools_listed_and_callable():
    import mcp_server
    names = {t.name for t in asyncio.run(mcp_server.mcp.list_tools())}
    assert {"get_stress_now", "get_sleep_summary", "get_nudges", "get_stress_timeline"} <= names
    out = asyncio.run(mcp_server.mcp.call_tool("get_sleep_summary", {}))
    assert "hours_asleep" in json.dumps(out, default=str)
