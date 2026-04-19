"""LangGraphのグラフ構築。"""

from __future__ import annotations

import logging

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from travel_planner.config import get_settings
from travel_planner.mcp_setup import ToolRegistry, build_tools
from travel_planner.nodes import (
    analyze_preferences_node,
    build_itinerary_node,
    fetch_photos_stub,
    hitl_select_node,
    intake_node,
    make_fetch_gcal,
    make_fetch_notion,
    optimize_route_node,
    planner_node,
    propose_destinations_node,
    reflect_node,
    should_replan,
)
from travel_planner.state import TravelState

log = logging.getLogger(__name__)


def _bind(fn, tools: ToolRegistry):
    """toolsを部分適用するための薄いヘルパー。"""

    async def _node(state):
        return await fn(state, tools)

    return _node


async def build_graph():
    """コンパイル済みグラフを返す。MCPツールをロードし、各ノードに注入する。"""
    settings = get_settings()
    tools = await build_tools()

    g: StateGraph = StateGraph(TravelState)

    # 共通ノード
    g.add_node("intake", intake_node)
    g.add_node("fetch_notion", make_fetch_notion(tools))
    g.add_node("fetch_gcal", make_fetch_gcal(tools))
    g.add_node("fetch_photos", fetch_photos_stub)
    g.add_node("analyze_preferences", analyze_preferences_node)
    g.add_node("planner", planner_node)
    g.add_node("propose_destinations", _bind(propose_destinations_node, tools))
    g.add_node("hitl_select", hitl_select_node)
    g.add_node("build_itinerary", _bind(build_itinerary_node, tools))
    g.add_node("optimize_route", _bind(optimize_route_node, tools))
    g.add_node("reflect", reflect_node)

    # Fan-out: intake から3つの fetch を並列起動
    g.add_edge(START, "intake")
    for n in ("fetch_notion", "fetch_gcal", "fetch_photos"):
        g.add_edge("intake", n)

    # Fan-in: すべての fetch 完了後に analyze_preferences
    for n in ("fetch_notion", "fetch_gcal", "fetch_photos"):
        g.add_edge(n, "analyze_preferences")

    g.add_edge("analyze_preferences", "planner")
    g.add_edge("planner", "propose_destinations")
    g.add_edge("propose_destinations", "hitl_select")
    g.add_edge("hitl_select", "build_itinerary")
    g.add_edge("build_itinerary", "reflect")

    # Reflexion: OKなら次へ、NGなら Planner に戻る (最大2回まで)
    g.add_conditional_edges(
        "reflect",
        should_replan,
        {
            "planner": "planner",
            "optimize_route": "optimize_route",
        },
    )
    g.add_edge("optimize_route", END)

    checkpointer = AsyncSqliteSaver.from_conn_string(settings.checkpoint_db_path)
    # async context manager なので open して返す
    cp_ctx = checkpointer  # type: ignore[assignment]
    cp = await cp_ctx.__aenter__()

    compiled = g.compile(checkpointer=cp)
    # 呼び出し側で cp.__aexit__ を閉じられるよう両方返す
    return compiled, cp_ctx
