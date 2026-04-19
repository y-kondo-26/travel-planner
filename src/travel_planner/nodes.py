"""LangGraphの各ノード実装。

各ノードは (state) -> partial state を返す関数。
Plan-and-Executeの戦略層、各Executorが戦術層としてReAct的にMCPツールを使う。
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from langgraph.types import interrupt

from travel_planner.config import llm_executor, llm_planner, llm_reflexion
from travel_planner.mcp_setup import ToolRegistry
from travel_planner.state import TravelState

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------


def _parse_json(content: str) -> Any:
    """LLM出力からJSONを寛容に抽出。コードフェンスがあっても剥がす。"""
    text = content.strip()
    if text.startswith("```"):
        # ```json ... ``` の形式を剥がす
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]) if len(lines) > 2 else text
    return json.loads(text)


def _infer_season(dates: dict[str, str]) -> str:
    try:
        start = datetime.fromisoformat(dates["start"])
    except Exception:
        return "unknown"
    m = start.month
    if m in (3, 4, 5):
        return "spring"
    if m in (6, 7, 8):
        return "summer"
    if m in (9, 10, 11):
        return "autumn"
    return "winter"


# ---------------------------------------------------------------------
# Intake
# ---------------------------------------------------------------------


def intake_node(state: TravelState) -> dict[str, Any]:
    """ユーザー入力を受けて trip_context を正規化する。足りなければそのまま流す。"""
    log.info("intake: user_intent=%s", state.get("user_intent"))
    # 実アプリでは LLM にスロットフィリングさせるか、UIで取得する。
    # ここでは呼び出し側が trip_context を入れてくることを期待。
    ctx = state.get("trip_context") or {}
    return {"trip_context": ctx, "replan_count": 0}


# ---------------------------------------------------------------------
# Data fetchers (parallel)
# ---------------------------------------------------------------------


def _make_fetch_node(
    tools: ToolRegistry,
    source: str,
    tool_prefix: str,
    hint: str,
):
    """汎用のフェッチノード工場。MCPツールを使って過去の旅行記録を引っ張る。"""

    async def _fetch(state: TravelState) -> dict[str, Any]:
        source_tools = tools.by_prefix(tool_prefix)
        if not source_tools:
            log.warning("No tools found for source=%s", source)
            return {"past_trips": []}

        # 各Executorは小さなReActエージェントにしてMCPツールを使わせる
        agent = create_react_agent(llm_executor(), source_tools)
        prompt = f"""あなたはデータ収集アシスタントです。
{hint}

以下の方針で過去の旅行記録を抽出してください:
- 過去2年分まで遡る
- 「旅行」「出張」「帰省」「訪問」に類するイベントを対象に
- 各記録を以下の形式でJSON配列として最終出力すること:
  [{{"title": "...", "location": "...", "start_date": "...",
     "end_date": "...", "companions": "...", "notes": "..."}}]
- 該当がなければ空配列を返すこと
"""
        result = await agent.ainvoke({"messages": [HumanMessage(content=prompt)]})
        final = result["messages"][-1].content

        try:
            entries = _parse_json(final)
        except Exception:
            log.warning("Failed to parse JSON from %s agent", source)
            entries = []

        trips = [{"source": source, "raw": {}, **e} for e in entries]
        return {"past_trips": trips}

    return _fetch


def make_fetch_notion(tools: ToolRegistry):
    return _make_fetch_node(
        tools,
        "notion",
        "notion",
        "Notion 上の旅行記録データベースやページを検索して抽出してください。",
    )


def make_fetch_gcal(tools: ToolRegistry):
    return _make_fetch_node(
        tools,
        "gcal",
        "calendar",
        "Google Calendar から過去の旅行関連イベントを抽出してください。",
    )


async def fetch_photos_stub(state: TravelState) -> dict[str, Any]:
    """Google Photos 用の自作 MCP が無い時の stub。空リストを返す。"""
    log.info("fetch_photos: stubbed (DISABLE_PHOTOS=true)")
    return {"past_trips": []}


# ---------------------------------------------------------------------
# Preference Analyst
# ---------------------------------------------------------------------


def analyze_preferences_node(state: TravelState) -> dict[str, Any]:
    past = state.get("past_trips") or []
    if not past:
        log.warning("No past trips available; preference profile will be empty.")
        return {"preference_profile": {}}

    prompt = f"""以下は過去の旅行記録です。これを分析して、季節と同行者タイプの
組み合わせごとに嗜好プロファイルをJSONで生成してください。

過去の記録 (最大50件):
{json.dumps(past[:50], ensure_ascii=False, indent=2)}

出力スキーマ:
{{
  "summer_family": {{
    "activity_types": ["水辺", "高原", "屋内施設"],
    "avg_budget_jpy": 150000,
    "typical_duration_nights": 2,
    "preferred_regions": ["長野", "沖縄"],
    "avoided": ["長時間移動", "真夏の屋外"]
  }},
  "winter_business": {{...}},
  ...
}}

該当する組み合わせについてのみキーを作成してください。
JSONのみ出力（コードフェンス不要）。
"""
    resp = llm_planner().invoke([HumanMessage(content=prompt)])
    try:
        profile = _parse_json(resp.content)
    except Exception as e:
        log.exception("Failed to parse preference profile: %s", e)
        profile = {}
    return {"preference_profile": profile}


# ---------------------------------------------------------------------
# Top Planner
# ---------------------------------------------------------------------


def planner_node(state: TravelState) -> dict[str, Any]:
    ctx = state.get("trip_context") or {}
    profile = state.get("preference_profile") or {}
    season = _infer_season(ctx.get("dates", {}))
    key = f"{season}_{ctx.get('trip_type', 'unknown')}"
    relevant = profile.get(key, profile)

    reflexion = state.get("reflexion_result")
    replan_hint = ""
    if reflexion and not reflexion.get("ok"):
        replan_hint = f"""
【再計画のヒント】前回の計画は以下の理由で不適合でした。これを踏まえ修正してください:
理由: {reflexion.get('reason')}
修正案: {reflexion.get('suggested_fix')}
"""

    prompt = f"""あなたは熟練した旅行プランナーです。以下の情報を元に、
最終的な旅程を作るための step-by-step 計画を立ててください。

User intent: {state.get('user_intent')}
Trip context: {json.dumps(ctx, ensure_ascii=False)}
Relevant preference profile: {json.dumps(relevant, ensure_ascii=False)}
{replan_hint}

次のアクションセットから順序を選び、各ステップに合理性を書いてください:
- search_destinations  : 候補地の探索
- review_with_user     : ユーザーレビュー(HITL)
- select_hotels        : 宿泊施設の選定
- plan_daily_activities: 日次アクティビティの組み立て
- optimize_transport   : 移動経路の最適化
- verify_budget        : 予算との整合チェック

出力は JSON 配列のみ (コードフェンス不要):
[{{"action": "...", "rationale": "...", "expected_output": "...",
   "success_criteria": "..."}}]
"""
    resp = llm_planner().invoke([HumanMessage(content=prompt)])
    try:
        plan = _parse_json(resp.content)
    except Exception:
        log.exception("Failed to parse plan; falling back to default.")
        plan = [
            {"action": "search_destinations", "rationale": "fallback",
             "expected_output": "3-5 candidates", "success_criteria": "match profile"},
            {"action": "review_with_user", "rationale": "", "expected_output": "", "success_criteria": ""},
            {"action": "select_hotels", "rationale": "", "expected_output": "", "success_criteria": ""},
            {"action": "plan_daily_activities", "rationale": "", "expected_output": "", "success_criteria": ""},
            {"action": "optimize_transport", "rationale": "", "expected_output": "", "success_criteria": ""},
        ]
    log.info("Planner generated %d steps", len(plan))
    return {"plan": plan, "current_step": 0}


# ---------------------------------------------------------------------
# Executors
# ---------------------------------------------------------------------


def _propose_destinations_prompt(state: TravelState) -> str:
    ctx = state.get("trip_context") or {}
    profile = state.get("preference_profile") or {}
    return f"""ユーザーの条件と嗜好プロファイルから、旅行先の候補を3-5個提案してください。

Intent: {state.get('user_intent')}
Context: {json.dumps(ctx, ensure_ascii=False)}
Profile: {json.dumps(profile, ensure_ascii=False)}

必要なら検索ツールを使って最新の情報も参照してください。

出力は JSON 配列のみ:
[{{"name": "...", "region": "...", "rationale": "...",
   "estimated_cost_jpy": 100000, "best_for": ["..."]}}]
"""


async def propose_destinations_node(state: TravelState, tools: ToolRegistry) -> dict[str, Any]:
    # Web検索やMapsがあれば使う。Executor内部はReAct。
    exec_tools = tools.gmaps() + tools.by_prefix("search")
    agent = create_react_agent(llm_executor(), exec_tools) if exec_tools else None

    prompt = _propose_destinations_prompt(state)

    if agent:
        result = await agent.ainvoke({"messages": [HumanMessage(content=prompt)]})
        content = result["messages"][-1].content
    else:
        content = llm_executor().invoke([HumanMessage(content=prompt)]).content

    try:
        candidates = _parse_json(content)
    except Exception:
        log.exception("Failed to parse destination candidates")
        candidates = []
    return {"destination_candidates": candidates}


def hitl_select_node(state: TravelState) -> dict[str, Any]:
    """ユーザーに候補から選ばせるHITLゲート。interrupt()で一時停止する。"""
    candidates = state.get("destination_candidates") or []
    selected = interrupt(
        {
            "type": "destination_selection",
            "candidates": candidates,
            "message": "候補から一つ選んでください（indexまたは自由記述）",
        }
    )
    # selected はフロント側から Command(resume=...) で再開される。
    # dictならそのまま、intなら候補配列からピック、strなら新規扱い。
    if isinstance(selected, int):
        chosen = candidates[selected]
    elif isinstance(selected, dict):
        chosen = selected
    else:
        chosen = {"name": str(selected), "region": "", "rationale": "user specified"}
    return {"selected_destination": chosen}


async def build_itinerary_node(state: TravelState, tools: ToolRegistry) -> dict[str, Any]:
    dest = state.get("selected_destination")
    ctx = state.get("trip_context") or {}
    profile = state.get("preference_profile") or {}

    # ホテルや観光検索に MCP を使う。Web検索系があれば活用。
    exec_tools = tools.by_prefix("search") + tools.gmaps()
    agent = create_react_agent(llm_executor(), exec_tools) if exec_tools else None

    prompt = f"""以下の条件で {dest.get('name') if dest else '未指定'} の旅程を組み立ててください。

Trip context: {json.dumps(ctx, ensure_ascii=False)}
Destination: {json.dumps(dest, ensure_ascii=False)}
Preferences: {json.dumps(profile, ensure_ascii=False)}

組み立てる内容:
1. 宿泊候補2-3件 (価格帯・立地・家族向け適性)
2. 各日ごとのアクティビティ (朝・昼・夜)
3. 合計予算見積もり

出力は JSON のみ:
{{
  "destination": {{...}},
  "nights": 2,
  "hotels": [{{"name": "...", "price_per_night": 20000, "notes": "..."}}],
  "daily_plan": [{{"day": 1, "morning": "...", "afternoon": "...", "evening": "..."}}],
  "total_cost_jpy": 150000
}}
"""
    if agent:
        result = await agent.ainvoke({"messages": [HumanMessage(content=prompt)]})
        content = result["messages"][-1].content
    else:
        content = llm_executor().invoke([HumanMessage(content=prompt)]).content

    try:
        itinerary = _parse_json(content)
    except Exception:
        log.exception("Failed to parse itinerary")
        itinerary = {"destination": dest, "nights": 0, "hotels": [], "daily_plan": []}
    return {"itinerary": itinerary}


async def optimize_route_node(state: TravelState, tools: ToolRegistry) -> dict[str, Any]:
    it = state.get("itinerary") or {}
    ctx = state.get("trip_context") or {}
    origin = ctx.get("origin", "東京")
    dest = (it.get("destination") or {}).get("name", "")

    gmaps = tools.gmaps()
    if not gmaps:
        log.info("No gmaps tools; skipping route optimization.")
        return {"routes": []}

    agent = create_react_agent(llm_executor(), gmaps)
    prompt = f"""{origin} から {dest} までの移動経路を、Google Maps ツールを使って
複数の交通手段で調べ、所要時間と概算費用を比較してください。

出力は JSON 配列のみ:
[{{"mode": "train", "duration_min": 120, "cost_jpy": 15000, "notes": "..."}}]
"""
    result = await agent.ainvoke({"messages": [HumanMessage(content=prompt)]})
    try:
        routes = _parse_json(result["messages"][-1].content)
    except Exception:
        routes = []
    return {"routes": routes}


# ---------------------------------------------------------------------
# Reflexion
# ---------------------------------------------------------------------


def reflect_node(state: TravelState) -> dict[str, Any]:
    it = state.get("itinerary") or {}
    ctx = state.get("trip_context") or {}
    profile = state.get("preference_profile") or {}
    replan_count = state.get("replan_count", 0)

    prompt = f"""以下の旅程を評価してください:

Itinerary: {json.dumps(it, ensure_ascii=False)}
Budget: {ctx.get('budget_jpy')} JPY
Trip type: {ctx.get('trip_type')}
Profile: {json.dumps(profile, ensure_ascii=False)}

判定項目:
- 予算を大きく超えていないか (20%以内ならOK)
- 嗜好プロファイルと大きく乖離していないか
- 家族/出張の性質に合った構成か

出力 JSON のみ:
{{"ok": true/false, "reason": "...", "suggested_fix": "..."}}
"""
    resp = llm_reflexion().invoke([HumanMessage(content=prompt)])
    try:
        result = _parse_json(resp.content)
    except Exception:
        result = {"ok": True, "reason": "parse_failed", "suggested_fix": ""}

    return {
        "reflexion_result": result,
        "replan_count": replan_count + (0 if result.get("ok") else 1),
    }


def should_replan(state: TravelState) -> str:
    """Reflexion結果を見てroutingを決める。"""
    r = state.get("reflexion_result") or {}
    if r.get("ok"):
        return "optimize_route"
    if state.get("replan_count", 0) >= 2:
        log.warning("Replan limit reached; proceeding anyway.")
        return "optimize_route"
    return "planner"
