"""LangGraphで共有される状態スキーマ。"""

from __future__ import annotations

from operator import add
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph.message import add_messages


class TripContext(TypedDict, total=False):
    """ユーザーが指定する旅行の前提。"""

    trip_type: Literal["family", "business", "solo", "couple"]
    dates: dict[str, str]  # {"start": "2026-08-10", "end": "2026-08-12"}
    budget_jpy: int
    party_size: int
    origin: str  # 出発地 (例: "東京")
    constraints: list[str]  # ["飛行機NG", "小学生がいる", "ペット同伴"]


class PastTrip(TypedDict, total=False):
    """MCPから取得した過去の旅行記録を正規化したもの。"""

    source: Literal["notion", "gcal", "photos"]
    title: str
    location: str
    start_date: str
    end_date: str
    companions: str
    notes: str
    raw: dict[str, Any]  # 元データ


class Destination(TypedDict, total=False):
    name: str
    region: str
    rationale: str          # なぜこの候補か (プロファイルとの紐づけ)
    estimated_cost_jpy: int
    best_for: list[str]     # ["涼しい", "家族向け"] など


class Itinerary(TypedDict, total=False):
    destination: Destination
    nights: int
    hotels: list[dict[str, Any]]
    daily_plan: list[dict[str, Any]]   # [{day: 1, morning: ..., afternoon: ...}, ...]
    total_cost_jpy: int


class ReflexionResult(TypedDict, total=False):
    ok: bool
    reason: str
    suggested_fix: str


class PlanStep(TypedDict, total=False):
    action: str              # "search_destinations" | "propose_hotels" | ...
    rationale: str
    expected_output: str
    success_criteria: str


class TravelState(TypedDict, total=False):
    """エージェント全体で共有するステート。"""

    # 入力
    user_intent: str
    trip_context: TripContext

    # Contextレイヤーの出力。fetch_*ノードが並列でappendする。
    past_trips: Annotated[list[PastTrip], add]
    preference_profile: dict[str, Any]

    # Planレイヤー
    plan: list[PlanStep]
    current_step: int

    # Executeレイヤー
    destination_candidates: list[Destination]
    selected_destination: Destination | None
    itinerary: Itinerary | None
    routes: list[dict[str, Any]]

    # Reflexion
    reflexion_result: ReflexionResult | None
    replan_count: int  # 無限ループ防止用

    # 対話ログ
    messages: Annotated[list, add_messages]
