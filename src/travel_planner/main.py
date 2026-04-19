"""対話CLI。LangGraphを起動してHITLで止まったらユーザー入力を受け付ける。"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any

from langgraph.types import Command
from rich.console import Console
from rich.panel import Panel
from rich.prompt import IntPrompt, Prompt

from travel_planner.graph import build_graph

console = Console()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


def _prompt_trip_context() -> dict[str, Any]:
    """対話で trip_context を集める。実アプリでは Web UI 等で取得する。"""
    console.print(Panel.fit("[bold]旅行計画アシスタント[/bold]"))

    user_intent = Prompt.ask("どんな旅行をしたいですか？", default="夏に家族で涼しい所に行きたい")
    trip_type = Prompt.ask(
        "旅行タイプ", choices=["family", "business", "solo", "couple"], default="family"
    )
    start = Prompt.ask("開始日 (YYYY-MM-DD)", default="2026-08-10")
    end = Prompt.ask("終了日 (YYYY-MM-DD)", default="2026-08-12")
    budget = IntPrompt.ask("予算 (JPY)", default=200000)
    party_size = IntPrompt.ask("人数", default=4)
    origin = Prompt.ask("出発地", default="東京")
    constraints_raw = Prompt.ask("制約 (カンマ区切り、無ければ空)", default="")
    constraints = [c.strip() for c in constraints_raw.split(",") if c.strip()]

    return {
        "user_intent": user_intent,
        "trip_context": {
            "trip_type": trip_type,
            "dates": {"start": start, "end": end},
            "budget_jpy": budget,
            "party_size": party_size,
            "origin": origin,
            "constraints": constraints,
        },
    }


def _print_candidates(candidates: list[dict[str, Any]]) -> None:
    console.print()
    console.print(Panel.fit("[bold cyan]候補地[/bold cyan]"))
    for i, c in enumerate(candidates):
        console.print(
            f"[bold]{i}[/bold]: [green]{c.get('name')}[/green] ({c.get('region')})"
            f"  ~{c.get('estimated_cost_jpy'):,} JPY"
            if c.get("estimated_cost_jpy")
            else f"[bold]{i}[/bold]: [green]{c.get('name')}[/green] ({c.get('region')})"
        )
        console.print(f"    {c.get('rationale')}")


def _print_itinerary(it: dict[str, Any]) -> None:
    console.print()
    console.print(Panel.fit("[bold cyan]旅程[/bold cyan]"))
    console.print(json.dumps(it, ensure_ascii=False, indent=2))


def _print_routes(routes: list[dict[str, Any]]) -> None:
    if not routes:
        return
    console.print()
    console.print(Panel.fit("[bold cyan]移動経路[/bold cyan]"))
    for r in routes:
        console.print(
            f"- {r.get('mode')}: {r.get('duration_min')}分  "
            f"{r.get('cost_jpy'):,} JPY  {r.get('notes', '')}"
        )


async def run_once():
    compiled, cp_ctx = await build_graph()
    try:
        initial = _prompt_trip_context()
        thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        console.print("\n[dim]計画立案を開始します...[/dim]\n")

        # 1st run: intake -> fetch -> analyze -> plan -> propose -> (interrupt)
        result = await compiled.ainvoke(initial, config=config)

        # 候補提示 & HITL
        while "__interrupt__" in result:
            intr = result["__interrupt__"][0].value
            if intr.get("type") == "destination_selection":
                _print_candidates(intr.get("candidates", []))
                idx = IntPrompt.ask(
                    "\n選択する候補の番号", default=0, show_default=True
                )
                result = await compiled.ainvoke(Command(resume=idx), config=config)
            else:
                # 未知のinterrupt種別はそのまま空文字で再開
                result = await compiled.ainvoke(Command(resume=""), config=config)

        # 結果表示
        _print_itinerary(result.get("itinerary") or {})
        _print_routes(result.get("routes") or [])

        reflexion = result.get("reflexion_result") or {}
        if reflexion and not reflexion.get("ok"):
            console.print(
                f"\n[yellow]注意: {reflexion.get('reason')}[/yellow]\n"
                f"推奨修正: {reflexion.get('suggested_fix')}"
            )

        console.print("\n[green]完了。[/green]")
    finally:
        # checkpointer の async ctx を閉じる
        await cp_ctx.__aexit__(None, None, None)


def main():
    asyncio.run(run_once())


if __name__ == "__main__":
    main()
