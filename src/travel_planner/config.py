"""アプリ全体の設定とLLMインスタンス。"""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel

load_dotenv()


class Settings(BaseModel):
    """環境変数から読み込む設定値。"""

    anthropic_api_key: str
    notion_token: str | None = None
    notion_trips_db_id: str | None = None
    google_maps_api_key: str | None = None
    gcal_creds_path: str | None = None
    langsmith_api_key: str | None = None
    disable_photos: bool = True
    checkpoint_db_path: str = "./checkpoints.sqlite"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            anthropic_api_key=os.environ["ANTHROPIC_API_KEY"],
            notion_token=os.getenv("NOTION_TOKEN"),
            notion_trips_db_id=os.getenv("NOTION_TRIPS_DB_ID"),
            google_maps_api_key=os.getenv("GOOGLE_MAPS_API_KEY"),
            gcal_creds_path=os.getenv("GCAL_CREDS_PATH"),
            langsmith_api_key=os.getenv("LANGSMITH_API_KEY"),
            disable_photos=os.getenv("DISABLE_PHOTOS", "true").lower() == "true",
            checkpoint_db_path=os.getenv("CHECKPOINT_DB_PATH", "./checkpoints.sqlite"),
        )


# モデル識別子
MODEL_OPUS = "claude-opus-4-7"
MODEL_HAIKU = "claude-haiku-4-5-20251001"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()


def llm_planner() -> ChatAnthropic:
    """計画立案・嗜好分析用の高性能モデル。extended thinking有効。"""
    return ChatAnthropic(
        model=MODEL_OPUS,
        max_tokens=8000,
        thinking={"type": "enabled", "budget_tokens": 4000},
        timeout=120,
    )


def llm_executor() -> ChatAnthropic:
    """各Executor用の軽量モデル。"""
    return ChatAnthropic(
        model=MODEL_HAIKU,
        max_tokens=4000,
        timeout=60,
    )


def llm_reflexion() -> ChatAnthropic:
    """自己評価用。Haikuで十分。"""
    return ChatAnthropic(
        model=MODEL_HAIKU,
        max_tokens=2000,
        timeout=60,
    )
