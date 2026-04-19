"""MCPサーバー群への接続。

langchain-mcp-adapters 経由で stdio / streamable_http の MCP サーバーを
LangChain tools として取得する。
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from travel_planner.config import get_settings

log = logging.getLogger(__name__)


def _build_server_configs() -> dict[str, dict[str, Any]]:
    """.envの内容に応じてMCPサーバー定義を組み立てる。"""
    s = get_settings()
    servers: dict[str, dict[str, Any]] = {}

    if s.notion_token:
        servers["notion"] = {
            "command": "npx",
            "args": ["-y", "@notionhq/notion-mcp-server"],
            "env": {
                # Notion MCPサーバが期待するヘッダ形式
                "OPENAPI_MCP_HEADERS": (
                    f'{{"Authorization": "Bearer {s.notion_token}", '
                    f'"Notion-Version": "2022-06-28"}}'
                ),
            },
            "transport": "stdio",
        }

    if s.gcal_creds_path:
        # コミュニティ製のGoogle Calendar MCP。Goggleから公式MCPが出たら差し替え。
        servers["gcal"] = {
            "command": "npx",
            "args": ["-y", "@cocal/google-calendar-mcp"],
            "env": {"GOOGLE_OAUTH_CREDENTIALS": s.gcal_creds_path},
            "transport": "stdio",
        }

    if s.google_maps_api_key:
        servers["gmaps"] = {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-google-maps"],
            "env": {"GOOGLE_MAPS_API_KEY": s.google_maps_api_key},
            "transport": "stdio",
        }

    # TODO: Photos 用の自作MCPをここに追加する
    # if not s.disable_photos:
    #     servers["photos"] = {...}

    return servers


class ToolRegistry:
    """MCPから取得したツール群を用途別に分類する薄いラッパー。"""

    def __init__(self, tools: list[BaseTool]):
        self._tools = tools
        self._by_name = {t.name: t for t in tools}

    def all(self) -> list[BaseTool]:
        return list(self._tools)

    def by_prefix(self, prefix: str) -> list[BaseTool]:
        """ツール名のプレフィックスでフィルタ。MCPサーバ名がプレフィックスに入る。"""
        return [t for t in self._tools if prefix.lower() in t.name.lower()]

    def get(self, name: str) -> BaseTool | None:
        return self._by_name.get(name)

    def notion(self) -> list[BaseTool]:
        return self.by_prefix("notion")

    def gcal(self) -> list[BaseTool]:
        return self.by_prefix("calendar")

    def gmaps(self) -> list[BaseTool]:
        return self.by_prefix("maps")


async def build_tools() -> ToolRegistry:
    """全MCPサーバーに接続し、ツールをまとめて返す。"""
    configs = _build_server_configs()
    if not configs:
        log.warning("MCPサーバーが一つも設定されていません。.envを確認してください。")
        return ToolRegistry([])

    log.info("Connecting to MCP servers: %s", list(configs.keys()))
    client = MultiServerMCPClient(configs)
    tools = await client.get_tools()
    log.info("Loaded %d tools from MCP", len(tools))
    return ToolRegistry(tools)
