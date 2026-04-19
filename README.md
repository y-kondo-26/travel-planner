# travel-planner

LangGraph + Claude Opus 4.7 + MCP で動く自律型の旅行計画立案エージェントのスターターテンプレ。

## アーキテクチャ

Plan-and-Execute 階層構成:

1. **Context layer** — Notion / Google Calendar / Google Photos から過去データを MCP 経由で並列取得し、Preference Analyst が季節×同行者タイプ別の嗜好プロファイルに集約
2. **Plan layer** — Top Planner (Opus 4.7) がユーザーの目的と嗜好から全工程を計画
3. **Execute layer** — Destination Proposer → HITL ゲート → Itinerary Builder → Route Optimizer を逐次実行
4. **Reflexion** — 予算・嗜好との乖離を検知したら再計画へループバック

各 Executor は内部では ReAct ループで動作（戦略=Plan-and-Execute / 戦術=ReAct の階層）。

## Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (推奨) または pip
- Node.js 20+ (MCP サーバー起動用)
- API キー/トークン:
  - `ANTHROPIC_API_KEY`
  - `NOTION_TOKEN` ([Notion Integration](https://www.notion.so/profile/integrations) から)
  - `GOOGLE_MAPS_API_KEY`
  - Google OAuth 認証情報 (Calendar 用)
  - `LANGSMITH_API_KEY` (任意、観測用)

## Setup

```bash
# 1. 依存関係
uv sync
# または: pip install -e .

# 2. 環境変数
cp .env.example .env
# .env を編集して各種キーを設定

# 3. ローカル checkpointer 用 SQLite は自動生成される
```

## Run

```bash
# 対話モード
uv run python -m travel_planner.main

# または
uv run python run.py
```

実行すると、ユーザーの希望を受け取って Plan → 候補提示 → HITL 選択 → 旅程組み立て → 経路最適化 まで流れます。

## カスタマイズポイント

| ファイル | 役割 | いじるべき場面 |
|---|---|---|
| `src/travel_planner/state.py` | 状態スキーマ | 新しい属性を持たせたい時 |
| `src/travel_planner/mcp_setup.py` | MCP サーバー定義 | 新しいデータソース追加時 |
| `src/travel_planner/nodes.py` | 各ノードの実装・プロンプト | 計画品質の改善時 |
| `src/travel_planner/graph.py` | ワークフロー | ノードの順序や分岐の変更時 |
| `src/travel_planner/config.py` | モデル・予算設定 | コスト調整・モデル切替時 |

## Google Photos について

2026年4月時点で Google Photos の公式 MCP サーバーは存在しません。現状の選択肢:

1. **Google Takeout で位置情報メタデータをエクスポート → ローカル SQLite → 自作 MCP でラップ** (推奨)
2. Google Photos Library API を叩く自作 MCP を書く (OAuth 対応が必要)
3. 初期フェーズは Photos を無効化 (`DISABLE_PHOTOS=true` を .env に)

本テンプレは 3 をデフォルトにしており、Notion + Calendar だけでも動作します。

## LangSmith でのトレース

`.env` で `LANGCHAIN_TRACING_V2=true` と `LANGSMITH_API_KEY` を設定すると、全ノードの入出力が自動で記録されます。プロンプト調整の初期段階で強力です。

## コスト目安

1 回の計画立案フローでおおよそ:
- Opus 4.7 (Planner + Analyst): 入出力合計 30〜60k tokens
- Haiku 4.5 (他): 10〜20k tokens

Extended thinking を Planner で使用しているので思考 tokens も加算されます。月次で運用するなら Prompt Caching の併用を推奨。

## 次のステップ

- [ ] Notion DB のスキーマを固定してパース精度を上げる
- [ ] Preference profile を Redis でキャッシュ
- [ ] Hotel 検索を専用 MCP (Booking 等) に差し替え
- [ ] Postgres checkpointer に移行 (プロダクション)
- [ ] フロントエンド (Next.js 等) と SSE で接続
