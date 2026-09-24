# manabiDX2026_thema4 — 仮称）問い合わせ自動対応システム（PoC）

`practice02_0922.pdf` のフロー図を、`docs/design/handle_inquiry.md` の技術スタック
（Python 3.11 / LangGraph / Claude API / sentence-transformers / ChromaDB）で実装したもの。

フロー図の「（AI が判断）」「（AI が対応）」はすべて Claude API（Structured Outputs）で行い、
社内ドキュメントの検索は sentence-transformers + ChromaDB の RAG で行う。

## セットアップ

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env    # .env に ANTHROPIC_API_KEY を記載する
```

`.env` の設定項目:

| 変数 | 必須 | 既定値 | 内容 |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | ○ | — | Claude API のキー |
| `ANTHROPIC_MODEL` | | `claude-opus-5` | 判断・回答に使うモデル |
| `ANTHROPIC_EFFORT` | | `low` | 思考の深さ（`low`〜`max`）。分類主体のため既定は `low` |
| `EMBEDDING_MODEL` | | `intfloat/multilingual-e5-small` | RAG の埋め込みモデル |

## 使い方

```bash
.venv/bin/python handle_inquiry.py --sample            # サンプル 13 件を一括処理
.venv/bin/python handle_inquiry.py --sample --verbose  # AI 判断の内訳と経路も表示
.venv/bin/python handle_inquiry.py --text "有給休暇の申請期限を教えてください"
.venv/bin/python handle_inquiry.py --sample --json     # JSONL で出力（評価用）
.venv/bin/python handle_inquiry.py --graph             # フロー図を Mermaid で出力
.venv/bin/python -m pytest tests/                      # テスト（API は呼ばない）
```

`--model` / `--effort` で `.env` の設定を 1 回だけ上書きできる。
初回実行時は埋め込みモデルがダウンロードされる。
`effort` は非対応のモデル（Haiku 4.5 など）では自動的に送信を省く。

1 件あたり 2〜4 回の API 呼び出し（十分性判定・分類・RAG 判定・回答生成）が走る。

## フローとスライドの対応

| フロー図の判断・処理 | ノード | PoC | 実装 |
|---|---|---|---|
| 問い合わせ内容が十分か？ | `intake` | A-⑤ | `prompts/sufficiency.md` |
| 具体的な状況説明を要求する | `request_details` | A-⑤ | 追加説明を受け取り `intake` へ戻る |
| ハラスメント/車両事故関係？ | `classify_priority` | ★A-① | `prompts/classify_priority.md` |
| 1) ハラスメント | `handle_harassment` | — | 総務部へ通知 → 人が電話対応 |
| 2) 車両事故 | `handle_vehicle_accident` | — | AI が対応フローと連絡先を提示 → 総務部へ通知 |
| 社内ドキュメントに記載されている？ | `search_documents` | ★A-② | RAG 検索 + `prompts/document_relevance.md` |
| 3) 社内ドキュメントに記載あり | `answer_from_document` | ★A-② | `prompts/document_answer.md` → 総務部へ通知 |
| IT 関係？ | `classify_it` | ★A-① | `prompts/classify_it.md` |
| 4) IT 関係／ベンダー対応が必要？ | `it_triage` | ★A-③ | `prompts/vendor_triage.md`。最終判断は人 |
| ベンダー対応／社内対応 | `it_vendor_handoff` / `it_internal_handoff` | — | 情報管理室へ通知 → 人が引き継ぎ |
| 業務に関係ある？ | `classify_business` | ★A-④ | `prompts/business_relevance.md` |
| 担当部署を決定し依頼を送信 | `route_department` | ★A-⑥ | `prompts/department_routing.md` |
| 業務に関係ない場合の注意喚起 | `warn_out_of_scope` | — | AI が注意喚起 → 総務部へ通知 |
| （追加）情報不足のまま滞留 | `escalate_incomplete` | — | 追加説明を 2 回求めても揃わなければ総務部へ |

★ = スライドの PoC 検証対象。判断ログ（`decisions`）に `plan_id` と `poc_target` を
付けているので、`--json` の出力をそのまま正誤評価（B-①/B-②）に使える。

## 構成

```
handle_inquiry.py          CLI
src/inquiry_bot/
  graph.py                 LangGraph のノード・エッジ定義
  nodes.py                 各ノードの処理
  llm.py                   AI 判断（Claude API + Structured Outputs）
  schemas.py               AI 判断の出力スキーマ
  rag.py                   社内ドキュメント検索（ChromaDB + sentence-transformers）
  notifier.py              通知
  state.py, config.py
prompts/                   判断ごとのプロンプト
data/documents/            社内ドキュメント（RAG 対象、モックデータ）
data/sample_inquiries.jsonl  サンプル問い合わせ 13 件（正解ラベル付き）
tests/
```

## PoC 時点での割り切り

- **通知・送信**: 実際にはメールやチャットに送らず、内容を記録して表示するだけ（`notifier.py`）。
- **社内ドキュメント**: `data/documents/` のサンプル 6 本。実データに差し替えて使う。
- **リース会社・保険会社の連絡先、通知先の部署名**: `config.py` の固定値（ダミー）。
- **問い合わせ者とのやり取り**: サンプルの `followups` を返信とみなしてループを回す。
  実運用では問い合わせ者の返信を受け取って `intake` から再開する。
- **ベクトル DB**: 既定はインメモリで、実行のたびに再インデックスする。
  `Settings.persist_dir` を指定すると ChromaDB に永続化できる。
