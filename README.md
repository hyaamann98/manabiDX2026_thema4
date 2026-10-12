# 問い合わせ自動対応システム（PoC）

社員からの問い合わせに自動対応するための自動対応システムです。
開発段階であるため、PoC用のシステムです（2026年10月12日時点）。
問い合わせの分類はLLM（Claude API）で行い、社内ドキュメントに記載されている内容は RAG で自動回答します。

## セットアップ
### 仮想環境の作成およびパッケージインストール
```bash
python3 -m venv .venv 
python3 install -r requirements.txt
```
### envファイルの準備
```bash
cp .env.example .env 
```
### CLAUDE APIキーの取得
CLAUDEのプラットフォームで、APIキーを取得し、.envに記載する。  
CLAUDEのプラットフォームリンク：https://platform.claude.com/

####  `.env` の設定項目:

| 変数 | 必須 | 既定値 | 内容 |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | ○ | — | Claude API のキー |
| `ANTHROPIC_MODEL` | | `claude-opus-5` | 判断・回答に使うモデル |
| `ANTHROPIC_EFFORT` | | `low` | 思考の深さ（`low`〜`max`）。分類主体のため既定は `low` |
| `EMBEDDING_MODEL` | | `intfloat/multilingual-e5-small` | RAG 1 段目の埋め込みモデル（bi-encoder） |
| `RERANKER_MODEL` | | `BAAI/bge-reranker-v2-m3` | RAG 2 段目のリランカー（cross-encoder） |
| `RETRIEVAL_TOP_K` | | `20` | RAG１ 段目が返す候補数 |
| `DOCUMENT_SCORE_THRESHOLD` | | `0.5` | 自動回答の根拠に採用するRAG２段目のリランクスコアの下限値 |
| `RERANK_TOP_K` | | `5` | 根拠として回答生成に渡す上限件数 |

## 使い方
### 社内ドキュメントをmd形式への変換（pdf→md）
`data/documents/*.pdf` を追加・変更したら、必ず再実行すること。
- 入力：pdf形式のドキュメント
- 出力：md形式に変換されたドキュメント
```bash
python3 scripts/pdf_to_markdown.py     # PDF → data/documents_md/（API 不要）
```

### Embedding・推論実行
EmbeddingとPoC用データの推論は同じソースファイル（run_poc.py）で実行する。

#### Embeddingの準備
config.pyのpersist_dirにて、Embeddingされたベクトルの保存先を指定する。
```python
persist_dir: Path | None = Path(".chroma_db")
```
#### Embeddingと問い合わせ対応の実行
次のコマンドでEmbeddingと問い合わせ対応を実行する。
persist_dirで指定したディレクトリ下が空であればEmbeddingを実行し、
persist_dirで指定したディレクトリ下にデータがあれば、Embeddingなしで問い合わせ対応が実行される。
```bash
python3 run_poc.py                     
```

初回実行時は埋め込みモデル（約 0.5GB）とリランカー（約 2.3GB）がダウンロードされる。
どちらもローカル実行なので、以降の推論に API 課金は発生しない。
`effort` は非対応のモデル（Haiku 4.5 など）では自動的に送信を省く。

1 件あたり 2〜4 回の API 呼び出し（十分性判定・分類・回答生成など）が走る。
`run_poc.py` は PoC用全データを処理するため、実行には相応の API 課金が発生する。

## システムのアルゴリズム

### RAGによる自動回答のアルゴリズム

社内ドキュメントで自動回答してよいかを判定する際、以下の 3 段階を用います。

```
280チャンク ─[bi-encoder]→ 20件 ─[cross-encoder]→ 閾値以上を5件まで ─[Claude]→ 自動回答 or 人へ
            事前計算・高速        関連度で絞る                    自己解決できるか
```

**1. 一次検索（bi-encoder）**

`DocumentStore` が問い合わせと文書を別々にベクトル化してコサイン類似度で拾う段階です。

- **特徴**：文書側を事前計算できるため高速（ネットワーク往復なし）
- **制限**：測れるのは「話題の近さ」まで。スコアの絶対値は問い合わせをまたいで比較できない
- **注意**：e5 系は無関係な文でも 0.75 程度のスコアを返し、実用域が 0.74〜0.92 と狭い
- **動作**：この段階では絞り込まず、`RETRIEVAL_TOP_K`（既定20件）をすべて次段へ渡す

**2. リランク（cross-encoder）**

`Reranker` が問い合わせと文書を連結して一体で読み、関連度を採点し直す段階です。

- **特徴**：問い合わせごとに計算するため時間はかかるが、スコアは問い合わせ間で比較可能
- **閾値判定**：**この段階でスコアが `DOCUMENT_SCORE_THRESHOLD`（既定0.5）を超えたもののみを採用**
- **API節約**：通過が 0 件なら確定し、次の AI 判断（段階3）は実行しない

**3. AI 判断（Claude による自己解決可能性の判定）**

残った候補を Claude に読ませ、**関連度ではなく自己解決可能性**を判断する段階です。

文書関連度では区別できないケース例：

| 問い合わせ | ヒットする文書 | 関連度 | あるべき挙動 |
|---|---|---|---|
| 「名刺の発注方法は？」 | FAQ「名刺を発注したい」 | 高 | **自動回答** |
| 「G-Order の権限を変更してください」 | G-Order 操作マニュアル | 高 | **情報管理室へ**（案内しても権限は変わらない） |
| 「G-Order で E-903 エラーが出る」 | マニュアル「E-9xx」 | 高 | **ベンダーへ**（文書の答え自体が「ベンダーへ連絡」） |

分かれ目は **作業依頼かどうか**、そして **文書の回答がエスカレーション指示でないか**であり、これは文意の解釈を要するため AI が判断します。

**⚠️ 重要な注意点**

一次検索のコサイン類似度だけで採否を判定してはいけません。実測では、段階1と2だけで判定すると、正例と負例が分離できず誤自動回答が多発します（過去19件の誤自動回答を記録）。

**閾値の調整方法**

`scripts/measure_rag_scores.py` を実行すると、正解ラベル別のスコア分布と、閾値ごとの再現率・誤検知率を出力します。コーパスやモデルを変更した場合は、都度計測し直してください。

## ディレクトリ構成

```
run_poc.py                 PoC の実行と評価（140 件）
scripts/
  pdf_to_markdown.py       社内ドキュメント PDF → Markdown
  measure_rag_scores.py    閾値決定用のスコア計測
src/inquiry_bot/
  graph.py                 LangGraph のノード・エッジ定義
  nodes.py                 各ノードの処理
  llm.py                   AI 判断（Claude API + Structured Outputs）
  schemas.py               AI 判断の出力スキーマ
  rag.py                   社内ドキュメント検索（DocumentStore=一次検索 / Reranker=リランク）
  notifier.py              通知
  state.py, config.py
prompts/                   判断ごとのプロンプト
data/documents/            社内ドキュメントの原本 PDF 22 本（モックデータ）
data/documents_md/         上記を変換した Markdown。RAG がインデックスするのはこちら
data/poc_test_inquiries.csv  PoC 用の問い合わせ 140 件（正解ラベル・参照ドキュメント付き）
data/poc_results.jsonl     run_poc.py の出力
data/rag_scores.jsonl      measure_rag_scores.py の出力
tests/
```

## PoC 時点での割り切り

- **通知・送信**: 実際にはメールやチャットに送らず、内容を記録して表示するだけ（`notifier.py`）。
- **社内ドキュメント**: `data/documents/` のモック 22 本。実データに差し替えて使う。
- **リース会社・保険会社の連絡先、通知先の部署名**: `config.py` の固定値（ダミー）。
- **追加説明のやり取り**: 情報不足の問い合わせに追加説明を求めて入口へ戻すループは
  フローから外してある。`intake` の十分性判定は実行されるが、結果はログに残るだけ。
- **ベクトル DB**: 既定はインメモリで、実行のたびに再インデックスする。
  `Settings.persist_dir` を指定すると ChromaDB に永続化できる。
