"""実行時設定と固定値。

設定はプロジェクト直下の ``.env`` から読み込む（``.env.example`` を参照）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPT_DIR = PROJECT_ROOT / "prompts"
DATA_DIR = PROJECT_ROOT / "data"
#: 社内ドキュメントの原本（PDF）。scripts/pdf_to_markdown.py の入力元。
DOCUMENT_PDF_DIR = DATA_DIR / "documents"
#: 変換後の Markdown。RAG がベクトル化・検索するのはこちら。
DOCUMENT_DIR = DATA_DIR / "documents_md"
ENV_FILE = PROJECT_ROOT / ".env"

#: 問い合わせ対応に利用する LLM。
DEFAULT_MODEL = "claude-opus-5"
#: RAG 用の埋め込みモデル（bi-encoder）。広く速く候補を拾う一次検索に使う。
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
#: リランク用のモデル（cross-encoder）。問い合わせと文書を一体で読み、
#: 「話題が近いか」ではなく「この問いに答えているか」を採点する。
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
#: 分類系は思考を浅くしてコストを抑える（low|medium|high|xhigh|max）。
DEFAULT_EFFORT = "low"
#: 一次検索（bi-encoder）が返す候補数。ここでは絞り込まず、広めに拾ってリランクへ渡す。
DEFAULT_RETRIEVAL_TOP_K = 20
#: 自動回答の根拠に採用するリランクスコアの下限。
#: scripts/measure_rag_scores.py の実測（正解ラベル別のスコア分布）で決めた値。
DEFAULT_SCORE_THRESHOLD = 0.5
#: 閾値を超えていても、根拠として回答生成に渡す上限件数。
DEFAULT_RERANK_TOP_K = 5

#: 車両事故時に提示する連絡先（モックデータ）。
LEASE_COMPANY = {"name": "〇〇リース株式会社 事故受付センター", "tel": "0120-000-111"}
INSURANCE_COMPANY = {"name": "〇〇損害保険 事故受付ダイヤル", "tel": "0120-000-222"}

#: 通知先（モックデータ）。
GENERAL_AFFAIRS = "総務部 問い合わせ担当"
IT_OFFICE = "情報管理室 担当"


def load_env() -> None:
    """``.env`` を環境変数に読み込む（既存の環境変数は上書きしない）。"""

    load_dotenv(ENV_FILE)


class MissingAPIKeyError(RuntimeError):
    """``ANTHROPIC_API_KEY`` が設定されていない。"""


@dataclass(slots=True)
class Settings:
    """1 回の実行を通して使う設定。"""

    api_key: str
    model: str = DEFAULT_MODEL
    effort: str = DEFAULT_EFFORT
    max_tokens: int = 4096
    #: 安全性分類による拒否時にサーバ側で別モデルへ退避する。
    enable_fallbacks: bool = True

    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    reranker_model: str = DEFAULT_RERANKER_MODEL
    collection_name: str = "internal_documents"
    document_dir: Path = DOCUMENT_DIR
    #: None ならインメモリ、パス指定で ChromaDB を永続化。
    persist_dir: Path | None = Path(".chroma_db")
    #: 一次検索が返す候補数（絞り込みはリランクに任せるので広めに取る）。
    retrieval_top_k: int = DEFAULT_RETRIEVAL_TOP_K
    #: このリランクスコア以上の候補を、自動回答の根拠に使う。
    #: 0 件なら社内ドキュメントでは回答できないと判断して IT 判定へ回す。
    document_score_threshold: float = DEFAULT_SCORE_THRESHOLD
    #: 閾値を超えていても、根拠として渡すのはリランク上位この件数まで。
    rerank_top_k: int = DEFAULT_RERANK_TOP_K

    verbose: bool = False

    @classmethod
    def from_env(cls, **overrides: object) -> "Settings":
        """``.env`` / 環境変数から設定を作る。"""

        load_env()
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise MissingAPIKeyError(
                f"ANTHROPIC_API_KEY が設定されていません。{ENV_FILE} に記載してください"
                "（.env.example を参照）。"
            )
        persist_dir_str = os.environ.get("PERSIST_DIR", ".chroma_db")
        persist_dir = Path(persist_dir_str) if persist_dir_str.lower() != "none" else None

        values: dict[str, object] = {
            "api_key": api_key,
            "model": os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL),
            "effort": os.environ.get("ANTHROPIC_EFFORT", DEFAULT_EFFORT),
            "embedding_model": os.environ.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            "reranker_model": os.environ.get("RERANKER_MODEL", DEFAULT_RERANKER_MODEL),
            "retrieval_top_k": int(
                os.environ.get("RETRIEVAL_TOP_K", DEFAULT_RETRIEVAL_TOP_K)
            ),
            "document_score_threshold": float(
                os.environ.get("DOCUMENT_SCORE_THRESHOLD", DEFAULT_SCORE_THRESHOLD)
            ),
            "rerank_top_k": int(os.environ.get("RERANK_TOP_K", DEFAULT_RERANK_TOP_K)),
            "persist_dir": persist_dir,
        }
        values.update(overrides)
        return cls(**values)  # type: ignore[arg-type]
