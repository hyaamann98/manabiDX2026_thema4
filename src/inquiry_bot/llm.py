"""AI 判断の実装。

フロー図の「（AI が判断）」「（AI が対応）」を、Claude API の
Structured Outputs で 1 判断 = 1 リクエストとして実装する。
プロンプトは ``prompts/`` に置き、判断の種類ごとに切り替える。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Any, TypeVar

from pydantic import BaseModel

from .config import PROMPT_DIR, Settings
from .schemas import (
    BusinessDecision,
    DepartmentDecision,
    DocumentAnswer,
    DocumentDecision,
    ITDecision,
    PriorityDecision,
    SufficiencyDecision,
    VendorDecision,
    strict_schema,
)

T = TypeVar("T", bound=BaseModel)

#: ``output_config.effort`` を受け付けないモデル。指定すると 400 になるため送らない。
MODELS_WITHOUT_EFFORT = ("haiku-4-5", "sonnet-4-5", "claude-3")


def supports_effort(model: str) -> bool:
    """``output_config.effort`` を送ってよいモデルか。"""

    return not any(name in model for name in MODELS_WITHOUT_EFFORT)


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    """``prompts/`` からプロンプトを読み込み、共通部分と連結する。"""

    common = (PROMPT_DIR / "_common.md").read_text(encoding="utf-8")
    body = (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")
    return f"{common}\n\n---\n\n{body}"


class Judge(ABC):
    """フロー図の「（AI が判断）」「（AI が対応）」に対応する判断の集合。"""

    @abstractmethod
    def judge_sufficiency(self, inquiry: str) -> SufficiencyDecision: ...

    @abstractmethod
    def classify_priority(self, inquiry: str) -> PriorityDecision: ...

    @abstractmethod
    def judge_document(self, inquiry: str, candidates: list[dict[str, Any]]) -> DocumentDecision: ...

    @abstractmethod
    def answer_from_document(
        self, inquiry: str, documents: list[dict[str, Any]]
    ) -> DocumentAnswer: ...

    @abstractmethod
    def classify_it(self, inquiry: str) -> ITDecision: ...

    @abstractmethod
    def judge_vendor(self, inquiry: str) -> VendorDecision: ...

    @abstractmethod
    def judge_business(self, inquiry: str) -> BusinessDecision: ...

    @abstractmethod
    def route_department(self, inquiry: str) -> DepartmentDecision: ...


# --------------------------------------------------------------------------
# Claude API 版
# --------------------------------------------------------------------------


class ClaudeJudge(Judge):
    """Claude API に Structured Outputs で判断させる実装。"""

    def __init__(self, settings: Settings) -> None:
        import anthropic  # 遅延 import（グラフ構築だけの用途では不要なため）

        self._anthropic = anthropic
        self._client = anthropic.Anthropic(api_key=settings.api_key)
        self._settings = settings

    def _decide(self, prompt_name: str, schema: type[T], user_content: str) -> T:
        system = [
            {
                "type": "text",
                "text": load_prompt(prompt_name),
                # プロンプトは問い合わせごとに変わらないのでキャッシュする。
                "cache_control": {"type": "ephemeral"},
            }
        ]
        output_config: dict[str, Any] = {
            "format": {"type": "json_schema", "schema": strict_schema(schema)}
        }
        if self._settings.effort and supports_effort(self._settings.model):
            output_config["effort"] = self._settings.effort

        kwargs: dict[str, Any] = {
            "model": self._settings.model,
            "max_tokens": self._settings.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user_content}],
            "output_config": output_config,
        }
        if self._settings.enable_fallbacks:
            # ハラスメント相談など機微な本文で安全性分類が拒否した場合に、
            # サーバ側で別モデルへ退避させる。
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["fallbacks"] = "default"

        try:
            response = self._client.beta.messages.create(**kwargs)
        except self._anthropic.AuthenticationError as error:
            raise RuntimeError(
                f"Claude API の認証に失敗しました。.env の ANTHROPIC_API_KEY を確認してください: {error}"
            ) from error
        if response.stop_reason == "refusal":
            detail = getattr(response.stop_details, "category", None)
            raise RuntimeError(f"Claude が応答を拒否しました（category={detail}）")
        text = next(block.text for block in response.content if block.type == "text")
        # JSON出力をPythonオブジェクトに変換（同時に型チェックも）
        return schema.model_validate_json(text)

    def judge_sufficiency(self, inquiry: str) -> SufficiencyDecision:
        return self._decide("sufficiency", SufficiencyDecision, f"# 問い合わせ本文\n{inquiry}")

    def classify_priority(self, inquiry: str) -> PriorityDecision:
        # 戻り値は、Pythonオブジェクト（label/confidence/reason）
        return self._decide("classify_priority", PriorityDecision, f"# 問い合わせ本文\n{inquiry}")

    @staticmethod
    def _format_documents(documents: list[dict[str, Any]], heading: str = "候補") -> str:
        """検索結果をプロンプトに載せる形に整える。"""

        blocks = [
            f"## {heading} {i + 1}\n- document_id: {d['document_id']}\n- タイトル: {d['title']}\n"
            f"- 類似度: {d['score']:.3f}\n- 本文:\n{d['text']}"
            for i, d in enumerate(documents)
        ]
        return "\n\n".join(blocks) if blocks else "（候補なし）"

    # リランクで絞り込んだ候補を Claude に読ませ、自動回答してよいかを尋ねる。
    # リランカーは「関連しているか」までしか判定できないため、
    # 「作業依頼ではないか」「その文書で用が足りるか」はここで見る。
    def judge_document(self, inquiry: str, candidates: list[dict[str, Any]]) -> DocumentDecision:
        return self._decide(
            "document_relevance",
            DocumentDecision,
            f"# 問い合わせ本文\n{inquiry}\n\n"
            f"# 絞り込まれた社内ドキュメント候補\n{self._format_documents(candidates)}",
        )

    def answer_from_document(
        self, inquiry: str, documents: list[dict[str, Any]]
    ) -> DocumentAnswer:
        return self._decide(
            "document_answer",
            DocumentAnswer,
            f"# 問い合わせ本文\n{inquiry}\n\n"
            f"# 根拠ドキュメント\n{self._format_documents(documents, '根拠ドキュメント')}",
        )

    # IT関連かどうかの判断
    def classify_it(self, inquiry: str) -> ITDecision:
        return self._decide("classify_it", ITDecision, f"# 問い合わせ本文\n{inquiry}")

    # ベンダー依頼の必要性の一次判断
    def judge_vendor(self, inquiry: str) -> VendorDecision:
        return self._decide("vendor_triage", VendorDecision, f"# 問い合わせ本文\n{inquiry}")

    # 業務に関係あるかどうかの判断
    def judge_business(self, inquiry: str) -> BusinessDecision:
        return self._decide("business_relevance", BusinessDecision, f"# 問い合わせ本文\n{inquiry}")

    def route_department(self, inquiry: str) -> DepartmentDecision:
        return self._decide("department_routing", DepartmentDecision, f"# 問い合わせ本文\n{inquiry}")


def build_judge(settings: Settings) -> Judge:
    return ClaudeJudge(settings)
