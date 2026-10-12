"""AI の各判断の出力スキーマ。

フロー図の「（AI が判断）」1 つにつき 1 モデル。Claude 実行時は
Structured Outputs のスキーマとして、モック実行時は戻り値の型として使う。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

#: 担当部署の候補（モックの組織）。
Department = Literal["総務部", "人事部", "経理部", "情報管理室", "営業管理部"]


class SufficiencyDecision(BaseModel):
    """問い合わせ内容が十分か？（A-⑤ / PoC 対象外）"""

    sufficient: bool = Field(description="分類と回答に足る情報が揃っていれば true")
    missing_items: list[str] = Field(description="不足している情報の項目名。十分なら空配列")
    follow_up_question: str = Field(description="不足時に問い合わせ者へ返す追加説明の依頼文。十分なら空文字")
    reason: str = Field(description="判断理由（1〜2 文）")


class PriorityDecision(BaseModel):
    """ハラスメント / 車両事故か？（A-① / PoC 対象）"""

    label: Literal["harassment", "vehicle_accident", "other"] = Field(
        description="ハラスメント関係なら harassment、車両事故関係なら vehicle_accident、それ以外は other"
    )
    confidence: float = Field(description="確信度 0.0〜1.0")
    reason: str = Field(description="判断理由（1〜2 文）")


class DocumentDecision(BaseModel):
    """社内ドキュメントだけで自動回答してよいか（A-② 前半 / PoC 対象）。

    リランクで絞り込んだ候補を読み、「関連しているか」ではなく
    「これで問い合わせ者の用が足りるか」を判断する。
    """

    inquiry_type: Literal["question", "request"] = Field(
        description="担当者の作業が必要な依頼なら request、手順や規程を知れば済む質問なら question"
    )
    found: bool = Field(
        description="候補ドキュメントだけで問い合わせ者が自己解決できるなら true。"
        "作業依頼（request）の場合は必ず false"
    )
    document_ids: list[str] = Field(
        description="根拠とするドキュメント ID の一覧。found が false なら空配列"
    )
    reason: str = Field(description="判断理由（1〜2 文）")


class DocumentThresholdDecision(BaseModel):
    """社内ドキュメントで回答できるか（A-② 前半 / PoC 対象）。

    ``DocumentDecision`` と違い LLM の出力ではなく、RAG の類似度スコアと閾値から
    決定的に組み立てる。``found`` というキー名は ``route_document`` が参照するため、
    ``DocumentDecision`` と揃えている。
    """

    found: bool = Field(description="閾値以上の候補が 1 件以上あれば true")
    document_ids: list[str] = Field(description="閾値以上だった候補のドキュメント ID")
    threshold: float = Field(description="判定に使った類似度スコアの下限")
    top_score: float = Field(description="候補の最高スコア。候補が無ければ 0.0")
    reason: str = Field(description="判断理由")


class DocumentAnswer(BaseModel):
    """社内ドキュメントに基づく自動回答（A-② 後半 / PoC 対象）"""

    answer: str = Field(description="問い合わせ者へ返す回答文。ドキュメントの記載内容だけで書く")
    cited_document_ids: list[str] = Field(
        description="回答の根拠として実際に使用したドキュメント ID の一覧"
    )


class ITDecision(BaseModel):
    """IT 関係か？（A-① / PoC 対象）"""

    is_it: bool = Field(description="PC・ネットワーク・社内システムなど IT 関係なら true")
    reason: str = Field(description="判断理由（1〜2 文）")


class VendorDecision(BaseModel):
    """ベンダー対応が必要か？の一次判断（A-③ / PoC 対象）"""

    vendor_required: bool = Field(description="ベンダーへの依頼が必要と考えられるなら true")
    reason: str = Field(description="判断理由（1〜2 文）")


class BusinessDecision(BaseModel):
    """業務に関係あるか？（A-④ / PoC 対象）"""

    business_related: bool = Field(description="業務に関係する問い合わせなら true")
    reason: str = Field(description="判断理由（1〜2 文）")


class DepartmentDecision(BaseModel):
    """担当部署の決定（A-⑥ / PoC 対象）"""

    department: Department = Field(description="対応を依頼する部署")
    summary: str = Field(description="担当部署へ送る依頼文の要約（1〜2 文）")
    reason: str = Field(description="その部署を選んだ理由（1〜2 文）")


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic モデルから Structured Outputs 用の JSON Schema を作る。

    ``additionalProperties: false`` とすべてのプロパティの ``required`` が
    必要なため、Pydantic の出力に後から付け足す。
    """

    schema = model.model_json_schema()
    schema["additionalProperties"] = False
    schema["required"] = list(schema.get("properties", {}))
    schema.pop("title", None)
    for prop in schema.get("properties", {}).values():
        prop.pop("title", None)
    return schema
