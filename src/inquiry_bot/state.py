"""LangGraph で受け渡す問い合わせの状態。"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class InquiryState(TypedDict, total=False):
    """1 件の問い合わせが処理される間の状態。

    ``trace`` / ``decisions`` / ``notifications`` は各ノードが差分だけを返し、
    LangGraph 側で連結される。
    """

    # --- 入力 ---
    inquiry_id: str
    inquirer: str
    original_text: str
    inquiry_text: str

    # --- 途中経過 ---
    #: harassment / vehicle_accident / internal_document /
    #: it_vendor_handoff / it_internal_handoff / department_routing / out_of_scope
    category: str
    #: IT 関連のときのみ vendor / internal。
    it_route: str
    department: str
    retrieved: list[dict[str, Any]]
    #: 自動回答の根拠に使うドキュメント ID の一覧。
    #: 累積ではなく上書きしたいので Annotated[..., operator.add] は付けない。
    cited_document_ids: list[str]
    #: 上記の先頭 1 件。既存の表示・集計との互換のために残している。
    cited_document_id: str

    # --- 出力 ---
    #: 問い合わせ者へ返す文面（AI が対応する場合のみ）。
    reply: str
    #: 人が引き継ぐ内容。人手対応が不要なら空文字。
    handoff: str
    #: resolved_by_ai / handed_off_to_human
    status: str

    notifications: Annotated[list[dict[str, Any]], operator.add]
    #: AI 判断のログ。PoC の正誤評価はここを突き合わせる。
    decisions: Annotated[list[dict[str, Any]], operator.add]
    trace: Annotated[list[str], operator.add]
