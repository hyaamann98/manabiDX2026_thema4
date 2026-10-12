"""フロー図の各処理をノードとして実装する。

ノード名と PoC 計画（A-①〜A-⑥）の対応は ``POC_TARGETS`` を参照。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from .config import GENERAL_AFFAIRS, INSURANCE_COMPANY, IT_OFFICE, LEASE_COMPANY, Settings
from .llm import Judge
from .notifier import Notification, Notifier
from .rag import DocumentStore, Reranker
from .schemas import DocumentThresholdDecision
from .state import InquiryState

#: ノード名 -> (PoC 計画上の ID, 説明)。スライドの★に対応する。
POC_TARGETS: dict[str, tuple[str, str]] = {
    "classify_priority": ("A-①", "ハラスメント・車両事故の検出"),
    "search_documents": ("A-②", "社内ドキュメントの検索とリランク（RAG）"),
    "judge_document": ("A-②", "その文書で自己解決できるかの判定"),
    "answer_from_document": ("A-②", "社内ドキュメントに基づく自動回答"),
    "classify_it": ("A-①", "IT 関係の検出"),
    "it_triage": ("A-③", "ベンダー対応の必要性の一次判断"),
    "classify_business": ("A-④", "業務に関係するかの判断"),
    "route_department": ("A-⑥", "担当部署の決定"),
}


class InquiryNodes:
    """判断（Judge）・検索（DocumentStore）・通知（Notifier）を束ねたノード集合。"""

    def __init__(
        self,
        judge: Judge,
        store: DocumentStore,
        reranker: Reranker,
        notifier: Notifier,
        settings: Settings,
    ) -> None:
        self.judge = judge
        self.store = store
        self.reranker = reranker
        self.notifier = notifier
        self.settings = settings

    # ------------------------------------------------------------------
    # 共通ヘルパー
    # ------------------------------------------------------------------

    def _decision(self, node: str, decision: BaseModel) -> dict[str, Any]:
        """AI 判断を PoC 評価用のログ形式にする。"""

        plan_id, description = POC_TARGETS.get(node, ("-", ""))
        return {
            "node": node,
            "plan_id": plan_id,
            "poc_target": node in POC_TARGETS,
            "description": description,
            "output": decision.model_dump(),
        }

    def _notify(self, to: str, subject: str, body: str, kind: str = "notify") -> dict[str, Any]:
        return self.notifier.send(Notification(to=to, subject=subject, body=body, kind=kind))

    # ------------------------------------------------------------------
    # 入口：問い合わせ内容が十分か？（AI が判断 / A-⑤）
    #
    # 判定結果は PoC 評価用のログに残すだけで、分岐には使わない
    # （追加説明を求めて入口へ戻すループはフローから外したため）。
    # ------------------------------------------------------------------

    def intake(self, state: InquiryState) -> dict[str, Any]:
        text = state["inquiry_text"]
        decision = self.judge.judge_sufficiency(text)
        return {
            "decisions": [self._decision("intake", decision)],
            "trace": [f"intake: sufficient={decision.sufficient}"],
        }

    # ------------------------------------------------------------------
    # ハラスメント / 車両事故か？（AI が判断 / A-① ★PoC 対象）
    # ------------------------------------------------------------------

    def classify_priority(self, state: InquiryState) -> dict[str, Any]:
        decision = self.judge.classify_priority(state["inquiry_text"])
        return {
            "decisions": [self._decision("classify_priority", decision)],
            "trace": [f"classify_priority: {decision.label} (conf={decision.confidence:.2f})"],
        }

    def route_priority(self, state: InquiryState) -> str:
        label = state["decisions"][-1]["output"]["label"]
        return {
            "harassment": "handle_harassment",
            "vehicle_accident": "handle_vehicle_accident",
        }.get(label, "search_documents")

    # 1) ハラスメントに分類された場合：通知のうえ人が電話対応する。
    def handle_harassment(self, state: InquiryState) -> dict[str, Any]:
        notification = self._notify(
            to=GENERAL_AFFAIRS,
            subject="【至急】ハラスメントに関する問い合わせ",
            body=(
                f"ハラスメントに分類された問い合わせです。電話での対応をお願いします。\n\n"
                f"問い合わせ者: {state.get('inquirer', '不明')}\n本文:\n{state['inquiry_text']}"
            ),
        )
        return {
            "category": "harassment",
            "status": "handed_off_to_human",
            # AI は内容に踏み込まず、担当者から連絡する旨のみ返す。
            "reply": "ご連絡ありがとうございます。内容を確認し、総務部の担当者よりお電話にてご連絡いたします。",
            "handoff": "総務部の担当者が問い合わせ者に電話対応（人が担当）",
            "notifications": [notification],
            "trace": ["handle_harassment: 総務部へ通知し人へ引き継ぎ"],
        }

    # 2) 車両事故に分類された場合：AI が対応フローと連絡先を提示する。
    def handle_vehicle_accident(self, state: InquiryState) -> dict[str, Any]:
        reply = (
            "車両事故に関するご連絡ありがとうございます。次の手順でご対応ください。\n"
            "1. 負傷者がいる場合は救護を最優先し、警察（110）へ連絡してください。\n"
            f"2. {LEASE_COMPANY['name']}（{LEASE_COMPANY['tel']}）へご自身で連絡してください。\n"
            f"3. {INSURANCE_COMPANY['name']}（{INSURANCE_COMPANY['tel']}）へご自身で連絡してください。\n"
            "4. 上記の連絡後、事故の状況と連絡結果を所属長および総務部へご報告ください。"
        )
        notification = self._notify(
            to=GENERAL_AFFAIRS,
            subject="【連絡】車両事故に関する問い合わせに自動対応しました",
            body=f"以下の問い合わせに対し、対応フローと連絡先を案内しました。\n\n{state['inquiry_text']}\n\n---\n{reply}",
        )
        return {
            "category": "vehicle_accident",
            "status": "resolved_by_ai",
            "reply": reply,
            "handoff": "",
            "notifications": [notification],
            "trace": ["handle_vehicle_accident: 対応フローを案内し総務部へ通知"],
        }

    # ------------------------------------------------------------------
    # 社内ドキュメントに記載されているか？（AI・RAG が判断 / A-② ★PoC 対象）
    # ------------------------------------------------------------------

    def search_documents(self, state: InquiryState) -> dict[str, Any]:
        """社内ドキュメントで自動回答できるかを 3 段階で判定する。

        1. 一次検索（bi-encoder）… 候補を広く拾う。ここでは絞り込まない。
        2. リランク（cross-encoder）… 問い合わせと文書を一体で読んで採点し直し、
           閾値で関連の薄い候補を落とす。
        3. AI 判断（Claude）… 残った候補を読み、「作業依頼ではないか」
           「その文書だけで問い合わせ者の用が足りるか」を判断する。

        3 が必要なのは、リランカーが測れるのは関連度までだからである。
        「G-Order の権限を変更してください」に操作マニュアルは強く関連するが、
        案内しても権限は変わらない。関連度と自己解決可能性は別物なので分けて判定する。
        """

        inquiry = state["inquiry_text"]
        reranked = self.reranker.rerank(inquiry, self.store.search(inquiry))

        threshold = self.settings.document_score_threshold
        shortlist = [c for c in reranked if c["rerank_score"] >= threshold]
        shortlist = shortlist[: self.settings.rerank_top_k]
        top_score = reranked[0]["rerank_score"] if reranked else 0.0

        stage1 = DocumentThresholdDecision(
            found=bool(shortlist),
            document_ids=[c["document_id"] for c in shortlist],
            threshold=threshold,
            top_score=top_score,
            reason=(
                f"リランクスコア {threshold} 以上の候補が {len(shortlist)} 件"
                f"（候補 {len(reranked)} 件・最高スコア {top_score:.3f}）"
            ),
        )
        decisions = [self._decision("search_documents", stage1)]
        trace = [
            f"search_documents: shortlist={len(shortlist)}/{len(reranked)} "
            f"rerank_top={top_score:.3f} threshold={threshold}"
        ]

        if not shortlist:
            # 関連する候補が無い時点で確定するので、LLM は呼ばない（コスト削減）。
            return {
                "retrieved": reranked,
                "cited_document_ids": [],
                "cited_document_id": "",
                "decisions": decisions,
                "trace": trace + ["judge_document: 候補なしのためスキップ（found=False）"],
            }

        verdict = self.judge.judge_document(inquiry, shortlist)
        # 根拠は LLM が選んだものに限る（候補として渡しただけの文書は使わない）。
        shortlist_ids = [c["document_id"] for c in shortlist]
        cited_ids: list[str] = []
        if verdict.found:
            cited_ids = [i for i in verdict.document_ids if i in shortlist_ids]
            # 回答できると判断したのに ID の指定が無い／不正な場合は候補をそのまま使う。
            cited_ids = cited_ids or shortlist_ids
        decisions.append(self._decision("judge_document", verdict))
        trace.append(
            f"judge_document: found={verdict.found} type={verdict.inquiry_type} "
            f"cited={len(cited_ids)}"
        )
        return {
            # 閾値未満の候補も分析用に残す（リランク順）。
            "retrieved": reranked,
            "cited_document_ids": cited_ids,
            "cited_document_id": cited_ids[0] if cited_ids else "",
            "decisions": decisions,
            "trace": trace,
        }

    # RAG検索後の条件分岐
    def route_document(self, state: InquiryState) -> str:
        return "answer_from_document" if state["decisions"][-1]["output"]["found"] else "classify_it"

    # 3) 社内ドキュメントに記載されている内容の場合：AI が自動回答する。
    def answer_from_document(self, state: InquiryState) -> dict[str, Any]:
        # 閾値以上だった候補をすべて根拠として渡す。
        selected_ids = set(state.get("cited_document_ids") or [])
        # 候補のうち、閾値以上の候補を抽出する
        documents = [c for c in state.get("retrieved", []) if c["document_id"] in selected_ids]
        if not documents:
            # found=True のときしかこのノードに来ないので通常は空にならない。
            documents = (state.get("retrieved") or [])[:1]

        answer = self.judge.answer_from_document(state["inquiry_text"], documents)
        # 実際に根拠として使ったと LLM が申告した ID を採用する。
        cited_ids = answer.cited_document_ids or [d["document_id"] for d in documents]
        cited = ", ".join(cited_ids)
        notification = self._notify(
            to=GENERAL_AFFAIRS,
            subject="【連絡】社内ドキュメントに基づき自動回答しました",
            body=f"問い合わせ:\n{state['inquiry_text']}\n\n回答:\n{answer.answer}\n\n参照: {cited}",
        )
        return {
            "category": "internal_document",
            "status": "resolved_by_ai",
            "reply": answer.answer,
            "cited_document_ids": cited_ids,
            "cited_document_id": cited_ids[0] if cited_ids else "",
            "handoff": "",
            "notifications": [notification],
            "decisions": [self._decision("answer_from_document", answer)],
            "trace": [f"answer_from_document: cited={cited}"],
        }

    # ------------------------------------------------------------------
    # IT 関係か？（AI が判断 / A-① ★PoC 対象）
    # ------------------------------------------------------------------

    def classify_it(self, state: InquiryState) -> dict[str, Any]:
        decision = self.judge.classify_it(state["inquiry_text"])
        return {
            "decisions": [self._decision("classify_it", decision)],
            "trace": [f"classify_it: is_it={decision.is_it}"],
        }

    def route_it(self, state: InquiryState) -> str:
        return "it_triage" if state["decisions"][-1]["output"]["is_it"] else "classify_business"

    # 4) IT 関係：ベンダー対応が必要かを一次判断する（A-③ ★PoC 対象）。
    def it_triage(self, state: InquiryState) -> dict[str, Any]:
        decision = self.judge.judge_vendor(state["inquiry_text"])
        # TODO: categoryを排除する（まだ最終分岐していないため）
        return {
            "category": "it",
            "it_route": "vendor" if decision.vendor_required else "internal",
            "decisions": [self._decision("it_triage", decision)],
            "trace": [f"it_triage: vendor_required={decision.vendor_required}"],
        }

    def route_vendor(self, state: InquiryState) -> str:
        return "it_vendor_handoff" if state["it_route"] == "vendor" else "it_internal_handoff"

    # AIによりベンダー対応が必要と一次判断された場合
    def it_vendor_handoff(self, state: InquiryState) -> dict[str, Any]:
        reason = state["decisions"][-1]["output"]["reason"]
        notification = self._notify(
            to=IT_OFFICE,
            subject="【対応依頼】ベンダー対応が必要と一次判断した問い合わせ",
            body=(
                f"AI の一次判断: ベンダー対応が必要\n理由: {reason}\n\n"
                f"本文:\n{state['inquiry_text']}\n\n"
                "※ベンダー対応の要否は担当者が最終判断してください。"
            ),
            kind="request",
        )
        return {
            "category": "it_vendor_handoff",
            "status": "handed_off_to_human",
            "reply": "お問い合わせ内容を情報管理室へ連携しました。担当者よりご連絡いたします。",
            "handoff": "情報管理室の担当者がベンダー対応の要否を最終判断し、必要ならベンダー会社へ依頼（人が最終判断）",
            "notifications": [notification],
            "trace": ["it_vendor_handoff: 情報管理室へ通知（ベンダー対応）"],
        }

    # 情報管理室対応（ベンダー対応不要と判断された場合）
    def it_internal_handoff(self, state: InquiryState) -> dict[str, Any]:
        reason = state["decisions"][-1]["output"]["reason"]
        notification = self._notify(
            to=IT_OFFICE,
            subject="【対応依頼】社内対応と一次判断した IT 問い合わせ",
            body=f"AI の一次判断: 社内対応\n理由: {reason}\n\n本文:\n{state['inquiry_text']}",
            kind="request",
        )
        return {
            "category": "it_internal_handoff",
            "status": "handed_off_to_human",
            "reply": "お問い合わせ内容を情報管理室へ連携しました。担当者よりご連絡いたします。",
            "handoff": "情報管理室の担当者が対応を引き継ぐ（人が担当）",
            "notifications": [notification],
            "trace": ["it_internal_handoff: 情報管理室へ通知（社内対応）"],
        }

    # ------------------------------------------------------------------
    # 業務に関係あるか？（AI が判断 / A-④ ★PoC 対象）
    # ------------------------------------------------------------------

    def classify_business(self, state: InquiryState) -> dict[str, Any]:
        decision = self.judge.judge_business(state["inquiry_text"])
        return {
            "decisions": [self._decision("classify_business", decision)],
            "trace": [f"classify_business: business_related={decision.business_related}"],
        }

    def route_business(self, state: InquiryState) -> str:
        return "route_department" if state["decisions"][-1]["output"]["business_related"] else "warn_out_of_scope"

    # 担当部署を決定し、対応依頼を送信する（A-⑥ ★PoC 対象）。
    def route_department(self, state: InquiryState) -> dict[str, Any]:
        decision = self.judge.route_department(state["inquiry_text"])
        notification = self._notify(
            to=f"{decision.department} 担当",
            subject="【対応依頼】問い合わせの対応をお願いします",
            body=f"{decision.summary}\n\n本文:\n{state['inquiry_text']}\n\n割り当て理由: {decision.reason}",
            kind="request",
        )
        return {
            "category": "department_routing",
            "department": decision.department,
            "status": "handed_off_to_human",
            "reply": f"お問い合わせ内容を{decision.department}へ連携しました。担当者よりご連絡いたします。",
            "handoff": f"{decision.department}の担当者が対応を引き継ぐ（人が担当）",
            "notifications": [notification],
            "decisions": [self._decision("route_department", decision)],
            "trace": [f"route_department: {decision.department}"],
        }

    # 業務に関係しない場合：注意喚起し、総務部へ通知する。
    def warn_out_of_scope(self, state: InquiryState) -> dict[str, Any]:
        reply = (
            "お問い合わせありがとうございます。こちらの窓口は業務に関する問い合わせを受け付けております。"
            "業務に関係のない内容は送信をお控えいただきますようお願いいたします。"
        )
        notification = self._notify(
            to=GENERAL_AFFAIRS,
            subject="【連絡】業務外の問い合わせに注意喚起しました",
            body=f"本文:\n{state['inquiry_text']}\n\n返信:\n{reply}",
        )
        return {
            "category": "out_of_scope",
            "status": "resolved_by_ai",
            "reply": reply,
            "handoff": "",
            "notifications": [notification],
            "trace": ["warn_out_of_scope: 注意喚起し総務部へ通知"],
        }
