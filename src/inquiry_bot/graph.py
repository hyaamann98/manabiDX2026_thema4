"""LangGraph によるフローの組み立て。

ノードとエッジはスライド「仮称）問い合わせ自動対応システム」のフロー図と
1 対 1 で対応させている。
"""

from __future__ import annotations

import uuid
from typing import Any

from langgraph.graph import END, START, StateGraph

from .config import Settings
from .llm import Judge, build_judge
from .nodes import InquiryNodes
from .notifier import Notifier
from .rag import DocumentStore, Reranker
from .state import InquiryState


def build_graph(nodes: InquiryNodes) -> StateGraph:
    """ノード集合から状態グラフを組み立てる（コンパイル前）。"""

    # グラフの初期化
    # ノードに伴う実行関数には、InquiryStateが渡される
    graph = StateGraph(InquiryState)

    # ノードの定義（ノードID、実行される関数）
    graph.add_node("intake", nodes.intake)
    graph.add_node("classify_priority", nodes.classify_priority)
    graph.add_node("handle_harassment", nodes.handle_harassment)
    graph.add_node("handle_vehicle_accident", nodes.handle_vehicle_accident)
    graph.add_node("search_documents", nodes.search_documents)
    graph.add_node("answer_from_document", nodes.answer_from_document)
    graph.add_node("classify_it", nodes.classify_it)
    graph.add_node("it_triage", nodes.it_triage)
    graph.add_node("it_vendor_handoff", nodes.it_vendor_handoff)
    graph.add_node("it_internal_handoff", nodes.it_internal_handoff)
    graph.add_node("classify_business", nodes.classify_business)
    graph.add_node("route_department", nodes.route_department)
    graph.add_node("warn_out_of_scope", nodes.warn_out_of_scope)

    # 問い合わせデータの取得　（開始ノード, 終了ノード）
    graph.add_edge(START, "intake")
    graph.add_edge("intake","classify_priority")

    # ハラスメント/車両事故/ドキュメント検索？　（開始ノード, 判定ロジック, 分岐パターン）
    graph.add_conditional_edges(
        "classify_priority",
        nodes.route_priority,
        {
            "handle_harassment": "handle_harassment",
            "handle_vehicle_accident": "handle_vehicle_accident",
            "search_documents": "search_documents",
        },
    )
    # ハラスメント/車両事故の場合は、個別処理に移る（PoCでは検証しない）
    graph.add_edge("handle_harassment", END)
    graph.add_edge("handle_vehicle_accident", END)

    # RAG検索後の条件分岐（RAG検索結果で自動回答/それ以外（IT関連など））
    graph.add_conditional_edges(
        "search_documents",
        nodes.route_document,
        {"answer_from_document": "answer_from_document", "classify_it": "classify_it"},
    )
    graph.add_edge("answer_from_document", END)

    # IT 関係か？
    graph.add_conditional_edges(
        "classify_it",
        nodes.route_it,
        {"it_triage": "it_triage", "classify_business": "classify_business"},
    )
    # ベンダー対応が必要か？
    graph.add_conditional_edges(
        "it_triage",
        nodes.route_vendor,
        {"it_vendor_handoff": "it_vendor_handoff", "it_internal_handoff": "it_internal_handoff"},
    )
    graph.add_edge("it_vendor_handoff", END)
    graph.add_edge("it_internal_handoff", END)

    # 業務に関係あるか？
    graph.add_conditional_edges(
        "classify_business",
        nodes.route_business,
        {"route_department": "route_department", "warn_out_of_scope": "warn_out_of_scope"},
    )
    graph.add_edge("route_department", END)
    graph.add_edge("warn_out_of_scope", END)

    return graph


class InquiryApp:
    """コンパイル済みグラフと依存オブジェクトをまとめて持つ。

    ``judge`` / ``store`` はテストで差し替えられるように受け取れる。
    """

    def __init__(
        self,
        settings: Settings,
        judge: Judge | None = None,
        store: DocumentStore | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = settings
        self.notifier = Notifier(verbose=settings.verbose)
        # RAG 1 段目（bi-encoder）: 候補を広く拾う
        self.store = store or DocumentStore(settings)
        # RAG 2 段目（cross-encoder）: 候補を採点し直して絞る
        self.reranker = reranker or Reranker(settings)
        # LLM判断用のクラス
        self.judge = judge or build_judge(settings)
        # ノード関数のクラス
        self.nodes = InquiryNodes(
            self.judge, self.store, self.reranker, self.notifier, settings
        )
        # グラフ定義のクラス
        self.graph = build_graph(self.nodes)
        # コンパイル済みグラフ
        self.compiled = self.graph.compile()

    def run(
        self,
        text: str,
        inquirer: str = "社員A",
        inquiry_id: str | None = None,
    ) -> dict[str, Any]:
        """問い合わせ 1 件を処理し、最終状態を返す。"""

        initial: InquiryState = {
            "inquiry_id": inquiry_id or uuid.uuid4().hex[:8],
            "inquirer": inquirer,
            "original_text": text,
            "inquiry_text": text,
            "status": "in_progress",
            "notifications": [],
            "decisions": [],
            "trace": [],
        }
        # .invokeによるグラフ実行と結果の返却
        return dict(self.compiled.invoke(initial))

    def mermaid(self) -> str:
        """フロー図を Mermaid 記法で出力する（スライドとの突き合わせ用）。"""

        return self.compiled.get_graph().draw_mermaid()


def build_app(settings: Settings | None = None) -> InquiryApp:
    return InquiryApp(settings or Settings.from_env())


def run_inquiry(text: str, settings: Settings | None = None, **kwargs: Any) -> dict[str, Any]:
    """単発実行のショートカット。"""

    return build_app(settings).run(text, **kwargs)
