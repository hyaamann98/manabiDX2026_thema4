"""フローの分岐と、Claude API 呼び出しの形を確認するテスト。

Claude API と埋め込みモデルは呼ばず、``Judge`` と ``DocumentStore`` を
テスト用のスタブに差し替えてグラフの経路だけを検証する。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inquiry_bot.config import Settings  # noqa: E402
from inquiry_bot.graph import InquiryApp  # noqa: E402
from inquiry_bot.llm import ClaudeJudge, Judge, supports_effort  # noqa: E402
from inquiry_bot.schemas import (  # noqa: E402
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

#: 採否は ``rerank_score``（cross-encoder のスコア）で決まる。``score``（コサイン
#: 類似度）は 1 段目の並び順を決めるだけで、閾値判定には使われない。
SAMPLE_DOCUMENT = {
    "document_id": "paid_leave#1",
    "title": "年次有給休暇 取扱規程（抜粋） - 申請期限",
    "source": "paid_leave.md",
    "text": "## 申請期限\n取得予定日の 3 営業日前までに申請してください。",
    "score": 0.82,
    #: 既定の閾値（Settings.document_score_threshold）より低いので自動回答されない。
    "rerank_score": 0.1,
}
SECOND_DOCUMENT = {
    "document_id": "paid_leave#2",
    "title": "年次有給休暇 取扱規程（抜粋） - 繁忙期の扱い",
    "source": "paid_leave.md",
    "text": "## 繁忙期の扱い\n繁忙期は 5 営業日前までに申請してください。",
    "score": 0.93,
    "rerank_score": 0.95,
}


class StubJudge(Judge):
    """判断結果をテストから指定するためのスタブ。"""

    def __init__(self, **answers: Any) -> None:
        self.answers = answers
        #: 十分性判定は追加説明のループで複数回呼ばれるため、順に消費する。
        self.sufficiency_queue: list[SufficiencyDecision] = list(answers.get("sufficiency", []))

    def judge_sufficiency(self, inquiry: str) -> SufficiencyDecision:
        if self.sufficiency_queue:
            return self.sufficiency_queue.pop(0)
        return SufficiencyDecision(sufficient=True, missing_items=[], follow_up_question="", reason="十分")

    def classify_priority(self, inquiry: str) -> PriorityDecision:
        return self.answers.get("priority", PriorityDecision(label="other", confidence=0.9, reason="該当なし"))

    def judge_document(self, inquiry: str, candidates: list[dict[str, Any]]) -> DocumentDecision:
        """既定では「候補すべてで自己解決できる質問」とみなす。

        依頼と判定させたい場合は ``document=`` で差し替える。
        """

        return self.answers.get(
            "document",
            DocumentDecision(
                inquiry_type="question",
                found=True,
                document_ids=[c["document_id"] for c in candidates],
                reason="候補の記載で回答できる",
            ),
        )

    def answer_from_document(
        self, inquiry: str, documents: list[dict[str, Any]]
    ) -> DocumentAnswer:
        body = "\n".join(d["text"] for d in documents)
        sources = "、".join(d["title"] for d in documents)
        return DocumentAnswer(
            answer=f"{body}\n（出典: {sources}）",
            cited_document_ids=[d["document_id"] for d in documents],
        )

    def classify_it(self, inquiry: str) -> ITDecision:
        return self.answers.get("it", ITDecision(is_it=False, reason="IT ではない"))

    def judge_vendor(self, inquiry: str) -> VendorDecision:
        return self.answers.get("vendor", VendorDecision(vendor_required=False, reason="社内対応"))

    def judge_business(self, inquiry: str) -> BusinessDecision:
        return self.answers.get("business", BusinessDecision(business_related=True, reason="業務に関係する"))

    def route_department(self, inquiry: str) -> DepartmentDecision:
        return self.answers.get(
            "department", DepartmentDecision(department="総務部", summary="対応依頼", reason="一次受け")
        )


class StubStore:
    """検索結果を固定で返すスタブ。

    自動回答するかどうかは ``score`` と ``Settings.document_score_threshold`` の
    比較で決まるので、テストは返す候補のスコアで分岐を作る。
    """

    def __init__(self, candidates: list[dict[str, Any]] | None = None) -> None:
        self._candidates = candidates if candidates is not None else [SAMPLE_DOCUMENT]

    @property
    def size(self) -> int:
        return len(self._candidates)

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        return [dict(c) for c in self._candidates]


class StubReranker:
    """候補に埋め込まれた ``rerank_score`` をそのまま使うスタブ。

    実物は cross-encoder モデルを読み込むため、テストでは差し替える。
    """

    def rerank(self, query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        reranked = [dict(c, rerank_score=c.get("rerank_score", 0.0)) for c in candidates]
        reranked.sort(key=lambda c: c["rerank_score"], reverse=True)
        return reranked


def run_once(
    text: str,
    judge: StubJudge | None = None,
    store: StubStore | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    settings = Settings(api_key="test-key")
    app = InquiryApp(
        settings,
        judge=judge or StubJudge(),
        store=store or StubStore(),
        reranker=StubReranker(),
    )
    return app.run(text, **kwargs)


def insufficient(question: str = "詳しく教えてください") -> SufficiencyDecision:
    return SufficiencyDecision(
        sufficient=False, missing_items=["対象"], follow_up_question=question, reason="情報不足"
    )


# --- 分類の分岐 --------------------------------------------------------------


def test_harassment_goes_to_human():
    judge = StubJudge(priority=PriorityDecision(label="harassment", confidence=0.95, reason="暴言"))
    result = run_once("上司から暴言を受けています。", judge)

    assert result["category"] == "harassment"
    assert result["status"] == "handed_off_to_human"
    assert result["notifications"][0]["to"] == "総務部 問い合わせ担当"


def test_vehicle_accident_is_answered_by_ai():
    judge = StubJudge(priority=PriorityDecision(label="vehicle_accident", confidence=0.9, reason="事故"))
    result = run_once("社用車をぶつけました。", judge)

    assert result["category"] == "vehicle_accident"
    assert result["status"] == "resolved_by_ai"
    # リース会社・保険会社の連絡先を提示している。
    assert "0120-000-111" in result["reply"] and "0120-000-222" in result["reply"]


def test_document_answer_cites_source():
    # 閾値以上の候補が 1 件あれば自動回答する。
    result = run_once("有給休暇の申請期限は？", store=StubStore([SECOND_DOCUMENT]))

    assert result["category"] == "internal_document"
    assert result["status"] == "resolved_by_ai"
    assert result["cited_document_ids"] == ["paid_leave#2"]
    assert result["cited_document_id"] == "paid_leave#2"
    assert "5 営業日前" in result["reply"]


def test_document_answer_uses_every_candidate_above_threshold():
    # 閾値以上が複数あれば、すべてを根拠にして回答する。
    high = dict(SAMPLE_DOCUMENT, rerank_score=0.8)
    result = run_once("有給休暇の申請期限は？", store=StubStore([SECOND_DOCUMENT, high]))

    assert result["cited_document_ids"] == ["paid_leave#2", "paid_leave#1"]
    assert "3 営業日前" in result["reply"] and "5 営業日前" in result["reply"]


def test_rerank_reorders_candidates():
    """採否も並び順もコサイン類似度ではなくリランクスコアで決まる。"""

    # コサイン類似度では #1 が上位だが、リランクでは #2 が上位になる候補。
    low_rank = dict(SAMPLE_DOCUMENT, score=0.99, rerank_score=0.7)
    high_rank = dict(SECOND_DOCUMENT, score=0.60, rerank_score=0.95)
    result = run_once("有給休暇の申請期限は？", store=StubStore([low_rank, high_rank]))

    assert result["cited_document_ids"] == ["paid_leave#2", "paid_leave#1"]
    assert [c["document_id"] for c in result["retrieved"]] == ["paid_leave#2", "paid_leave#1"]


def test_work_request_is_not_auto_answered():
    """関連文書があっても、作業依頼なら自動回答せず人へ回す。

    「G-Order の権限を変更してください」に操作マニュアルは強く関連するが、
    案内しても権限は変わらない。リランクを通過しても AI 判断でここを止める。
    """

    judge = StubJudge(
        document=DocumentDecision(
            inquiry_type="request",
            found=False,
            document_ids=[],
            reason="担当者の作業が必要な依頼のため自動回答しない",
        ),
        it=ITDecision(is_it=True, reason="システムの権限変更"),
    )
    # リランクスコアは閾値を大きく超えている（＝関連度は高い）。
    result = run_once("G-Orderの権限を変更してください", judge, store=StubStore([SECOND_DOCUMENT]))

    assert result["category"] == "it_internal_handoff"
    assert result["cited_document_ids"] == []
    verdict = next(d for d in result["decisions"] if d["node"] == "judge_document")
    assert verdict["output"]["inquiry_type"] == "request"


def test_judge_document_is_skipped_when_nothing_passes_threshold():
    """閾値を超える候補が無ければ、LLM を呼ばずに打ち切る（コスト削減）。"""

    judge = StubJudge(it=ITDecision(is_it=True, reason="システム"))
    result = run_once("有給休暇の申請期限は？", judge, store=StubStore([SAMPLE_DOCUMENT]))

    assert result["category"] == "it_internal_handoff"
    assert not any(d["node"] == "judge_document" for d in result["decisions"])


def test_document_below_threshold_falls_through_to_it_classification():
    # 閾値未満しか無ければ自動回答せず、IT 判定へ回す。
    judge = StubJudge(it=ITDecision(is_it=True, reason="システム"))
    result = run_once("有給休暇の申請期限は？", judge, store=StubStore([SAMPLE_DOCUMENT]))

    assert result["category"] == "it_internal_handoff"
    assert result["cited_document_ids"] == []


def test_it_vendor_route():
    judge = StubJudge(
        it=ITDecision(is_it=True, reason="システム障害"),
        vendor=VendorDecision(vendor_required=True, reason="ベンダー依頼が必要"),
    )
    result = run_once("販売管理システムが復旧しません。", judge)

    # category は終端ノードが設定する。it_route は it_triage の一次判断。
    assert result["category"] == "it_vendor_handoff" and result["it_route"] == "vendor"
    assert result["status"] == "handed_off_to_human"
    assert result["notifications"][0]["to"] == "情報管理室 担当"
    assert "最終判断" in result["handoff"]


def test_it_internal_route():
    judge = StubJudge(it=ITDecision(is_it=True, reason="パスワード"))
    result = run_once("パスワードをリセットしてください。", judge)

    assert result["category"] == "it_internal_handoff" and result["it_route"] == "internal"
    assert result["status"] == "handed_off_to_human"


def test_out_of_scope_gets_warning():
    judge = StubJudge(business=BusinessDecision(business_related=False, reason="私用"))
    result = run_once("おすすめの居酒屋を教えてください。", judge)

    assert result["category"] == "out_of_scope"
    assert "業務に関係のない内容" in result["reply"]


def test_department_routing():
    judge = StubJudge(
        department=DepartmentDecision(department="人事部", summary="社会保険の手続き", reason="人事所管")
    )
    result = run_once("扶養家族が増えます。手続きを教えてください。", judge)

    assert result["category"] == "department_routing"
    assert result["department"] == "人事部"
    assert result["notifications"][0]["to"] == "人事部 担当"


# --- 入口の十分性判定 --------------------------------------------------------


def test_sufficiency_is_logged_but_does_not_branch():
    """情報不足でも分岐せず、そのまま分類へ進む。

    追加説明を求めて入口へ戻すループはフローから外したため、intake の判定結果は
    PoC 評価用のログに残るだけになっている。
    """

    judge = StubJudge(sufficiency=[insufficient()], it=ITDecision(is_it=True, reason="プリンタ"))
    result = run_once("見てほしいです。", judge)

    assert result["category"] == "it_internal_handoff"
    assert result["status"] == "handed_off_to_human"
    intake = next(d for d in result["decisions"] if d["node"] == "intake")
    assert intake["output"]["sufficient"] is False


# --- PoC 評価用のログ --------------------------------------------------------


def test_decisions_are_tagged_for_poc():
    result = run_once("有給休暇の申請期限は？", store=StubStore([SECOND_DOCUMENT]))

    tagged = {d["plan_id"] for d in result["decisions"] if d["poc_target"]}
    assert {"A-①", "A-②"} <= tagged


# --- Claude API のリクエスト形 -----------------------------------------------


class _FakeMessages:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        payload = json.dumps(
            {"label": "harassment", "confidence": 0.9, "reason": "テスト"}, ensure_ascii=False
        )
        return SimpleNamespace(
            stop_reason="end_turn",
            stop_details=None,
            content=[SimpleNamespace(type="text", text=payload)],
        )


def _claude_judge_with_fake_client(**settings: Any) -> tuple[ClaudeJudge, _FakeMessages]:
    import anthropic

    judge = ClaudeJudge.__new__(ClaudeJudge)  # __init__ は実クライアントを作るため回避
    fake = _FakeMessages()
    judge._anthropic = anthropic
    judge._client = SimpleNamespace(beta=SimpleNamespace(messages=fake))
    judge._settings = Settings(api_key="test-key", **settings)
    return judge, fake


def test_claude_request_shape():
    judge, fake = _claude_judge_with_fake_client()
    decision = judge.classify_priority("上司から暴言を受けています。")

    assert isinstance(decision, PriorityDecision) and decision.label == "harassment"
    call = fake.calls[0]
    assert call["model"] == "claude-opus-5"
    assert call["output_config"]["format"]["schema"] == strict_schema(PriorityDecision)
    assert call["output_config"]["effort"] == "low"
    # 機微な本文で拒否された場合に備えたサーバ側フォールバック。
    assert call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["fallbacks"] == "default"
    # プロンプトはリクエスト間で変わらないためキャッシュする。
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}


def test_effort_is_omitted_for_models_without_support():
    # Haiku 4.5 に effort を送ると 400 になるため、モデルを見て外す。
    assert supports_effort("claude-opus-5") and not supports_effort("claude-haiku-4-5-20251001")

    judge, fake = _claude_judge_with_fake_client(model="claude-haiku-4-5-20251001")
    judge.classify_priority("テスト")

    assert "effort" not in fake.calls[0]["output_config"]
    assert fake.calls[0]["output_config"]["format"]["type"] == "json_schema"


def test_claude_refusal_raises():
    judge, fake = _claude_judge_with_fake_client()

    def refuse(**kwargs: Any) -> Any:
        return SimpleNamespace(
            stop_reason="refusal", stop_details=SimpleNamespace(category="cyber"), content=[]
        )

    fake.create = refuse  # type: ignore[method-assign]
    try:
        judge.classify_priority("テスト")
    except RuntimeError as error:
        assert "cyber" in str(error)
    else:
        raise AssertionError("拒否時に RuntimeError が送出されなかった")


def test_strict_schema_is_closed():
    schema = strict_schema(PriorityDecision)
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"label", "confidence", "reason"}
