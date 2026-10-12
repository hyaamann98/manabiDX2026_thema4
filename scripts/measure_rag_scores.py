#!/usr/bin/env python3
"""RAG の類似度スコア分布を計測し、自動回答に使う閾値を決めるための材料を出す。

``data/poc_test_inquiries.csv`` の全件を ``DocumentStore.search()` にかけ、
正解ラベル別のスコア分布と、閾値候補ごとの再現率／誤検知率を表示する。
LangGraph も Claude API も通さないので、実行コストは 0。

    python scripts/measure_rag_scores.py
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inquiry_bot.config import DATA_DIR, Settings  # noqa: E402
from inquiry_bot.rag import DocumentStore, Reranker  # noqa: E402

INQUIRY_FILE = DATA_DIR / "poc_test_inquiries.csv"
OUTPUT_FILE = DATA_DIR / "rag_scores.jsonl"

#: 自動回答してよい問い合わせ（正例）。
POSITIVE_LABEL = "社内ドキュメント内容"
#: 話題は社内制度だがドキュメントに答えが無い＝最も紛らわしい負例。
HARD_NEGATIVE_LABEL = "社内ドキュメント未記載"

#: 検索時に取る候補数（分布を見るため本番の retrieval_top_k より多めに取る）。
MEASURE_TOP_K = 20
#: 走査するリランクスコアの閾値候補。cross-encoder の出力は 0〜1 に広く散らばるため、
#: コサイン類似度のときのような狭い帯（0.7〜0.95）ではなく全域を見る。
THRESHOLDS = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def nfc(text: str) -> str:
    """macOS のファイル名は NFD、CSV は NFC なので必ず揃えてから比較する。"""

    return unicodedata.normalize("NFC", text).strip()


def expected_sources(row: dict[str, str]) -> set[str]:
    """正解の「参照ドキュメント」列を PDF ファイル名の集合にする。"""

    raw = row.get("参照ドキュメント", "") or ""
    return {nfc(part) for part in raw.split(";") if part.strip()}


def to_pdf_name(source: str) -> str:
    """チャンクの source（``*.md``）を正解列の表記（``*.pdf``）に合わせる。"""

    return nfc(source[: -len(".md")] + ".pdf" if source.endswith(".md") else source)


def quantiles(values: list[float]) -> str:
    if not values:
        return "（データなし）"
    ordered = sorted(values)
    if len(ordered) < 2:
        return f"min={ordered[0]:.3f} median={ordered[0]:.3f} max={ordered[0]:.3f}"
    q1, _, q3 = statistics.quantiles(ordered, n=4)
    return (
        f"min={ordered[0]:.3f} 25%={q1:.3f} median={statistics.median(ordered):.3f} "
        f"75%={q3:.3f} max={ordered[-1]:.3f}"
    )


def main() -> int:
    settings = Settings.from_env()
    store = DocumentStore(settings)
    reranker = Reranker(settings)
    print(
        f"社内ドキュメント: {store.size} チャンク\n"
        f"1 段目（bi-encoder） : {settings.embedding_model}\n"
        f"2 段目（cross-encoder）: {settings.reranker_model}\n"
    )

    with open(INQUIRY_FILE, encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    records: list[dict[str, object]] = []
    for index, row in enumerate(rows, 1):
        text = f"{row.get('subject', '')}\n{row.get('body', '')}".strip()
        candidates = reranker.rerank(text, store.search(text, MEASURE_TOP_K))
        expected = expected_sources(row)
        hit_rank = next(
            (i + 1 for i, c in enumerate(candidates) if to_pdf_name(c["source"]) in expected),
            None,
        )
        records.append(
            {
                "message_id": row.get("message_id", ""),
                "label": nfc(row.get("正解ラベル", "")),
                "expected_documents": sorted(expected),
                #: 閾値判定に使うのはリランクスコア。
                "top_score": candidates[0]["rerank_score"] if candidates else 0.0,
                #: 参考。コサイン類似度は問い合わせをまたいで比較できない。
                "top_cosine": max((c["score"] for c in candidates), default=0.0),
                "correct_document_rank": hit_rank,
                "candidates": [
                    {
                        "document_id": c["document_id"],
                        "source": c["source"],
                        "title": c["title"],
                        "score": c["score"],
                        "rerank_score": c["rerank_score"],
                    }
                    for c in candidates
                ],
            }
        )
        if index % 20 == 0:
            print(f"  {index}/{len(rows)} 件を処理", file=sys.stderr)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    # --- 1) 正解ラベル別の top1 スコア分布 ---
    labels = sorted({str(r["label"]) for r in records})
    print("■ 正解ラベル別 top1 リランクスコア分布（採否の判定に使う）")
    for label in labels:
        scores = [float(r["top_score"]) for r in records if r["label"] == label]
        print(f"  {label:<12} n={len(scores):<4} {quantiles(scores)}")
    print("\n■ 参考：同じ問い合わせの top1 コサイン類似度（問い合わせ間で比較不可）")
    for label in labels:
        scores = [float(r["top_cosine"]) for r in records if r["label"] == label]
        print(f"  {label:<12} n={len(scores):<4} {quantiles(scores)}")

    # --- 2) 正例について、正解ドキュメントが検索で取れているか ---
    positives = [r for r in records if r["label"] == POSITIVE_LABEL]
    with_answer = [r for r in positives if r["expected_documents"]]
    for k in (1, 3, 5, MEASURE_TOP_K):
        hits = sum(
            1
            for r in with_answer
            if r["correct_document_rank"] is not None and int(r["correct_document_rank"]) <= k
        )
        print(f"\n■ 検索再現率 top{k}: {hits}/{len(with_answer)}" if k == 1 else
              f"  検索再現率 top{k}: {hits}/{len(with_answer)}")
    missed = [r for r in with_answer if r["correct_document_rank"] is None]
    if missed:
        print(f"  ※ top{MEASURE_TOP_K} でも正解ドキュメントに到達しない: {len(missed)} 件")
        for r in missed:
            print(f"     {r['message_id']} 期待={r['expected_documents']}")

    # --- 3) 閾値ごとの再現率と誤検知率 ---
    # ハラスメント・車両事故は classify_priority で分岐するため search_documents に
    # 到達しない。閾値判定の良し悪しは「到達する負例」で測る。
    hard_negatives = [r for r in records if r["label"] == HARD_NEGATIVE_LABEL]
    reachable_negatives = [
        r
        for r in records
        if r["label"] in ("ベンダー対応", "情報管理室対応", "業務に無関係", HARD_NEGATIVE_LABEL)
    ]
    print(
        f"\n■ リランクスコアの閾値ごとの判定"
        f"（正例={len(positives)} / RAG に到達する負例={len(reachable_negatives)}"
        f"、うち最難関の「未記載」={len(hard_negatives)}）"
    )
    print(f"  {'閾値':<9}{'正例を拾える':<15}{'負例を誤検知':<15}{'うち未記載':<13}平均採用チャンク数")
    for threshold in THRESHOLDS:
        recall = sum(1 for r in positives if float(r["top_score"]) >= threshold)
        fp = sum(1 for r in reachable_negatives if float(r["top_score"]) >= threshold)
        hard_fp = sum(1 for r in hard_negatives if float(r["top_score"]) >= threshold)
        selected = [
            sum(1 for c in r["candidates"] if c["rerank_score"] >= threshold)  # type: ignore[union-attr]
            for r in positives
        ]
        mean_selected = statistics.mean(selected) if selected else 0.0
        print(
            f"  {threshold:<9.3f}{f'{recall}/{len(positives)}':<15}"
            f"{f'{fp}/{len(reachable_negatives)}':<15}"
            f"{f'{hard_fp}/{len(hard_negatives)}':<13}{mean_selected:.1f}"
        )

    print(f"\n詳細を保存しました: {OUTPUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
