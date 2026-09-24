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
from inquiry_bot.rag import DocumentStore  # noqa: E402

INQUIRY_FILE = DATA_DIR / "poc_test_inquiries.csv"
OUTPUT_FILE = DATA_DIR / "rag_scores.jsonl"

#: 自動回答してよい問い合わせ（正例）。
POSITIVE_LABEL = "社内ドキュメント内容"
#: 話題は社内制度だがドキュメントに答えが無い＝最も紛らわしい負例。
HARD_NEGATIVE_LABEL = "社内ドキュメント未記載"

#: 検索時に取る候補数（分布を見るため本番の retrieval_top_k より多めに取る）。
MEASURE_TOP_K = 10
#: 走査する閾値の候補。
THRESHOLDS = [round(0.70 + 0.01 * i, 2) for i in range(26)]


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
    print(f"社内ドキュメント: {store.size} チャンク / 埋め込み: {settings.embedding_model}\n")

    with open(INQUIRY_FILE, encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    records: list[dict[str, object]] = []
    for row in rows:
        text = f"{row.get('subject', '')}\n{row.get('body', '')}".strip()
        candidates = store.search(text, MEASURE_TOP_K)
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
                "top_score": candidates[0]["score"] if candidates else 0.0,
                "correct_document_rank": hit_rank,
                "candidates": [
                    {
                        "document_id": c["document_id"],
                        "source": c["source"],
                        "title": c["title"],
                        "score": c["score"],
                    }
                    for c in candidates
                ],
            }
        )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    # --- 1) 正解ラベル別の top1 スコア分布 ---
    print("■ 正解ラベル別 top1 スコア分布")
    labels = sorted({str(r["label"]) for r in records})
    for label in labels:
        scores = [float(r["top_score"]) for r in records if r["label"] == label]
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
    hard_negatives = [r for r in records if r["label"] == HARD_NEGATIVE_LABEL]
    other_negatives = [
        r for r in records if r["label"] not in (POSITIVE_LABEL, HARD_NEGATIVE_LABEL)
    ]
    print(
        f"\n■ 閾値ごとの判定（正例={len(positives)} / 最難関の負例={len(hard_negatives)} "
        f"/ その他の負例={len(other_negatives)}）"
    )
    print("  閾値    正例を拾える   未記載を誤検知   その他を誤検知   平均採用チャンク数")
    for threshold in THRESHOLDS:
        recall = sum(1 for r in positives if float(r["top_score"]) >= threshold)
        hard_fp = sum(1 for r in hard_negatives if float(r["top_score"]) >= threshold)
        other_fp = sum(1 for r in other_negatives if float(r["top_score"]) >= threshold)
        selected = [
            sum(1 for c in r["candidates"] if c["score"] >= threshold)  # type: ignore[union-attr]
            for r in positives
        ]
        mean_selected = statistics.mean(selected) if selected else 0.0
        print(
            f"  {threshold:.2f}   {recall:3d}/{len(positives):<3d}      "
            f"{hard_fp:3d}/{len(hard_negatives):<3d}         "
            f"{other_fp:3d}/{len(other_negatives):<3d}         {mean_selected:.1f}"
        )

    print(f"\n詳細を保存しました: {OUTPUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
