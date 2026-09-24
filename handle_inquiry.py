"""仮称）問い合わせ自動対応システム — 実行用 CLI。

使い方:
    python handle_inquiry.py --text "有給の申請期限を教えてください"
    python handle_inquiry.py --sample            # サンプル問い合わせを一括処理
    python handle_inquiry.py --sample --json     # 結果を JSONL で出力
    python handle_inquiry.py --graph             # フロー図を Mermaid で出力

Claude API の認証情報は ``.env`` の ``ANTHROPIC_API_KEY`` から読み込む
（``.env.example`` を参照）。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from inquiry_bot.config import SAMPLE_INQUIRY_FILE, MissingAPIKeyError, Settings  # noqa: E402
from inquiry_bot.graph import InquiryApp  # noqa: E402

#: 状態の category を日本語の分類名にする。
CATEGORY_LABELS = {
    "harassment": "1) ハラスメント",
    "vehicle_accident": "2) 車両事故",
    "internal_document": "3) 社内ドキュメント",
    "it": "4) IT 関係",
    "department_routing": "担当部署へ割り当て",
    "out_of_scope": "業務外（注意喚起）",
    "awaiting_details": "情報不足（人が確認）",
    "": "未分類（追加説明待ち）",
}
STATUS_LABELS = {
    "resolved_by_ai": "AI が対応完了",
    "handed_off_to_human": "人へ引き継ぎ",
    "awaiting_user": "問い合わせ者の返信待ち",
}


def load_samples(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def summarize(result: dict[str, Any]) -> dict[str, Any]:
    """最終状態から、レビューに必要な項目だけ取り出す。"""

    category = result.get("category", "")
    return {
        "inquiry_id": result.get("inquiry_id", ""),
        "inquirer": result.get("inquirer", ""),
        "inquiry_text": result.get("inquiry_text", ""),
        "category": category,
        "category_label": CATEGORY_LABELS.get(category, category),
        "it_route": result.get("it_route", ""),
        "department": result.get("department", ""),
        "cited_document_ids": result.get("cited_document_ids", []),
        "status": result.get("status", ""),
        "reply": result.get("reply", ""),
        "handoff": result.get("handoff", ""),
        "notifications": result.get("notifications", []),
        "decisions": result.get("decisions", []),
        "trace": result.get("trace", []),
    }


def print_result(summary: dict[str, Any], verbose: bool = False) -> None:
    print("=" * 78)
    header = f"[{summary['inquiry_id']}] {summary['inquirer']}" if summary["inquiry_id"] else "[単発実行]"
    print(header)
    print(f"問い合わせ: {summary['inquiry_text']}")
    print("-" * 78)

    classification = summary["category_label"]
    if summary["it_route"]:
        classification += "（ベンダー対応）" if summary["it_route"] == "vendor" else "（社内対応）"
    if summary["department"]:
        classification += f" → {summary['department']}"
    print(f"分類  : {classification}")
    print(f"状態  : {STATUS_LABELS.get(summary['status'], summary['status'])}")
    if summary["cited_document_ids"]:
        print(f"参照  : {', '.join(summary['cited_document_ids'])}")
    if summary["reply"]:
        print("返信  :")
        for line in summary["reply"].splitlines():
            print(f"        {line}")
    if summary["handoff"]:
        print(f"人対応: {summary['handoff']}")
    for notification in summary["notifications"]:
        print(f"通知  : → {notification['to']} / {notification['subject']}")

    if verbose:
        print("-" * 78)
        print("AI 判断:")
        for decision in summary["decisions"]:
            mark = "★" if decision["poc_target"] else "  "
            print(f"  {mark} {decision['plan_id']:4} {decision['node']}: {json.dumps(decision['output'], ensure_ascii=False)}")
        print("経路  : " + " → ".join(summary["trace"]))


def print_batch_summary(summaries: list[dict[str, Any]], samples: list[dict[str, Any]]) -> None:
    print("=" * 78)
    print(f"処理件数: {len(summaries)} 件")
    counts = Counter(s["category_label"] for s in summaries)
    for label, count in counts.most_common():
        print(f"  {label}: {count} 件")

    # 正解ラベルが付いているサンプルのみ、分類の一致率を出す（PoC の D-② に対応）。
    labeled = [(s, row.get("expected_category")) for s, row in zip(summaries, samples) if row.get("expected_category")]
    if labeled:
        correct = sum(1 for s, expected in labeled if s["category"] == expected)
        print(f"分類一致: {correct}/{len(labeled)} 件（{correct / len(labeled) * 100:.1f}%）")
        for s, expected in labeled:
            if s["category"] != expected:
                print(f"  不一致 [{s['inquiry_id']}] 期待={expected} / 実際={s['category']}")


def run(args: argparse.Namespace) -> int:
    overrides: dict[str, object] = {}
    if args.model:
        overrides["model"] = args.model
    if args.effort:
        overrides["effort"] = args.effort
    try:
        settings = Settings.from_env(**overrides)
    except MissingAPIKeyError as error:
        print(f"エラー: {error}", file=sys.stderr)
        return 1

    """
    ノード・エッジの定義
    """
    app = InquiryApp(settings)

    if args.graph:
        print(app.mermaid())
        return 0

    print(
        f"# モデル: {settings.model} (effort={settings.effort})"
        f" / 埋め込み: {settings.embedding_model}"
        f" / 社内ドキュメント: {app.store.size} チャンク",
        file=sys.stderr,
    )

    if args.text:
        samples = [{"text": args.text, "inquiry_id": "", "inquirer": "単発入力"}]
    else:
        samples = load_samples(SAMPLE_INQUIRY_FILE, args.limit)

    summaries: list[dict[str, Any]] = []
    for row in samples:
        result = app.run(
            text=row["text"],
            inquirer=row.get("inquirer", "社員A"),
            inquiry_id=row.get("inquiry_id") or None,
            followups=row.get("followups"),
        )
        summary = summarize(result)
        summaries.append(summary)
        if args.json:
            print(json.dumps(summary, ensure_ascii=False))
        else:
            print_result(summary, verbose=args.verbose)

    if not args.json and len(summaries) > 1:
        print_batch_summary(summaries, samples)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="仮称）問い合わせ自動対応システム（PoC モック）")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="単発の問い合わせ本文")
    source.add_argument("--sample", action="store_true", help="data/sample_inquiries.jsonl を一括処理（既定）")
    parser.add_argument("--model", help=".env の ANTHROPIC_MODEL を上書きする")
    parser.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], help=".env の ANTHROPIC_EFFORT を上書きする")
    parser.add_argument("--json", action="store_true", help="結果を JSONL で出力する")
    parser.add_argument("--verbose", action="store_true", help="AI 判断の内訳と経路を表示する")
    parser.add_argument("--limit", type=int, help="処理する件数の上限")
    parser.add_argument("--graph", action="store_true", help="フロー図を Mermaid 記法で出力して終了する")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
