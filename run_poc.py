#!/usr/bin/env python3
"""PoC test: Run inquiry bot against test data."""

import csv
import json
import unicodedata
from pathlib import Path
from dataclasses import dataclass, asdict, field
from datetime import datetime

from src.inquiry_bot.graph import build_app
from src.inquiry_bot.config import Settings


@dataclass
class PoCResult:
    """Single PoC test result."""
    message_id: str
    inquirer: str
    inquiry_text: str
    expected_label: str
    system_category: str
    system_status: str
    match: bool
    reasoning: str
    #: 正解の「参照ドキュメント」列（PDF 名）。
    expected_documents: list[str] = field(default_factory=list)
    #: 自動回答の根拠に使ったチャンク ID。
    cited_document_ids: list[str] = field(default_factory=list)
    #: 上記の元ファイル名（PDF 名に揃えたもの）。正解との突き合わせ用。
    cited_documents: list[str] = field(default_factory=list)
    #: RAG 候補の最高スコア。閾値の調整材料。
    top_score: float = 0.0


def nfc(text: str) -> str:
    """macOS のファイル名は NFD、CSV は NFC なので揃えてから比較する。"""

    return unicodedata.normalize("NFC", text).strip()


def cited_sources(output: dict) -> list[str]:
    """根拠チャンクの ID から、元の PDF ファイル名を引き当てる。"""

    by_id = {c["document_id"]: c for c in output.get("retrieved", [])}
    names = []
    for document_id in output.get("cited_document_ids", []):
        source = (by_id.get(document_id) or {}).get("source", "")
        if source.endswith(".md"):
            source = source[: -len(".md")] + ".pdf"
        if source and source not in names:
            names.append(nfc(source))
    return names


def search_decision(output: dict) -> dict:
    """search_documents ノードの判断ログを取り出す。"""

    for decision in output.get("decisions", []):
        if decision.get("node") == "search_documents":
            return decision.get("output", {})
    return {}


def run_poc(csv_path: str = "data/poc_test_inquiries.csv") -> list[PoCResult]:
    """Run PoC against test data."""

    """
    .envの読み込み
    """
    settings = Settings.from_env()
    # TODO　.envの内容を標準出力

    """
    LangGraphのグラフ定義
    """
    app = build_app(settings)
    # TODO　グラフ構造を標準出力

    """
    CSVファイルの読み込み
    """
    results = []
    csv_file = Path(csv_path)
    if not csv_file.exists():
        print(f"❌ Test data not found: {csv_path}")
        return results
    print(f"📊 PoC Test: Reading {csv_file}")
    print(f"App: No sufficiency/clarification loop\n")

    with open(csv_file, encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"Found {len(rows)} test cases\n")
    print("Running inquiry bot...")
    print("-" * 80)

    """
    問い合わせデータのループ
    """
    for i, row in enumerate(rows, 1):
        # メッセージID
        message_id = row.get('message_id', f'TEST-{i:04d}')
        # 問い合わせ者の氏名
        inquirer = row.get('sender_name', '社員')
        # 件名
        subject = row.get('subject', '')
        # 本文
        body = row.get('body', '')
        # 分類の正解ラベル
        expected_label = nfc(row.get('正解ラベル', ''))
        # 正解の参照ドキュメント（複数ある場合は ; 区切り）
        expected_documents = [
            nfc(p) for p in (row.get('参照ドキュメント', '') or '').split(';') if p.strip()
        ]

        # 件名＋本文
        inquiry_text = f"{subject}\n{body}".strip()

        try:
            # LangGraphのフローにテキストを渡す (グラフの詳細を確認する)
            output = app.run(
                text=inquiry_text,
                inquirer=inquirer,
                inquiry_id=message_id,
            )

            ### ここまでレビュー完了（2026/09/23 15:57 ）
        
            # カテゴリーの分類
            category = output.get('category', 'unknown')
            # ステータスの分類
            status = output.get('status', 'in_progress')

            # Simple matching: compare extracted category with expected label
            # boolian type
            # TODO 分類分けをより厳密に行う必要がある。（ベンダー対応/情報管理室対応/など）
            match = (
                (expected_label == 'ハラスメント' and category == 'harassment') or
                (expected_label == '車両事故' and category == 'vehicle_accident') or
                (expected_label == '社内ドキュメント内容' and category == 'internal_document') or
                (expected_label == 'IT関連' and category == 'it') or
                (expected_label == '業務' and category in ['it', 'department_routing']) or
                (expected_label == 'その他' and category == 'out_of_scope')
            )

            # 閾値判定の材料（RAG の最高スコアと、根拠に採用したドキュメント）
            decision = search_decision(output)
            cited_ids = output.get('cited_document_ids', [])

            # 結果の整理・収録
            result = PoCResult(
                message_id=message_id,
                inquirer=inquirer,
                inquiry_text=inquiry_text[:100],
                expected_label=expected_label,
                system_category=category,
                system_status=status,
                match=match,
                reasoning=f"Expected: {expected_label}, Got: {category}",
                expected_documents=expected_documents,
                cited_document_ids=cited_ids,
                cited_documents=cited_sources(output),
                top_score=float(decision.get('top_score', 0.0)),
            )
            results.append(result)

            # Progress indicator
            symbol = "✓" if match else "✗"
            print(f"{i:3d}. {symbol} {message_id} → {category}")

        except Exception as e:
            print(f"{i:3d}. ❌ {message_id} (Error: {str(e)[:50]})")
            results.append(PoCResult(
                message_id=message_id,
                inquirer=inquirer,
                inquiry_text=inquiry_text[:100],
                expected_label=expected_label,
                system_category="error",
                system_status="error",
                match=False,
                reasoning=f"Exception: {str(e)}"
            ))

    print("-" * 80)

    # Summary
    total = len(results)
    matched = sum(1 for r in results if r.match)
    accuracy = (matched / total * 100) if total > 0 else 0

    print(f"\n📈 Summary:")
    print(f"  Total cases: {total}")
    print(f"  Matched: {matched}")
    print(f"  Accuracy: {accuracy:.1f}%")

    # 正解ラベル別の内訳
    print(f"\n📊 正解ラベル別:")
    for label in sorted({r.expected_label for r in results}):
        rows_ = [r for r in results if r.expected_label == label]
        ok = sum(1 for r in rows_ if r.match)
        print(f"  {label:<12} {ok:3d}/{len(rows_):<3d}")

    # 誤自動回答（社内ドキュメントに答えが無いのに自動回答してしまった件数）。
    # 問い合わせ者に誤った案内を返すため、PoC で最も重視する指標。
    wrong = [
        r for r in results
        if r.expected_label != '社内ドキュメント内容' and r.system_category == 'internal_document'
    ]
    print(f"\n⚠️  誤自動回答: {len(wrong)} 件 / 自動回答していない本来の件数 "
          f"{sum(1 for r in results if r.expected_label != '社内ドキュメント内容')} 件")
    for r in wrong[:10]:
        print(f"     [{r.expected_label}] {r.message_id} score={r.top_score:.3f} → {r.cited_documents}")

    # 参照ドキュメントの正誤（自動回答した正例のうち、正解ドキュメントを引けた割合）
    answered = [
        r for r in results
        if r.expected_label == '社内ドキュメント内容' and r.cited_documents and r.expected_documents
    ]
    if answered:
        hit = sum(1 for r in answered if set(r.cited_documents) & set(r.expected_documents))
        print(f"\n📄 根拠ドキュメント一致: {hit}/{len(answered)} 件（自動回答した正例のうち）")

    # Save results
    results_file = Path("data/poc_results.jsonl")
    with open(results_file, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(asdict(result), ensure_ascii=False) + '\n')

    print(f"  Results saved: {results_file}")

    return results


if __name__ == "__main__":
    run_poc()
