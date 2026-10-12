#!/usr/bin/env python3
"""PoC test: Run inquiry bot against test data."""

import argparse
import csv
import json
import unicodedata
from collections import Counter
from pathlib import Path
from dataclasses import dataclass, asdict, field
from datetime import datetime

from src.inquiry_bot.graph import build_app
from src.inquiry_bot.config import Settings
from src.inquiry_bot.rag import DocumentStore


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
    #: 参照ドキュメントが正解と一致したか。正解・参照のどちらかが空なら None。
    document_match: bool | None = None
    #: リランク後の最高スコア。閾値の調整材料。
    top_score: float = 0.0
    #: judge_document の判定（question / request）。呼ばれなければ空文字。
    inquiry_type: str = ""
    #: judge_document が自動回答可とみなしたか。呼ばれなければ None。
    judged_found: bool | None = None
    #: 自動回答したか、しなかった場合はどの段階で見送ったか。
    #: answered / rerank / judge / not_reached
    stopped_at: str = ""
    #: 入力 CSV の「担当部署」列。社内ドキュメント未記載の案件のみ値が入る。
    expected_department: str = ""
    #: route_department ノードが決めた部署。
    system_department: str = ""
    #: 部署の振り分けが正解と一致したか。どちらかが空なら None。
    department_match: bool | None = None
    #: 問い合わせ者へ返した文面。自動回答の内容を目視確認するために残す。
    reply: str = ""


#: システムの category と、テストデータの「正解ラベル」の対応。
#: 適合率（そう判定した件のうち正しかった割合）の計算に使う。
CATEGORY_TO_LABEL = {
    'harassment': 'ハラスメント',
    'vehicle_accident': '車両事故',
    'internal_document': '社内ドキュメント内容',
    'it_vendor_handoff': 'ベンダー対応',
    'it_internal_handoff': '情報管理室対応',
    'department_routing': '社内ドキュメント未記載',
    'out_of_scope': '業務に無関係',
}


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


def decision_output(output: dict, node: str) -> dict:
    """指定ノードの判断ログを取り出す。無ければ空 dict。"""

    for decision in output.get("decisions", []):
        if decision.get("node") == node:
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
        # 正解の担当部署（社内ドキュメント未記載の案件のみ指定がある）
        expected_department = nfc(row.get('担当部署', ''))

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
            # ハラスメント OK / 車両事故 OK / 社内ドキュメント内容 OK / ベンダー対応 OK / 情報管理室対応 OK / 社内ドキュメント未記載 OK / 業務に無関係 OK
            match = (
                (expected_label == 'ハラスメント' and category == 'harassment') or
                (expected_label == '車両事故' and category == 'vehicle_accident') or
                (expected_label == '社内ドキュメント内容' and category == 'internal_document') or
                (expected_label == 'ベンダー対応' and category == 'it_vendor_handoff') or
                (expected_label == '情報管理室対応' and category == 'it_internal_handoff') or  
                (expected_label == '社内ドキュメント未記載' and category == 'department_routing') or
                (expected_label == '業務に無関係' and category == 'out_of_scope')
            )

            # 自動回答判定の材料（リランクの最高スコアと、AI 判断の結果）
            rerank = decision_output(output, 'search_documents')
            judged = decision_output(output, 'judge_document')
            cited_ids = output.get('cited_document_ids', [])
            cited_docs = cited_sources(output)

            # 参照ドキュメントの正誤。正解が無い／自動回答していない場合は判定不能。
            if expected_documents and cited_docs:
                document_match = bool(set(cited_docs) & set(expected_documents))
            else:
                document_match = None

            # 自動回答したか、しなかった場合はどの段階で見送ったか
            if not rerank:
                # ハラスメント・車両事故は classify_priority で分岐し RAG を通らない
                stopped_at = 'not_reached'
            elif not rerank.get('found'):
                stopped_at = 'rerank'       # 閾値を超える候補が無かった
            elif not judged.get('found'):
                stopped_at = 'judge'        # 関連はするが自己解決できないと判断
            else:
                stopped_at = 'answered'     # 3 段すべて通過して自動回答した

            # 担当部署の振り分け（社内ドキュメント未記載の案件で評価する）
            system_department = output.get('department', '')
            if expected_department and system_department:
                department_match = nfc(system_department) == expected_department
            else:
                department_match = None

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
                cited_documents=cited_docs,
                document_match=document_match,
                top_score=float(rerank.get('top_score', 0.0)),
                inquiry_type=judged.get('inquiry_type', ''),
                judged_found=judged.get('found'),
                stopped_at=stopped_at,
                expected_department=expected_department,
                system_department=system_department,
                department_match=department_match,
                reply=output.get('reply', ''),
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
                reasoning=f"Exception: {str(e)}",
                expected_documents=expected_documents,
                expected_department=expected_department,
                stopped_at="error",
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

    # 分類ごとの再現率・適合率・F1
    #   再現率 = 正解が L の件のうち L と判定できた割合（取りこぼしの少なさ）
    #   適合率 = L と判定した件のうち本当に L だった割合（誤検知の少なさ）
    print(f"\n📊 分類ごとの再現率・適合率:")
    print(f"  {'正解ラベル':<14}{'再現率':<14}{'適合率':<14}F1")
    labels = [lab for lab in CATEGORY_TO_LABEL.values() if any(r.expected_label == lab for r in results)]
    for label in labels:
        actual = [r for r in results if r.expected_label == label]
        predicted = [r for r in results if CATEGORY_TO_LABEL.get(r.system_category) == label]
        tp = sum(1 for r in actual if r.match)
        recall = tp / len(actual) if actual else 0.0
        precision = tp / len(predicted) if predicted else 0.0
        f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
        print(
            f"  {label:<14}{f'{tp}/{len(actual)} ({recall*100:.0f}%)':<14}"
            f"{f'{tp}/{len(predicted)} ({precision*100:.0f}%)':<14}{f1:.2f}"
        )

    # 混同行列（どの分類へ誤って流れたか）
    print(f"\n🔀 誤分類の流れ先:")
    for label in labels:
        wrong = [r for r in results if r.expected_label == label and not r.match]
        if not wrong:
            continue
        dest = Counter(r.system_category for r in wrong)
        detail = ' / '.join(f'{k} {v}件' for k, v in dest.most_common())
        print(f"  {label:<14} → {detail}")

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

    # 参照ドキュメントの正誤（自動回答した件のうち、正解ドキュメントを引けた割合）
    judged_docs = [r for r in results if r.document_match is not None]
    if judged_docs:
        hit = sum(1 for r in judged_docs if r.document_match)
        print(f"\n📄 参照ドキュメント一致: {hit}/{len(judged_docs)} 件（自動回答した件のうち）")
        for r in judged_docs:
            if not r.document_match:
                print(f"     ✗ {r.message_id} 期待={r.expected_documents} / 参照={r.cited_documents}")

    # 担当部署の振り分け精度（社内ドキュメント未記載の案件で評価する）
    dept = [r for r in results if r.department_match is not None]
    if dept:
        hit = sum(1 for r in dept if r.department_match)
        print(f"\n🏢 担当部署の振り分け: {hit}/{len(dept)} 件")
        for r in dept:
            if not r.department_match:
                print(f"     ✗ {r.message_id} 正解={r.expected_department} / 振り分け={r.system_department}")
    unrouted = [
        r for r in results if r.expected_department and not r.system_department
    ]
    if unrouted:
        print(f"  ※ 正解部署の指定があるが振り分けに至らなかった: {len(unrouted)} 件")
        for r in unrouted:
            print(f"     - {r.message_id} 正解={r.expected_department} / 分類={r.system_category}")

    # 自動回答したか、見送った場合はどの段階か
    print(f"\n🔎 自動回答の内訳:")
    stages = [
        ('answered', '自動回答した'),
        ('rerank', '見送り：リランクの閾値未満'),
        ('judge', '見送り：AI 判断（依頼・自己解決不可）'),
        ('not_reached', 'RAG に到達せず（ハラスメント・車両事故）'),
        ('error', 'エラー'),
    ]
    for stage, desc in stages:
        rows_ = [r for r in results if r.stopped_at == stage]
        if rows_ or stage != 'error':
            print(f"  {desc:<38} {len(rows_):3d} 件")
    req = [r for r in results if r.inquiry_type == 'request']
    print(f"  （うち作業依頼と判定）                     {len(req):3d} 件")

    # Save results
    results_file = Path("data/poc_results.jsonl")
    with open(results_file, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(asdict(result), ensure_ascii=False) + '\n')

    # 目視確認用の CSV（Numbers / Excel で開ける）
    csv_file = Path("data/poc_results.csv")
    with open(csv_file, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'message_id', '正解ラベル', 'システム分類', '分類一致',
            '正解部署', 'システム振り分け部署', '部署一致',
            '期待ドキュメント', '参照ドキュメント', 'ドキュメント一致',
            '問い合わせ種別', 'AI判断', '自動回答/見送り段階', 'リランクスコア',
            '問い合わせ冒頭', '回答文',
        ])
        for r in results:
            writer.writerow([
                r.message_id, r.expected_label, r.system_category,
                '○' if r.match else '✗',
                r.expected_department, r.system_department,
                '' if r.department_match is None else ('○' if r.department_match else '✗'),
                '; '.join(r.expected_documents), '; '.join(r.cited_documents),
                '' if r.document_match is None else ('○' if r.document_match else '✗'),
                r.inquiry_type,
                '' if r.judged_found is None else ('回答可' if r.judged_found else '回答不可'),
                r.stopped_at, f'{r.top_score:.3f}',
                r.inquiry_text.replace('\n', ' ')[:60],
                # Numbers / Excel のセル内改行を避けるため 1 行にまとめる
                # （改行を保ったままの全文は poc_results.jsonl 側にある）。
                r.reply.replace('\n', ' '),
            ])
    print(f"  目視確認用 CSV: {csv_file}")

    print(f"  Results saved: {results_file}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PoC test: Run inquiry bot or vectorize documents.")
    parser.add_argument(
        "--vectorize-only",
        action="store_true",
        help="ベクトル化のみ実行して終了（PoC推論は実行しない）"
    )
    args = parser.parse_args()

    # ドキュメントのベクトル化のみ
    if args.vectorize_only:
        settings = Settings.from_env()
        store = DocumentStore(settings)
        print(f"✓ ベクトル化完了: {store.size} チャンク")
    else:
    # 問い合わせPoCデータへの対応推論
        run_poc()
