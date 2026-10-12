#!/usr/bin/env python3
"""社内ドキュメント PDF を RAG 用の Markdown に変換する。

``data/documents/*.pdf`` を読み、``data/documents_md/*.md`` を出力する。
出力した Markdown は ``rag.py`` の ``load_documents()`` が ``##`` 見出し単位で
チャンクに分割するため、条・Q・セクションの見出しを ``## `` に正規化しておく。

PDF 1 本 = Markdown 1 本。ファイル名は拡張子だけを差し替えるので、チャンクの
``source`` メタデータからテスト用データの ``参照ドキュメント`` 列へ戻せる。

    python scripts/pdf_to_markdown.py
"""

from __future__ import annotations

import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pypdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inquiry_bot.config import DOCUMENT_DIR, DOCUMENT_PDF_DIR  # noqa: E402

#: ページの端（先頭・末尾）で繰り返されるヘッダ／フッタとみなす行数。
EDGE_LINES = 3
#: 見出しとして扱う行のパターン。(正規表現, 見出しテキストの組み立て) の順で判定する。
#: 条文は「第 N 条（見出し）」と「【第 N 条 見出し】」の 2 系統がある（前者は 01/05/08 等、
#: 後者は 04）。FAQ は「Q1-1. 質問」、資料系は「■」「◆」、手順書は「【STEP N】」
#: 「【手順 N-N】」「【カテゴリ N】」。
#:
#: 角括弧は本文中の強調にも使われるため（「【重要】…」「【対応範囲】…」「【手順】…」）、
#: 見出しにするラベルはホワイトリストで限定する。ここを緩めると本文が分断される。
HEADING_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^第\s*(\d+)\s*条\s*[（(]?\s*([^）)]*)\s*[）)]?\s*$"), "article"),
    (re.compile(r"^【\s*第\s*(\d+)\s*条\s*([^】]*?)\s*】\s*$"), "article"),
    (re.compile(r"^(Q\s*\d+\s*[-‐−]\s*\d+)\s*[.．]\s*(.+)$"), "faq"),
    (re.compile(r"^[■◆]\s*(.+)$"), "section"),
    (
        re.compile(
            r"^【\s*(STEP\s*\d+|カテゴリ\s*\d+[^】]*|手順\s*\d+\s*[-‐−]\s*\d+|改訂履歴)\s*】\s*(.*)$"
        ),
        "bracket",
    ),
]
#: 章の見出し（単独ではチャンクにせず、直後の条見出しに文脈として付ける）。
CHAPTER_RE = re.compile(r"^第\s*(\d+)\s*章\s*(.*)$")
#: 目次の開始行。
TOC_RE = re.compile(r"^目\s*次$")
#: 目次に並ぶ見出し行（「第 N 章 …」または「第 N 条 …」）。
TOC_ENTRY_RE = re.compile(r"^第\s*(\d+)\s*(章|条)\s*(.*)$")
#: 装飾用の罫線だけの行。
RULE_RE = re.compile(r"^[━─―—\-=＿_]{3,}$")


def normalize(text: str) -> str:
    """NFC 正規化し、全角スペースと連続空白をつぶす。"""

    text = unicodedata.normalize("NFC", text)
    text = text.replace("　", " ").replace("\xa0", " ")
    return re.sub(r"[ \t]+", " ", text).strip()


def extract_pages(path: Path) -> list[list[str]]:
    """PDF をページごとの行リストとして読み出す。"""
    # PDFファイルの読み込み 
    reader = pypdf.PdfReader(path)
    pages: list[list[str]] = []
    # ページループ
    for page in reader.pages:
        # 各ページのテキストの抽出
        raw = page.extract_text() or ""
        # テキストを行ごとに分割
        lines = [normalize(line) for line in raw.splitlines()]
        # 空行と装飾罫線（---など）を除外
        pages.append([line for line in lines if line and not RULE_RE.match(line)])
    return pages


def is_heading(line: str) -> bool:
    return bool(CHAPTER_RE.match(line)) or any(p.match(line) for p, _ in HEADING_PATTERNS)


def drop_running_headers(pages: list[list[str]]) -> list[str]:
    """全ページの端で繰り返されるヘッダ／フッタを落として 1 本の行列にする。

    「株式会社グランド・フーズ 社内規程 【社外秘】」「― Confidential ―」のような
    行は全ページに載る。残すと全ドキュメントに共通する文字列が埋め込みベクトルを
    互いに引き寄せ、類似度スコアを歪めるため除去する。

    見出し行は、たまたま端に現れても落とさない（章見出しは目次と本文の 2 箇所に
    出るため、単純な頻度判定では消えてしまう）。
    """

    edge_counts: Counter[str] = Counter()
    for page in pages:
        edge = set(page[:EDGE_LINES]) | set(page[-EDGE_LINES:])
        edge_counts.update(edge)

    repeated = {
        line
        for line, count in edge_counts.items()
        if count >= 2 and len(line) <= 60 and not is_heading(line)
    }

    merged: list[str] = []
    for page in pages:
        for index, line in enumerate(page):
            at_edge = index < EDGE_LINES or index >= len(page) - EDGE_LINES
            if at_edge and line in repeated:
                continue
            merged.append(line)
    return merged


def drop_table_of_contents(lines: list[str]) -> list[str]:
    """目次（「目 次」＋章または条の一覧）を落とす。

    目次を残すと、見出しだけで本文の無いチャンクが大量にできて検索のノイズになる。

    目次の見出し番号は 1, 2, 3, ... と増えていく。本文に入ると番号が 1 に戻るので、
    番号が増えなくなった時点を目次の終わりとみなす。章立ての文書（01）と条だけの
    文書（02）があるため、章・条それぞれで番号を追う。
    """

    try:
        start = next(i for i, line in enumerate(lines) if TOC_RE.match(line))
    except StopIteration:
        return lines

    index = start + 1
    last: dict[str, int] = {"章": 0, "条": 0}
    while index < len(lines):
        line = lines[index]
        match = TOC_ENTRY_RE.match(line)
        if match:
            number, kind = int(match.group(1)), match.group(2)
            if number <= last[kind]:
                break  # 番号が戻った＝本文が始まった
            last[kind] = number
        elif line not in ("附則", "附 則"):
            break
        index += 1
    return lines[:start] + lines[index:]


def drop_empty_sections(markdown: str) -> str:
    """本文を持たない見出しを落とす。

    目次の取りこぼしや、直下に小見出しが続くだけの章見出しが空チャンクになるのを防ぐ。
    """

    parts = re.split(r"^(## .+)$", markdown, flags=re.MULTILINE)
    out = [parts[0]]
    for heading, body in zip(parts[1::2], parts[2::2]):
        if body.strip():
            out.append(f"{heading}\n{body.lstrip(chr(10))}")
    return "".join(out)


def build_heading(line: str, chapter: str) -> str | None:
    """見出し行を ``## `` 付きの見出しテキストに変換する（見出しでなければ None）。"""

    for pattern, kind in HEADING_PATTERNS:
        match = pattern.match(line)
        if not match:
            continue
        if kind == "article":
            number, name = match.group(1), match.group(2).strip()
            heading = f"第{number}条 {name}".strip()
            # 章名を付けて、どの文脈の条文かを埋め込みテキストに残す。
            return f"{heading}（{chapter}）" if chapter else heading
        if kind == "faq":
            label = re.sub(r"\s+", "", match.group(1)).replace("‐", "-").replace("−", "-")
            return f"{label} {match.group(2).strip()}"
        if kind == "section":
            return match.group(1).strip()
        if kind == "bracket":
            label = re.sub(r"\s+", " ", match.group(1)).strip()
            rest = match.group(2).strip()
            return f"{label} {rest}".strip()
    return None


def has_article_headings(lines: list[str]) -> bool:
    """条文（第 N 条）の見出しを持つ文書か。"""

    return any(
        pattern.match(line)
        for line in lines
        for pattern, kind in HEADING_PATTERNS
        if kind == "article"
    )


def to_markdown(title: str, lines: list[str]) -> str:
    """見出しを ``## `` に正規化した Markdown を組み立てる。"""

    # 条文を持つ規程では、章は条見出しに付ける文脈として扱う（章だけで 1 チャンクに
    # すると粒度が粗くなる）。条を持たず章が最小単位の文書（14 のマニュアル等）では、
    # 章そのものを見出しにしないと本文が見出しなしの塊になってしまう。
    chapter_is_context = has_article_headings(lines)

    out: list[str] = [f"# {title}", ""]
    chapter = ""
    for line in lines:
        chapter_match = CHAPTER_RE.match(line)
        if chapter_match:
            chapter = f"第{chapter_match.group(1)}章 {chapter_match.group(2).strip()}".strip()
            if chapter_is_context:
                continue
            out.extend(["", f"## {chapter}", ""])
            continue
        heading = build_heading(line, chapter)
        if heading:
            out.extend(["", f"## {heading}", ""])
        else:
            out.append(line)

    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def split_long_sections(markdown: str, limit: int = 1200) -> str:
    """見出しが取れず 1 チャンクが長すぎる場合に、機械的に分割する。

    見出しの取りこぼしで巨大なチャンクができると、類似度が薄まって閾値判定が
    効かなくなるため、保険として文字数で割る。
    """

    # 「見出し＋本文」のセットに分割
    blocks = re.split(r"^(## .+)$", markdown, flags=re.MULTILINE)
    out: list[str] = []
    pending_heading = ""

    # ブロックループ
    for block in blocks:
        # 見出しがあれば、見出しを保存し、本文をappendし、次のブロックへ
        if block.startswith("## "):
            pending_heading = block
            out.append(block)
            continue
        # 追加した本文が、文字数制限以下であれば、本文をapendし、次のブロックへ
        if len(block) <= limit:
            out.append(block)
            continue
        # 文字数制限を超過した際の処理
        # 段落で分割
        paragraphs = [p for p in block.split("\n") if p.strip()]
        chunks: list[list[str]] = [[]]
        size = 0
        # 段落ループ
        for paragraph in paragraphs:
            # チャンク長さが、長さ制限を超える場合に、新しいチャンクを用意する
            if size + len(paragraph) > limit and chunks[-1]:
                chunks.append([])
                size = 0
            # 最後のチャンクに該当段落を追加する 
            chunks[-1].append(paragraph)
            size += len(paragraph)
        # チャンクに見出しをつける
        base = pending_heading[3:].strip() if pending_heading else "本文"
        parts = ["\n" + "\n".join(chunks[0]) + "\n"]
        for number, chunk in enumerate(chunks[1:], start=2):
            parts.append(f"\n## {base}（続き {number}）\n\n" + "\n".join(chunk) + "\n")
        out.append("".join(parts))
    # 先頭の空行は残さない（load_documents() が 1 行目をタイトルとして読むため）。
    return "".join(out).lstrip("\n")


def convert(pdf_path: Path, out_dir: Path) -> tuple[Path, int]:
    # タイトルの抽出
    title = re.sub(r"^\d+[_\s]*", "", pdf_path.stem)
    # PDFでテキストデータをページ・行ごとのリスト形式に変換
    pages = extract_pages(pdf_path)
    # ヘッダー・フッターの除外　→ 目次の除外
    lines = drop_table_of_contents(drop_running_headers(pages))
    # 見出しをmd形式（#）に変換　→ 本文なしの見出しの除外　→ 本文をチャンクごとに分割(1200文字いない)
    markdown = split_long_sections(drop_empty_sections(to_markdown(title, lines)))

    out_path = out_dir / f"{pdf_path.stem}.md"
    out_path.write_text(markdown, encoding="utf-8")
    return out_path, markdown.count("\n## ")


def main() -> int:
    pdf_dir, out_dir = DOCUMENT_PDF_DIR, DOCUMENT_DIR
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        print(f"PDF が見つかりません: {pdf_dir}", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for pdf_path in pdfs:
        out_path, sections = convert(pdf_path, out_dir)
        total += sections
        print(f"{pdf_path.name} → {out_path.name}（{sections} セクション）")
    print(f"\n{len(pdfs)} ファイル / 計 {total} セクションを {out_dir} に出力しました。")
    print("※ 出力された Markdown の中身を目視で確認してください。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
