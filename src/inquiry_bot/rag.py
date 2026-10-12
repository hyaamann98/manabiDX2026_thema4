"""社内ドキュメントの検索（ChromaDB + sentence-transformers）。

Markdown の社内ドキュメントを見出し単位のチャンクに分割し、多言語の
埋め込みモデルでベクトル化して ChromaDB に格納する。

検索は 2 段構えにしている。

1. ``DocumentStore``（bi-encoder）… 問い合わせと文書を別々にベクトル化し、
   コサイン類似度で候補を広く拾う。文書側は事前計算できるので高速。
   ただし「話題の近さ」しか測れず、スコアの絶対値は問い合わせをまたいで
   比較できない（無関係な文でも 0.75 程度は出る）。
2. ``Reranker``（cross-encoder）… 問い合わせと文書を連結して一体で読み、
   「この問いに答えているか」を採点する。事前計算はできないが、候補数件なら
   十分速い。スコアは問い合わせをまたいで比較できるので、閾値判定はこちらで行う。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from .config import Settings


class SentenceTransformerEmbedding(EmbeddingFunction):
    """sentence-transformers による埋め込み。

    e5 系のモデルは検索文に ``query: ``、被検索文に ``passage: `` を付けて
    学習されているため、モデル名に応じて接頭辞を付け分ける。ChromaDB が
    埋め込み関数を呼ぶのは検索時だけなので、``__call__`` は query 側を使い、
    登録時は ``encode_passages()`` の結果を明示的に渡す。
    """

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # 遅延 import

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        self._uses_e5_prefix = "e5" in model_name.lower()

    @staticmethod
    def name() -> str:
        return "sentence_transformers"

    def get_config(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "SentenceTransformerEmbedding":
        return SentenceTransformerEmbedding(**config)

    def _encode(self, texts: list[str], kind: str) -> Embeddings:
        prefix = f"{kind}: " if self._uses_e5_prefix else ""
        vectors = self._model.encode([prefix + t for t in texts], normalize_embeddings=True)
        return [v.tolist() for v in vectors]

    def encode_passages(self, texts: list[str]) -> Embeddings:
        """登録するドキュメント側の埋め込み。"""

        return self._encode(texts, "passage")

    def __call__(self, input: Documents) -> Embeddings:
        """検索クエリ側の埋め込み（ChromaDB から呼ばれる）。"""

        return self._encode(list(input), "query")


def embedding_text(chunk: dict[str, str]) -> str:
    """チャンクを埋め込む際のテキスト。見出しの文脈を先頭に付ける。"""

    return f"{chunk['title']}\n{chunk['text']}"


def load_documents(directory: Path) -> list[dict[str, str]]:
    """Markdown の社内ドキュメントを見出し（``##``）単位のチャンクに分割する。"""

    chunks: list[dict[str, str]] = []
    for path in sorted(directory.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        lines = raw.splitlines()
        title = lines[0].lstrip("# ").strip() if lines else path.stem
        body = "\n".join(lines[1:])
        sections = re.split(r"^## ", body, flags=re.MULTILINE)
        for index, section in enumerate(sections):
            text = section.strip()
            if not text:
                continue
            heading = text.splitlines()[0].strip() if index > 0 else "概要"
            chunks.append(
                {
                    "document_id": f"{path.stem}#{index}",
                    "title": f"{title} - {heading}",
                    "source": path.name,
                    "text": (f"## {text}" if index > 0 else text),
                }
            )
    return chunks


class DocumentStore:
    """社内ドキュメントのベクトル検索。"""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        # チャンクに分割
        chunks = load_documents(settings.document_dir)
        # 設定したEmbeddingモデルの定義
        self._embedding: EmbeddingFunction = SentenceTransformerEmbedding(settings.embedding_model)
        # ベクトルの保存先（定義されていない場合：メモリ上、されている場合、定義されているパス上）
        if settings.persist_dir is not None:
            client = chromadb.PersistentClient(path=str(settings.persist_dir))
        else:
            client = chromadb.EphemeralClient()
        # ベクトルデータの取得
        self._collection = client.get_or_create_collection(
            name=settings.collection_name,
            embedding_function=self._embedding,
            configuration={"hnsw": {"space": "cosine"}},
        )
        # ベクトルデータがない場合は、ベクトル化
        if self._collection.count() == 0:
            self._index(chunks)

    def _index(self, chunks: list[dict[str, str]]) -> None:
        if not chunks:
            return
        # 埋め込みには見出し付きのテキストを使い、保存するのは本文のみ。
        # （保存側に見出しを混ぜると、自動回答にタイトルが紛れ込む）
        self._collection.add(
            ids=[c["document_id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            embeddings=self._embedding.encode_passages([embedding_text(c) for c in chunks]),
            metadatas=[{"title": c["title"], "source": c["source"]} for c in chunks],
        )

    @property
    def size(self) -> int:
        # ChromaDBに入っているドキュメント数を返却
        return self._collection.count()

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """類似度の高い順に候補を返す。``score`` は 1 - cosine 距離。"""

        k = top_k or self._settings.retrieval_top_k

        # ドキュメントがなければ処理終了
        if self.size == 0:
            return []

        result = self._collection.query(
            query_texts=[query],
            n_results=min(k, self.size),
            include=["documents", "metadatas", "distances"],
        )
        candidates: list[dict[str, Any]] = []
        for doc_id, text, metadata, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            candidates.append(
                {
                    "document_id": doc_id,
                    "title": metadata.get("title", doc_id),
                    "source": metadata.get("source", ""),
                    "text": text,
                    "score": round(1.0 - float(distance), 4),
                }
            )
        return candidates


class Reranker:
    """cross-encoder で候補を採点し直す（二段構えの 2 段目）。

    ``DocumentStore.search()`` が返した候補を受け取り、``rerank_score`` を付けて
    降順に並べ替える。採否の判定はこのスコアに対して行う。
    """

    def __init__(self, settings: Settings) -> None:
        from sentence_transformers import CrossEncoder  # 遅延 import（モデルが重いため）

        self._settings = settings
        # cross-encoder には入力長の上限がある。超えた分は切り捨てられる。
        self._model = CrossEncoder(settings.reranker_model, max_length=512)

    @staticmethod
    def _pair_text(candidate: dict[str, Any]) -> str:
        """採点に渡す文書側のテキスト。見出しを付けて文脈を補う。"""

        return f"{candidate['title']}\n{candidate['text']}"

    def rerank(self, query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """``rerank_score`` を付けて降順に並べ替えた候補を返す。"""

        if not candidates:
            return []
        scores = self._model.predict([(query, self._pair_text(c)) for c in candidates])
        reranked = [
            {**candidate, "rerank_score": round(float(score), 4)}
            for candidate, score in zip(candidates, scores)
        ]
        reranked.sort(key=lambda c: c["rerank_score"], reverse=True)
        return reranked
