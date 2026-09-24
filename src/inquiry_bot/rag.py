"""社内ドキュメントの検索（ChromaDB + sentence-transformers）。

Markdown の社内ドキュメントを見出し単位のチャンクに分割し、多言語の
埋め込みモデルでベクトル化して ChromaDB に格納する。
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
        chunks = load_documents(settings.document_dir)
        self._embedding: EmbeddingFunction = SentenceTransformerEmbedding(settings.embedding_model)
        if settings.persist_dir is not None:
            client = chromadb.PersistentClient(path=str(settings.persist_dir))
        else:
            client = chromadb.EphemeralClient()
        self._collection = client.get_or_create_collection(
            name=settings.collection_name,
            embedding_function=self._embedding,
            configuration={"hnsw": {"space": "cosine"}},
        )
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
