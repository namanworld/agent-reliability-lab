"""The code index: chunks + keyword search + semantic search, combined.

How a query is answered (mode="hybrid"):

    query ──► BM25 ranking      (exact words: good for names like `is_blocked`)
          └─► semantic ranking  (meaning: good for "where are secrets blocked?")
                     │
          Reciprocal Rank Fusion: score = sum over lists of 1 / (60 + rank)
                     │
          × path weight (source code first, notes and tests later)
                     │
                 top results

Why RRF: the two searches score on different scales (BM25 ~0-20, cosine 0-1), so
their scores can't be added. RRF only uses each result's *rank*, so a chunk that
either search puts near the top ends up near the top. 60 is the usual constant;
it stops the first few ranks from dominating.

The index is cached in .pulse_index/<embedder>/index.npz. When files change, only those
files are re-chunked and re-embedded; everything else is reused.

Saving progress (2026-12-05). Embedding is slow (161 chunks took 128 s on the Mac), and the
cache used to be written only once everything was embedded. A run stopped partway (an eval
timeout, Ctrl-C) lost all its work, so the next run started over and was stopped again: three
ARL timeouts in a row with 0 model calls. Now:
- chunks are embedded EMBED_BATCH at a time, whole files per batch, and the cache is saved
  after each batch. A file is in the saved manifest only when ALL its chunks have vectors, so
  a half-embedded file is simply embedded again next time.
- the cache is ONE file, written to a temporary name and renamed over the old one
  (os.replace). A kill during the write leaves the old file or the new one, never half of
  each: the old three-file cache could end up with chunks.json from one run and vectors.npy
  from another.
- a cache that can't be read is ignored (rebuilt), never a crash.
"""

from __future__ import annotations

import json
import os
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from pulse.retrieval.bm25 import BM25
from pulse.retrieval.chunks import Chunk, chunk_file
from pulse.retrieval.embeddings import Embedder
from pulse.tools.paths import BLOCKED_DIRS, SEARCH_SKIPPED_DIRS, is_blocked, path_weight

INDEXED_EXTENSIONS = {".py", ".md", ".yaml", ".yml", ".toml", ".txt"}
MAX_FILE_BYTES = 300_000
RRF_K = 60
CACHE_DIR = ".pulse_index"
CACHE_FILE = "index.npz"
EMBED_BATCH = 64  # chunks per embedding call; the cache is saved after each one


def list_files(root: Path) -> list[str]:
    """Every indexable file, using the same rules as the tools (no secrets, no symlinks)."""
    found = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        rel_dir = os.path.relpath(dirpath, root)
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in BLOCKED_DIRS and not d.startswith(".")
            and os.path.normpath(os.path.join(rel_dir, d)) not in SEARCH_SKIPPED_DIRS
        )
        for name in sorted(filenames):
            rel = os.path.normpath(os.path.join(rel_dir, name))
            full = Path(dirpath) / name
            if (Path(name).suffix in INDEXED_EXTENSIONS and not name.startswith(".")
                    and not is_blocked(rel) and not full.is_symlink()
                    and full.stat().st_size <= MAX_FILE_BYTES):
                found.append(rel)
    return found


@dataclass
class Hit:
    chunk: Chunk
    score: float


class CodeIndex:
    def __init__(self, root: Path, chunks: list[Chunk], vectors: np.ndarray | None):
        self.root = root
        self.chunks = chunks
        self.vectors = vectors  # one row per chunk, or None when semantic search is off
        self.bm25 = BM25([embedding_text(c) for c in chunks])
        self.reembedded = 0  # chunks embedded in the last build (0 = everything reused)

    # ---------- building and caching ----------

    @classmethod
    def build(cls, root: Path, embedder: Embedder | None, use_cache: bool = True) -> CodeIndex:
        """Load the cached index, re-chunking and re-embedding only files that changed.

        Embedding is the slow part (M1.5: a full rebuild took ~40 s inside a user's
        request). The cache remembers each file's modification time, chunks and
        vectors, so an unchanged file is reused and only changed files are embedded.
        """
        root = root.resolve()
        files = list_files(root)
        fingerprint = {f: (root / f).stat().st_mtime_ns for f in files}
        cache = root / CACHE_DIR / (embedder.name if embedder else "bm25")
        with_vectors = embedder is not None

        # 1. What the cache knows: file -> list of (chunk, vector) from earlier runs.
        cached, old_fingerprint = load_cache(cache, with_vectors) if use_cache else ({}, {})

        # 2. Reuse unchanged files; chunk changed or new files.
        done: dict[str, list[tuple[Chunk, np.ndarray | None]]] = {}
        todo: dict[str, list[Chunk]] = {}
        for f in files:
            if f in cached and old_fingerprint.get(f) == fingerprint[f]:
                done[f] = cached[f]
            else:
                todo[f] = chunk_file(f, (root / f).read_text(errors="replace"))

        # 3. Embed what's new, a batch of whole files at a time, saving after each batch.
        reembedded = 0
        for batch in file_batches(todo, EMBED_BATCH):
            texts = [embedding_text(c) for f in batch for c in todo[f]]
            new = iter(embedder.embed_documents(texts)) if with_vectors and texts else None
            for f in batch:
                done[f] = [(c, next(new) if new is not None else None) for c in todo[f]]
            reembedded += len(texts) if with_vectors else 0
            if use_cache:
                save_cache(cache, done, fingerprint, with_vectors)

        # 4. Nothing embedded above, but the cache is still out of date: files were deleted,
        #    or it was read from the old three-file format.
        stale = fingerprint != old_fingerprint or not (cache / CACHE_FILE).exists()
        if use_cache and not todo and stale:
            save_cache(cache, done, fingerprint, with_vectors)

        chunks = [c for f in files for c, _ in done[f]]
        matrix = None
        if with_vectors:
            vectors = [v for f in files for _, v in done[f]]
            matrix = np.array(vectors, dtype=np.float32) if chunks else np.zeros((0, 1), np.float32)

        index = cls(root, chunks, matrix)
        index.reembedded = reembedded
        return index

    # ---------- searching ----------

    def rank_bm25(self, query: str) -> list[int]:
        scores = self.bm25.scores(query)
        return [i for i in np.argsort(scores)[::-1] if scores[i] > 0]

    def rank_semantic(self, query_vector: np.ndarray) -> list[int]:
        if self.vectors is None or len(self.chunks) == 0:
            return []
        similarity = self.vectors @ query_vector  # cosine, because all vectors have length 1
        return list(np.argsort(similarity)[::-1])

    def search(
        self,
        query: str,
        embedder: Embedder | None,
        mode: str = "hybrid",
        k: int = 5,
        use_path_weight: bool = True,
        candidates: int = 50,
    ) -> list[Hit]:
        lists: list[list[int]] = []
        if mode in ("bm25", "hybrid"):
            lists.append(self.rank_bm25(query)[:candidates])
        if mode in ("semantic", "hybrid") and embedder is not None:
            lists.append(self.rank_semantic(embedder.embed_query(query))[:candidates])

        fused: dict[int, float] = {}
        for ranking in lists:
            for rank, i in enumerate(ranking, start=1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank)
        if use_path_weight:
            fused = {i: s * path_weight(self.chunks[i].path) for i, s in fused.items()}

        best = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:k]
        return [Hit(self.chunks[i], score) for i, score in best]


def file_batches(todo: dict[str, list[Chunk]], size: int) -> list[list[str]]:
    """Group files so each batch has about `size` chunks. A file is never split: the cache
    only records whole files, so a batch boundary inside a file would save nothing for it."""
    batches: list[list[str]] = []
    current: list[str] = []
    count = 0
    for f, file_chunks in todo.items():
        current.append(f)
        count += len(file_chunks)
        if count >= size:
            batches.append(current)
            current, count = [], 0
    if current:
        batches.append(current)
    return batches


def save_cache(
    cache: Path,
    done: dict[str, list[tuple[Chunk, np.ndarray | None]]],
    fingerprint: dict[str, int],
    with_vectors: bool,
) -> None:
    """Write the finished files to the cache atomically: temp file, then os.replace."""
    cache.mkdir(parents=True, exist_ok=True)
    files = sorted(done)
    pairs = [pair for f in files for pair in done[f]]
    vectors = (
        np.array([v for _, v in pairs], dtype=np.float32)
        if with_vectors and pairs
        else np.zeros((0, 0), np.float32)
    )
    tmp = cache / f"{CACHE_FILE}.tmp"
    with open(tmp, "wb") as out:
        np.savez(
            out,
            vectors=vectors,
            chunks=np.array(json.dumps([asdict(c) for c, _ in pairs])),
            manifest=np.array(json.dumps({f: fingerprint[f] for f in files})),
        )
    os.replace(tmp, cache / CACHE_FILE)  # atomic on the same file system


def load_cache(
    cache: Path, with_vectors: bool
) -> tuple[dict[str, list[tuple[Chunk, np.ndarray | None]]], dict[str, int]]:
    """Read the cache: ({file: [(chunk, vector)]}, {file: mtime}). Unreadable means empty."""
    try:
        if (cache / CACHE_FILE).exists():
            with np.load(cache / CACHE_FILE) as data:  # allow_pickle stays False
                manifest = json.loads(str(data["manifest"]))
                chunk_dicts = json.loads(str(data["chunks"]))
                vectors = data["vectors"] if with_vectors else None
        elif (cache / "manifest.json").exists():  # the three-file format used before 2026-12-05
            manifest = json.loads((cache / "manifest.json").read_text())
            chunk_dicts = json.loads((cache / "chunks.json").read_text())
            vectors = np.load(cache / "vectors.npy") if with_vectors else None
        else:
            return {}, {}
        chunks = [Chunk(**c) for c in chunk_dicts]
        if vectors is not None and len(vectors) != len(chunks):
            return {}, {}
    except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile):
        return {}, {}

    cached: dict[str, list[tuple[Chunk, np.ndarray | None]]] = {}
    for i, chunk in enumerate(chunks):
        cached.setdefault(chunk.path, []).append((chunk, vectors[i] if vectors is not None else None))
    return cached, manifest


def embedding_text(chunk: Chunk) -> str:
    """What gets embedded/indexed: the path and name help, the code is truncated."""
    return f"{chunk.path} {chunk.name}\n{chunk.text[:2000]}"
