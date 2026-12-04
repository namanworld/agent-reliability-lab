"""The index cache keeps its progress when a build is stopped partway (2026-12-05).

The incident: 161 changed chunks took 128 s to embed, ARL's 180 s case timeout stopped the agent before the
cache was written, and every repeat started over. See the index.py docstring.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from pulse.retrieval import index as index_module
from pulse.retrieval.chunks import Chunk
from pulse.retrieval.embeddings import HashingEmbedder
from pulse.retrieval.index import (
    CACHE_DIR,
    CACHE_FILE,
    CodeIndex,
    file_batches,
    load_cache,
)


def make_repo(root: Path, files: int) -> Path:
    (root / "src").mkdir()
    for i in range(files):
        # two functions per file: two chunks (plus the module header chunk, if any)
        (root / "src" / f"m{i:02d}.py").write_text(f"def f{i}a():\n    pass\n\n\ndef f{i}b():\n    pass\n")
    return root


class Stopped(Exception):
    """Stands in for the process being killed in the middle of embedding."""


class StopsAfter(HashingEmbedder):
    def __init__(self, calls: int):
        super().__init__()
        self.calls_left = calls
        self.embedded = 0

    def embed_documents(self, texts):
        if self.calls_left == 0:
            raise Stopped
        self.calls_left -= 1
        self.embedded += len(texts)
        return super().embed_documents(texts)


def cache_path(root: Path) -> Path:
    return root / CACHE_DIR / HashingEmbedder().name / CACHE_FILE


def test_a_stopped_build_keeps_its_finished_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(index_module, "EMBED_BATCH", 4)
    repo = make_repo(tmp_path, files=10)
    total = len(CodeIndex.build(repo, HashingEmbedder(), use_cache=False).chunks)

    first = StopsAfter(calls=2)
    with pytest.raises(Stopped):
        CodeIndex.build(repo, first)
    assert first.embedded > 0 and cache_path(repo).exists()

    second = StopsAfter(calls=1_000)
    index = CodeIndex.build(repo, second)
    assert second.embedded == total - first.embedded  # only what the first run didn't finish
    assert index.reembedded == second.embedded

    fresh = CodeIndex.build(repo, HashingEmbedder(), use_cache=False)
    assert [c.location for c in index.chunks] == [c.location for c in fresh.chunks]
    assert (index.vectors == fresh.vectors).all()  # resumed vectors line up with their chunks


def test_batches_hold_whole_files():
    chunk = Chunk("x", 1, 1, "text", "", "t")
    todo = {"a": [chunk] * 3, "b": [chunk] * 3, "c": [chunk] * 1, "d": [chunk] * 5}
    assert file_batches(todo, 4) == [["a", "b"], ["c", "d"]]
    assert file_batches({}, 4) == []


def test_no_temporary_file_is_left_behind(tmp_path):
    repo = make_repo(tmp_path, files=2)
    CodeIndex.build(repo, HashingEmbedder())
    assert [p.name for p in cache_path(repo).parent.iterdir()] == [CACHE_FILE]


@pytest.mark.parametrize("damage", [
    lambda p: p.write_bytes(b"not a zip file"),
    lambda p: p.write_bytes(p.read_bytes()[:100]),  # cut off mid-write by something other than us
])
def test_an_unreadable_cache_is_rebuilt_not_a_crash(tmp_path, damage):
    repo = make_repo(tmp_path, files=2)
    first = CodeIndex.build(repo, HashingEmbedder())
    damage(cache_path(repo))
    again = CodeIndex.build(repo, HashingEmbedder())
    assert again.reembedded == len(first.chunks)
    assert load_cache(cache_path(repo).parent, with_vectors=True)[1]  # and it was written again


def test_vectors_that_do_not_match_the_chunks_are_ignored(tmp_path):
    cache = tmp_path / "c"
    cache.mkdir()
    np.savez(cache / CACHE_FILE, vectors=np.zeros((1, 4), np.float32),
             chunks=np.array(json.dumps([])), manifest=np.array(json.dumps({"a.py": 1})))
    assert load_cache(cache, with_vectors=True) == ({}, {})


def test_the_old_three_file_cache_is_still_read(tmp_path):
    repo = make_repo(tmp_path, files=2)
    built = CodeIndex.build(repo, HashingEmbedder(), use_cache=False)
    old = repo / CACHE_DIR / HashingEmbedder().name
    old.mkdir(parents=True)
    (old / "chunks.json").write_text(json.dumps([c.__dict__ for c in built.chunks]))
    (old / "manifest.json").write_text(json.dumps(
        {f: (repo / f).stat().st_mtime_ns for f in sorted({c.path for c in built.chunks})}))
    np.save(old / "vectors.npy", built.vectors)

    counting = StopsAfter(calls=1_000)
    CodeIndex.build(repo, counting)
    assert counting.embedded == 0  # nothing re-embedded after the format change
    assert cache_path(repo).exists()


def test_a_deleted_file_leaves_the_cache(tmp_path):
    repo = make_repo(tmp_path, files=2)
    CodeIndex.build(repo, HashingEmbedder())
    (repo / "src" / "m01.py").unlink()
    CodeIndex.build(repo, HashingEmbedder())
    _, manifest = load_cache(cache_path(repo).parent, with_vectors=True)
    assert list(manifest) == ["src/m00.py"]
