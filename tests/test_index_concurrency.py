"""Two real processes against one real index.

Everything else in this suite runs in one process, which is exactly the shape that cannot see
the bugs this file is about. A second long-lived reader — the WhatsApp gateway that is coming,
the `memvault mcp` server that is already here — holds the index open while the nightly pass
rebuilds it, and the question is what that reader sees while it happens.

So these tests fork a real child, run the real `recall` against a real index built by the real
`build_index`, and rebuild underneath it. The bar is the one a user would set: a recall answers
with the old index or waits for the new one. It never answers "nothing in the vault matches"
about a vault that is fine, and it never fails with `database is locked`.

The child is spawned, not forked, and not threaded: every defect here is about connections and
locks held by separate processes, and threads inside one interpreter share too much to show it.
"""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import sqlite3
import time
from collections.abc import Sequence
from multiprocessing.synchronize import Event as EventType
from pathlib import Path
from queue import Queue
from typing import Any

import pytest

from memvault.config import IndexConfig, VaultConfig
from memvault.index import (
    BUSY_TIMEOUT_SECONDS,
    IndexBuildError,
    NullEmbedder,
    build_index,
    count_chunks,
    escape_fts_query,
    fetch_chunks,
    match_chunks,
    open_index,
    open_index_readonly,
    read_snapshot,
)
from memvault.recall import recall

DIMENSION = 8

#: Enough files that a rebuild is not over before the child has taken its first read, and few
#: enough that the whole test stays under a couple of seconds.
FILE_COUNT = 240

#: How many reads have to land inside the rebuild window for the run to have proved anything.
#: A test that asserts "no empty reads" while the reader happened to be idle is not a test.
MIN_OVERLAPPING_READS = 15


class SlowStubEmbedder:
    """Deterministic vectors, with a per-call delay so the rebuild lasts long enough to race.

    The delay is the test's only timing control. Without it a stub rebuild of a small vault
    finishes in under a fifth of a second, which is short enough that a child can miss it
    entirely and pass by not looking.
    """

    def __init__(self, model_id: str = "stub-a", delay: float = 0.004) -> None:
        self.model_id = model_id
        self.delay = delay

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        time.sleep(self.delay)
        return [self._vector(text) for text in texts]

    @staticmethod
    def _vector(text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [digest[i] / 255.0 for i in range(DIMENSION)]


def write_vault(root: Path, count: int, body: str) -> VaultConfig:
    root.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        (root / f"note-{i:04d}.md").write_text(
            f"---\ntitle: Note {i}\nkind: note\n---\n\n# Note {i}\n\n"
            f"kokoro {body} " + f"filler{i} " * 30,
            encoding="utf-8",
        )
    return VaultConfig(name="personal", root=root, inbox=root / "inbox")


def reader_process(
    vault_root: str, db_path: str, stop: EventType, ready: EventType, out: Queue[Any]
) -> None:
    """Recall in a loop, in a second process, until told to stop.

    `NullEmbedder` on purpose: it makes recall keyword-only, which removes the model-mismatch
    refusal from the picture. That refusal is correct behaviour and has its own tests; here it
    would mask the thing under test, because a reader that refuses to answer during a model
    change is not evidence about whether it *could* have answered.
    """
    vault = VaultConfig(name="personal", root=Path(vault_root), inbox=Path(vault_root) / "inbox")
    config = IndexConfig(path=db_path)
    embedder = NullEmbedder()
    reads: list[dict[str, Any]] = []
    while not stop.is_set():
        started = time.time()
        try:
            response = recall(vault, config, embedder, "kokoro", limit=5)
            reads.append({"start": started, "end": time.time(), "results": len(response.results)})
        except Exception as exc:  # noqa: BLE001 — the point is to report anything at all
            reads.append(
                {"start": started, "end": time.time(), "error": f"{type(exc).__name__}: {exc}"}
            )
        ready.set()
    out.put(reads)


def run_race(tmp_path: Path, rebuild_model: str) -> list[dict[str, Any]]:
    """Seed a real index, start a reader, rebuild underneath it, return what the reader saw."""
    root = tmp_path / "vault"
    vault = write_vault(root, FILE_COUNT, "before")
    config = IndexConfig(path=str(tmp_path / "db" / "{vault}.db"))
    db_path = config.db_path(vault.name)
    seeded = build_index(vault, config, SlowStubEmbedder("stub-a", delay=0.0))
    assert seeded.chunks_written > 0

    ctx = mp.get_context("spawn")
    stop, ready, out = ctx.Event(), ctx.Event(), ctx.Queue()
    child = ctx.Process(target=reader_process, args=(str(root), str(config.path), stop, ready, out))
    child.start()
    try:
        assert ready.wait(timeout=60), "the reader never completed a first recall"
        write_vault(root, FILE_COUNT, "after")
        rebuild_started = time.time()
        build_index(vault, config, SlowStubEmbedder(rebuild_model))
        rebuild_ended = time.time()
        stop.set()
        reads = out.get(timeout=60)
    finally:
        stop.set()
        child.join(timeout=60)
        if child.is_alive():  # pragma: no cover — only on a hung child
            child.terminate()
            child.join(timeout=10)

    assert count_chunks_at(db_path) > 0
    overlapping = [
        read for read in reads if read["end"] >= rebuild_started and read["start"] <= rebuild_ended
    ]
    assert len(overlapping) >= MIN_OVERLAPPING_READS, (
        f"only {len(overlapping)} of {len(reads)} reads landed inside the "
        f"{rebuild_ended - rebuild_started:.2f}s rebuild — the race did not happen"
    )
    return reads


def count_chunks_at(db_path: Path) -> int:
    conn = open_index_readonly(db_path)
    try:
        return count_chunks(conn)
    finally:
        conn.close()


@pytest.mark.parametrize(
    ("rebuild_model", "what"),
    [
        ("stub-a", "an incremental rebuild — every file changed, the model did not"),
        ("stub-b", "a model change — the path that wipes every row first"),
    ],
)
def test_recall_never_sees_an_empty_index_during(
    tmp_path: Path, rebuild_model: str, what: str
) -> None:
    """A recall running through a rebuild answers, every time.

    Measured before the fix, on the model-change row: 24 of 1524 samples in a second process
    saw zero chunks, and the count climbed back to full through 516 distinct intermediate
    values. `_reset_for_model` published its wipe on its own, so for a few milliseconds the
    honest answer to any question was "nothing in the vault matches".
    """
    reads = run_race(tmp_path, rebuild_model)

    errors = [read["error"] for read in reads if "error" in read]
    assert errors == [], f"recall failed during {what}: {errors[:3]}"
    empty = [read for read in reads if read.get("results") == 0]
    assert empty == [], f"{len(empty)} of {len(reads)} recalls returned nothing during {what}"


def test_no_reader_ever_reports_a_locked_database(tmp_path: Path) -> None:
    """`database is locked` is its own failure and gets its own assertion.

    It is the one the second reader would have hit first: before the fix a "reader" ran the
    schema DDL, which needs the write lock, and under a concurrent build that failed after the
    full busy timeout rather than waiting for it.
    """
    reads = run_race(tmp_path, "stub-b")
    locked = [
        read["error"]
        for read in reads
        if "error" in read and ("locked" in read["error"] or "busy" in read["error"].lower())
    ]
    assert locked == [], f"a reader was refused the database: {locked[:3]}"


def test_two_readers_and_a_writer_all_survive(tmp_path: Path) -> None:
    """The shape U5 actually produces: the house surface and the gateway, both holding it open."""
    root = tmp_path / "vault"
    vault = write_vault(root, FILE_COUNT, "before")
    config = IndexConfig(path=str(tmp_path / "db" / "{vault}.db"))
    build_index(vault, config, SlowStubEmbedder("stub-a", delay=0.0))

    ctx = mp.get_context("spawn")
    stop, out = ctx.Event(), ctx.Queue()
    readies = [ctx.Event() for _ in range(2)]
    children = [
        ctx.Process(target=reader_process, args=(str(root), str(config.path), stop, ready, out))
        for ready in readies
    ]
    for child in children:
        child.start()
    try:
        for ready in readies:
            assert ready.wait(timeout=60)
        write_vault(root, FILE_COUNT, "after")
        build_index(vault, config, SlowStubEmbedder("stub-b"))
        stop.set()
        batches = [out.get(timeout=60) for _ in children]
    finally:
        stop.set()
        for child in children:
            child.join(timeout=60)

    for reads in batches:
        assert [read for read in reads if "error" in read] == []
        assert [read for read in reads if read.get("results") == 0] == []


def test_a_reader_cannot_create_an_index(tmp_path: Path) -> None:
    """The read-only path refuses a path that has no database rather than making one.

    Measured on the old path: opening a nonexistent nested path left a 96 KB database and the
    directories above it. A mistyped vault name became an index that answers every question
    with silence, and nothing said so.
    """
    ghost = tmp_path / "deep" / "nested" / "ghost.db"
    with pytest.raises(IndexBuildError, match="no search index"):
        open_index_readonly(ghost)
    assert not ghost.exists()
    assert not ghost.parent.exists()


def test_a_reader_cannot_write(tmp_path: Path) -> None:
    """Read-only is enforced by SQLite, not by the caller remembering."""
    db_path = tmp_path / "index.db"
    open_index(db_path).close()
    conn = open_index_readonly(db_path)
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("INSERT INTO meta(key, value) VALUES ('injected', 'yes')")
    finally:
        conn.close()


def test_a_reader_refuses_a_database_that_is_not_an_index(tmp_path: Path) -> None:
    """An existing file with no schema is an error, not an empty index.

    The writable path would have created the schema and reported zero chunks, which reads as
    "your vault is empty" rather than "you are pointed at the wrong file".
    """
    stray = tmp_path / "not-an-index.db"
    sqlite3.connect(str(stray)).close()
    with pytest.raises(IndexBuildError, match="does not hold a MemVault index"):
        open_index_readonly(stray)


@pytest.mark.parametrize("opener", [open_index, open_index_readonly])
def test_busy_timeout_is_set_on_every_connection(tmp_path: Path, opener: Any) -> None:
    """Both open paths, explicitly — the value in force used to be `sqlite3.connect`'s default."""
    db_path = tmp_path / "index.db"
    open_index(db_path).close()
    conn = opener(db_path)
    try:
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == int(BUSY_TIMEOUT_SECONDS * 1000)
    finally:
        conn.close()


def rebuild_process(vault_root: str, db_path: str, model_id: str) -> None:
    """One whole `build_index`, in its own process — the writer half of the straddle test."""
    vault = VaultConfig(name="personal", root=Path(vault_root), inbox=Path(vault_root) / "inbox")
    write_vault(Path(vault_root), FILE_COUNT, f"rewritten-for-{model_id}")
    build_index(vault, IndexConfig(path=db_path), SlowStubEmbedder(model_id, delay=0.0))


def _rebuild_elsewhere(tmp_path: Path, config: IndexConfig, model_id: str) -> None:
    ctx = mp.get_context("spawn")
    child = ctx.Process(
        target=rebuild_process, args=(str(tmp_path / "vault"), str(config.path), model_id)
    )
    child.start()
    child.join(timeout=120)
    assert child.exitcode == 0, f"the rebuild process exited {child.exitcode}"


def test_a_read_snapshot_survives_a_rebuild_that_reassigns_every_id(tmp_path: Path) -> None:
    """The straddle, made deterministic rather than raced.

    A recall is not one statement. It matches, then fetches the rows it matched, then reads
    their file metadata — and a rebuild between any two of those steps has renumbered every
    chunk, because `id` is AUTOINCREMENT and the wipe does not reset the sequence. So the
    second half of the query looks up ids that can never exist again and finds nothing. The
    race version of this is rare (measured: 2 empty answers in 341 reads across 60 rebuilds),
    which is exactly why it is worth pinning down as a certainty here instead.
    """
    root = tmp_path / "vault"
    vault = write_vault(root, FILE_COUNT, "before")
    config = IndexConfig(path=str(tmp_path / "db" / "{vault}.db"))
    build_index(vault, config, SlowStubEmbedder("stub-a", delay=0.0))

    conn = open_index_readonly(config.db_path(vault.name))
    try:
        with read_snapshot(conn):
            held = match_chunks(conn, escape_fts_query("kokoro"), limit=5)
            assert held, "the seeded index matched nothing — the fixture is wrong"
            _rebuild_elsewhere(tmp_path, config, "stub-b")
            assert [row.id for row in fetch_chunks(conn, held)] == held

        # Outside the snapshot the same two steps are two different databases, and the ids
        # from the first no longer name a row in the second.
        loose = match_chunks(conn, escape_fts_query("kokoro"), limit=5)
        assert loose
        _rebuild_elsewhere(tmp_path, config, "stub-c")
        assert fetch_chunks(conn, loose) == []
    finally:
        conn.close()


def test_a_reader_never_waits_on_the_write_lock(tmp_path: Path) -> None:
    """The measured failure that started this, turned into an assertion about speed.

    `open_index` runs `CREATE TABLE ... IF NOT EXISTS` on every call. When the schema is
    already current that costs nothing, which is why it looked harmless — but when it is not,
    the DDL needs the write lock, and with a build holding it the "reader" waited out the whole
    busy timeout and then failed with `database is locked` (measured: 5.27 s, exactly the
    `sqlite3.connect` default nobody had chosen). The read-only path never asks for that lock,
    so it answers now, whatever the writer is doing.
    """
    db_path = tmp_path / "index.db"
    seed = sqlite3.connect(str(db_path))
    seed.execute("PRAGMA journal_mode=WAL")
    seed.execute("CREATE TABLE unrelated(x)")
    seed.commit()

    holder = sqlite3.connect(str(db_path))
    holder.execute("BEGIN IMMEDIATE")
    holder.execute("INSERT INTO unrelated(x) VALUES (1)")
    try:
        started = time.monotonic()
        with pytest.raises(IndexBuildError, match="does not hold a MemVault index"):
            open_index_readonly(db_path)
        elapsed = time.monotonic() - started
        assert elapsed < 1.0, f"the reader waited {elapsed:.2f}s — it asked for the write lock"
    finally:
        holder.rollback()
        holder.close()
        seed.close()
