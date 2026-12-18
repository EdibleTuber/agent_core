"""CP2 characterization probe — agent_core Wave 3 audit (2026-12-16). v3.

Claim under test (CP2, docs/audit/2026-12-16-context-assembly-findings.md):
when CaptureStore._insert_record fails AFTER the captures INSERT
(store.py:162), CPython sqlite3's legacy isolation keeps the implicit
transaction open (no rollback exists anywhere in capture/; the single
commit is at :188), so the NEXT successful write's commit() persists the
failed record's row although its future received the exception -- a
tombstone row (body NULL from the spill, blob_ref never set) whose FTS
entry was never made, invisible to search.

Injection: the first spill record lands at seq=1 (fresh table), so its
blob path is blobs/1.bin; pre-creating that FILE read-only (0o400, in a
writable 0o700 blobs dir) makes write_bytes raise EACCES at store.py:176.
Neither store.py:172-173 (mkdir/chmod of the DIRECTORY -- v1's trap was
repaired by that chmod) nor anything else touches the file's mode; the
unlink guard at :179 then does its job and the exception propagates.

History of the probe: v1 (read-only blobs dir) was defused by the
chmod at store.py:173 -- its pass proved nothing. v2 (dropping
captures_fts) confirmed the mechanism incidentally -- the failed writer
held the database write lock ("database is locked") on the next DDL --
but the open transaction blocked the test's own repair step.

Characterization of the audited behaviour: PASS == CP2 confirmed, FAIL ==
CP2 refuted. A rollback fix must FLIP the row1 assertion to expect None --
that flip is the fix's regression signature. Do NOT "fix" a failing
assertion; report it.
"""

from agent_core.capture.store import CaptureStore, CaptureRecord

_TOKEN1 = "SPILLFAILTOKEN"
_TOKEN2 = "OKTOKEN"


async def test_cp2_failed_spill_insert_persists_tombstone_via_next_commit(tmp_path):
    db = tmp_path / "cap.db"
    store = CaptureStore.open(db)

    # Trap the FIRST spill's blob file by name: captures is empty, so the
    # first insert gets seq=1 and blob_path = blobs/1.bin (store.py:174).
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    blobs.chmod(0o700)  # writable dir: the unlink guard at :179 must work
    blob = blobs / "1.bin"
    blob.write_text("pre-existing junk")
    blob.chmod(0o400)  # owner without write bit -> write_bytes -> EACCES

    rec1 = CaptureRecord(worker="w", tool="t1", session_id=None,
                         launch_ts=0.0, summary="s1",
                         body=_TOKEN1 + " " + "x" * 65_536,  # > 65536 -> spill
                         rows=1, addrs=[])
    ref1 = await store.write(rec1)
    try:
        await store.get(ref1)  # may surface the writer's exception (CHANGELOG 1.11.0)
    except OSError:
        pass

    rec2 = CaptureRecord(worker="w", tool="t2", session_id=None,
                         launch_ts=0.0, summary="s2", body=_TOKEN2 + " small",
                         rows=1, addrs=[])
    ref2 = await store.write(rec2)
    row2 = await store.get(ref2)  # FIFO quiescence: ref1's outcome is final here
    assert row2 is not None

    row1 = store._conn.execute(
        "SELECT seq, body, blob_ref FROM captures WHERE ref=?", (ref1,)
    ).fetchone()

    # CHARACTERIZATION OF THE AUDITED BEHAVIOUR: ref1's tombstone row
    # (body NULL from the spill; blob_ref never UPDATEd) was persisted by
    # ref2's successful commit although ref1's write failed and its future
    # received the exception -- and it has no FTS entry, so the store
    # holds a row its own search path can never return. A rollback fix
    # must make row1 None instead.
    assert row1 is not None, "CP2 refuted: tombstone row was NOT persisted"
    assert row1["body"] is None and row1["blob_ref"] is None

    hits1 = [h["ref"] for h in store.search(text=_TOKEN1)]
    assert ref1 not in hits1, "search sees the tombstone row"
    hits2 = [h["ref"] for h in store.search(text=_TOKEN2)]
    assert ref2 in hits2, "control: the successful write is searchable"
    store.close()
