"""Tests for AuditLog — append-only JSONL with daily rotation."""
import json
from datetime import datetime, timezone

import pytest

from agent_core.workers.audit import AuditLog
from agent_core.workers.types import AuditEntry


def _make_entry(session_guid: str = "11111111-1111-4111-9111-111111111111") -> AuditEntry:
    return AuditEntry(
        request_id="req-1",
        worker="android",
        tool="attach",
        args={"package": "com.example"},
        declared_tier="low",
        effective_tier="low",
        outcome="ok",
        latency_ms=15,
        session_guid=session_guid,
        worker_contract_version=1,
    )


def test_audit_log_writes_jsonl(tmp_path):
    log = AuditLog(directory=tmp_path)
    log.append(_make_entry())
    log.append(_make_entry())

    files = sorted(tmp_path.glob("audit-*.jsonl"))
    assert len(files) == 1  # same day → same file

    lines = files[0].read_text().splitlines()
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert all(p["session_guid"] == "11111111-1111-4111-9111-111111111111" for p in parsed)


def test_audit_log_rotates_on_date_change(tmp_path, monkeypatch):
    """When the UTC date changes, AuditLog opens a new file."""
    log = AuditLog(directory=tmp_path)

    # First entry on day 1.
    monkeypatch.setattr(
        "agent_core.workers.audit._today_utc",
        lambda: "2026-05-13",
    )
    log.append(_make_entry())

    # Second entry on day 2.
    monkeypatch.setattr(
        "agent_core.workers.audit._today_utc",
        lambda: "2026-05-14",
    )
    log.append(_make_entry())

    files = sorted(tmp_path.glob("audit-*.jsonl"))
    assert len(files) == 2
    assert files[0].name == "audit-2026-05-13.jsonl"
    assert files[1].name == "audit-2026-05-14.jsonl"


def test_audit_log_creates_directory(tmp_path):
    """AuditLog creates the audit directory if it doesn't exist."""
    nested = tmp_path / "projects" / "scratch" / "audit"
    log = AuditLog(directory=nested)
    log.append(_make_entry())
    assert nested.exists()
    assert any(nested.glob("audit-*.jsonl"))


# --- S5: the audit log is the tamper-evidence trail ------------------------
#
# PARE audit finding S5. MEASURED on the audited host before the fix:
# `drwxrwxr-x 775 edible:edible ~/.local/share/pare/audit` with its daily
# files at `-rw-rw-r-- 664`, because `__init__` called
# `mkdir(parents=True, exist_ok=True)` with no `mode=` and `append` used
# `path.open("a")` with no mode -- so both took whatever the daemon's umask
# (measured `0o2`) gave.
#
# GROUP-WRITABLE is the half that matters: this file is what an auditor
# relies on to reconstruct what was dispatched and approved, and at 0664 a
# group member can rewrite it. World-read was NOT reachable on that host --
# `$HOME` is 750, so other has no `x` to traverse -- which is why the
# finding is Low and why these tests assert the mode rather than claiming an
# exposure.
#
# The contrast is the diagnostic: `agent_core/capture/store.py:91-94`
# already does `mkdir(mode=0o700)` + `chmod(0o700)` + `chmod(0o600)` for the
# capture store, which holds the same class of data. The evidentiary record
# specified nothing.
#
# These assert the PROPERTY -- no group or other access whatsoever -- not the
# literal 0o700/0o600, so tightening further (0o500, say) does not break them
# while any widening does.

def _mode(p) -> int:
    return p.stat().st_mode & 0o777


def test_the_audit_directory_denies_group_and_other(tmp_path):
    AuditLog(directory=tmp_path / "audit")

    assert _mode(tmp_path / "audit") & 0o077 == 0, (
        f"audit dir is {oct(_mode(tmp_path / 'audit'))}; the tamper-evidence "
        f"trail must not be reachable by group or other"
    )


def test_each_days_audit_file_denies_group_and_other(tmp_path):
    log = AuditLog(directory=tmp_path / "audit")
    log.append(_make_entry())

    files = list((tmp_path / "audit").glob("audit-*.jsonl"))
    assert files, "no audit file was written"
    for f in files:
        assert _mode(f) & 0o077 == 0, (
            f"{f.name} is {oct(_mode(f))}; group-writable means a group "
            f"member can rewrite the audit trail"
        )


def test_a_permissive_umask_cannot_widen_the_audit_log(tmp_path):
    """A permissive umask is where the ORIGINAL defect is at its worst:
    with no mode argument, `mkdir()` asks for 0o777 and `umask 000` grants
    all of it, so the pre-fix code yields a world-writable audit trail. The
    audited host's umask of 0o2 is how its 0o775/0o664 arose by the same
    route.

    What this test does NOT prove, and an earlier version of this docstring
    wrongly claimed: that a umask can widen a mode that WAS requested.
    MEASURED -- mkdir(mode=0o700) comes out 0o700 under umask 000, 022 and
    077 alike, because a umask only ever clears bits. The chmod in the fix
    is needed for `exist_ok=True`, which is what
    `test_an_existing_loose_audit_log_is_tightened` covers, and that is the
    test that fails if the chmod is dropped."""
    import os

    old = os.umask(0o000)
    try:
        log = AuditLog(directory=tmp_path / "audit")
        log.append(_make_entry())
    finally:
        os.umask(old)

    assert _mode(tmp_path / "audit") & 0o077 == 0, (
        f"umask 000 widened the audit dir to {oct(_mode(tmp_path / 'audit'))}"
    )
    for f in (tmp_path / "audit").glob("audit-*.jsonl"):
        assert _mode(f) & 0o077 == 0, (
            f"umask 000 widened {f.name} to {oct(_mode(f))}"
        )


def test_an_existing_loose_audit_log_is_tightened(tmp_path):
    """THE CASE THAT MATTERS ON A HOST THAT HAS ALREADY RUN. Fixing only
    newly created paths would leave the measured 0775 directory and its 0664
    files exactly as they are -- the finding would be closed in the code and
    open on disk. So an upgrade must repair what it finds.

    This is also why the fix cannot rely on `os.open`'s mode argument alone:
    that applies only when the file is CREATED."""
    import os

    d = tmp_path / "audit"
    d.mkdir()
    d.chmod(0o775)
    log = AuditLog(directory=d)
    # A file left behind by an older version, at the mode that was measured.
    stale = d / f"audit-{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.jsonl"
    stale.write_text('{"old":"entry"}\n')
    stale.chmod(0o664)

    log.append(_make_entry())

    assert _mode(d) & 0o077 == 0, (
        f"an existing 0775 audit dir was left at {oct(_mode(d))}"
    )
    assert _mode(stale) & 0o077 == 0, (
        f"an existing 0664 audit file was left at {oct(_mode(stale))}"
    )
    # And the repair must not have destroyed the existing trail.
    assert '{"old":"entry"}' in stale.read_text(), (
        "tightening the mode truncated the existing audit trail"
    )
