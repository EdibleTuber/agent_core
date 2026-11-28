"""AuditLog — append-only JSONL with daily rotation.

Per-project; the consuming application chooses the directory and PARE
creates one AuditLog per active project. The path is deliberately not
named here: it belongs to the caller, and an earlier version of this
docstring named one PARE had stopped using.

PERMISSIONS ARE PART OF THE CONTRACT. This file is the tamper-evidence
trail, so the directory and every daily file are owner-only (0o700/0o600)
and an existing looser one is TIGHTENED on open -- see `_OWNER_ONLY_*` and
`__init__` below.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path

from agent_core.workers.types import AuditEntry

logger = logging.getLogger(__name__)

# Mirrors CaptureStore.open (agent_core/capture/store.py:91-94), which
# already does exactly this for the capture store. The audit log holds the
# same class of data AND is the evidentiary record, so it had no business
# being the looser of the two.
_OWNER_ONLY_DIR = 0o700
_OWNER_ONLY_FILE = 0o600


def _today_utc() -> str:
    """Return UTC date in YYYY-MM-DD format. Monkeypatched in tests."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class AuditLog:
    """Append-only JSONL audit log writer with date-based rotation."""

    def __init__(self, directory: Path | str) -> None:
        self._directory = Path(directory)
        # `mode=` AND `chmod`, and the reason is `exist_ok=True`, NOT
        # the umask. MEASURED: a umask only ever clears bits, so
        # mkdir(mode=0o700) comes out 0o700 under umask 000, 022 and
        # 077 alike -- it can be narrowed, never widened. (The absent
        # mode= is what produced the audited host's 0o775: the default
        # 0o777 masked by its umask of 0o2.)
        #
        # What mode= cannot do is fix a directory that is ALREADY
        # there, which `exist_ok=True` quietly accepts at whatever mode
        # it has -- and on any host that has run a looser version, that
        # is exactly the case. Without the chmod the finding would be
        # closed in the code and still open on disk.
        #
        # So do not "simplify" this by dropping the chmod on the
        # grounds that mode= covers it. It does not cover the only case
        # that currently exists.
        self._directory.mkdir(parents=True, exist_ok=True, mode=_OWNER_ONLY_DIR)
        self._directory.chmod(_OWNER_ONLY_DIR)
        self._tighten_existing_logs()

    def _tighten_existing_logs(self) -> None:
        """Repair the mode of day-files an older version left behind.

        `append` fchmods only the file it is writing, which is only ever
        TODAY's -- so without this every earlier day's file kept the
        0o664 it was created with, and the historical trail is precisely
        what an auditor reconstructs from. The exposure would have
        survived the fix for all of the log except the current day.

        Construction is the right place: an AuditLog is built once per
        project per process start, so this is one chmod per existing
        day-file at startup rather than per append.

        A file that cannot be chmod-ed is a complaint, not a failure to
        start. Refusing to construct would turn a permissions finding
        into an outage, and losing the ability to audit at all is worse
        than one stale mode -- so the loop carries on and the operator
        gets a warning naming the file.
        """
        try:
            existing = sorted(self._directory.glob("audit-*.jsonl"))
        except OSError:
            logger.warning("could not list %s to check audit log permissions",
                           self._directory, exc_info=True)
            return
        for path in existing:
            try:
                if path.stat().st_mode & 0o077:
                    path.chmod(_OWNER_ONLY_FILE)
            except OSError:
                logger.warning(
                    "could not tighten permissions on %s; it stays readable or "
                    "writable beyond its owner", path, exc_info=True,
                )

    def append(self, entry: AuditEntry) -> None:
        """Append one entry to today's log file, owner-readable only."""
        path = self._directory / f"audit-{_today_utc()}.jsonl"
        # os.open rather than path.open: it sets the mode AT CREATION, so a
        # new day's file is never briefly group-writable between being
        # created and being chmod-ed. O_APPEND keeps the append-only
        # guarantee this class exists for.
        fd = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            _OWNER_ONLY_FILE,
        )
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            # fchmod, not chmod: the mode above applies only when os.open
            # CREATED the file, so a file left behind by an older version
            # still needs repairing. Doing it on the descriptor repairs it
            # without a second path lookup, and so cannot be redirected
            # between the open and the chmod. Unconditional because
            # `append` already pays an open and a close per entry, which
            # makes one more syscall irrelevant, and because a stat to
            # decide would cost about the same as the chmod it saves.
            os.fchmod(f.fileno(), _OWNER_ONLY_FILE)
            f.write(entry.model_dump_json())
            f.write("\n")
