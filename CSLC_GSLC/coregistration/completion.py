"""
Completion markers of the steps that are skipped when their outputs already exist.

A marker file holds the fingerprint of everything the outputs depend on (parameters,
and the markers of the inputs): a step is skipped only if its marker exists and matches
the current fingerprint, so that a change of parameters, or an interrupted step, leads
to a recomputation. Outputs are written to a temporary file that is renamed when
complete (atomic_write), and the marker is written last.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path


class StaleOutputsError(RuntimeError):
    """Outputs that a step needs are missing, or were made with other parameters."""


def to_plain(obj):
    """
    Plain (JSON-able) version of obj: dataclasses, objects with attributes (such as the
    KARIOS configuration), dicts, lists and scalars.
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            "__class__": type(obj).__name__,
            **{f.name: to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)},
        }
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    if isinstance(obj, (set, frozenset)):  # no order: sort for a stable fingerprint
        return sorted((to_plain(v) for v in obj), key=lambda v: json.dumps(v, sort_keys=True))
    if hasattr(obj, "__dict__"):
        return {
            "__class__": type(obj).__name__,
            **{k: to_plain(v) for k, v in vars(obj).items() if not k.startswith("_")},
        }
    return str(obj)


def fingerprint(*objs) -> str:
    """Hash of the plain version of objs (stable across runs)."""
    text = json.dumps([to_plain(o) for o in objs], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def read_marker(marker: Path) -> str | None:
    """The fingerprint stored in the marker, None if there is no marker."""
    return marker.read_text() if marker.exists() else None


def is_done(marker: Path, fp: str) -> bool:
    """Whether the step that has this marker was completed with this fingerprint."""
    return read_marker(marker) == fp


def mark_done(marker: Path, fp: str) -> None:
    with atomic_write(marker) as tmp:
        tmp.write_text(fp)


@contextmanager
def atomic_write(path: Path):
    """
    Yield a temporary path to write to, renamed to path when the block completes. If
    the block fails (or the process is killed), path is left untouched.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        yield tmp
        with open(tmp, "rb") as written:  # on disk before it replaces the old file
            os.fsync(written.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
