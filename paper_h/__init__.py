"""Paper H: Pre-Label Shift Decomposition & SURE Risk-Controlled Calibration Transfer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROTOCOL_VERSION = "paper_h_v1.0"
PROJECT_ROOT = Path("/Users/hungpham/2026/Repro/paper_H_safe_transfer_gate_2026-12-06")
REPRO_ROOT = Path("/Users/hungpham/2026/Repro")

PROBE_DRAWS = (101, 102, 103)
PROBE_BUDGETS = (3, 5, 10)

CODE_FILES = (
    "__init__.py",
    "prepare_tasks.py",
    "methods.py",
    "run_paper_h.py",
    "score_paper_h.py",
    "stage4_synthetic_sanity.py",
    "test_paper_h.py",
)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def derive_int_seed(*tokens) -> int:
    msg = "::".join(str(t) for t in tokens).encode("utf-8")
    return int.from_bytes(hashlib.sha256(msg).digest()[:4], "big")


def compute_code_hashes(pkg_dir: Path) -> dict[str, str]:
    pkg = Path(pkg_dir)
    return {fn: file_sha256(pkg / fn) for fn in CODE_FILES}


def write_json(path: Path, payload: dict) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return file_sha256(path)
