"""Phase 1-9 are locked: their source, settings, documentation and tests must not change.

`phase10_frozen.json` holds the SHA-256 of every such file as it was when Phase 9 was locked.
`src/smc/cli.py` and `README.md` are left out because later phases extend them additively;
stored data is checked outside the test suite because new candles are added over time.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
FROZEN = json.loads((HERE / "phase10_frozen.json").read_text(encoding="utf-8"))

PHASE_10 = ("src/smc/datasets/", "src/smc/analysis/phase10.py", "docs/phase10.md",
            "tests/phase10/", "tests/phase10_helpers.py")
EXTENDED_LATER = ("src/smc/cli.py",)


def locked_files() -> list[str]:
    found = []
    for pattern in ("src/smc/**/*.py", "config/*.yaml", "docs/*.md", "tests/**/*.py"):
        found += [path.relative_to(ROOT).as_posix() for path in ROOT.glob(pattern)]
    return sorted(
        name for name in found
        if not name.startswith(PHASE_10) and name not in EXTENDED_LATER
    )


def digest(name: str) -> str:
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def test_no_locked_file_was_changed_added_or_removed():
    expected = FROZEN["locked_files"]
    assert len(expected) > 60
    assert locked_files() == sorted(expected)
    changed = [name for name in expected if digest(name) != expected[name]]
    assert changed == []


def test_the_locked_set_covers_every_earlier_phase():
    names = set(FROZEN["locked_files"])
    for name in (
        "src/smc/ingest/pipeline.py", "src/smc/store/parquet.py", "src/smc/features/swings.py",
        "src/smc/features/structure.py", "src/smc/features/liquidity.py",
        "src/smc/features/fvg.py", "src/smc/features/ob.py", "src/smc/features/setups.py",
        "src/smc/backtest/engine.py", "src/smc/backtest/execution.py",
        "src/smc/analysis/phase9.py", "src/smc/analysis/report.py", "config/settings.yaml",
        "config/backtest.yaml", "docs/setups.md", "docs/backtest.md", "docs/analysis.md",
        "tests/features/test_setups.py", "tests/backtest_helpers.py",
        "tests/analysis/test_phase9.py",
    ):
        assert name in names, name
    assert not any(name.startswith(PHASE_10) for name in names)
