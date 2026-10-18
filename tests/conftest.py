from __future__ import annotations

import pytest

from smc.config import Paths, Settings


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        paths=Paths(
            raw_dir=tmp_path / "raw",
            candles_dir=tmp_path / "candles",
            features_dir=tmp_path / "features",
        )
    )
