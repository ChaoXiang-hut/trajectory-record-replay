"""Robustness regressions for storage and record rebuilding."""

from __future__ import annotations

import pytest

from uni_agent_replay.models import RunMeta, _from


def test_missing_stored_field_raises_value_error() -> None:
    # A truncated record must surface as ValueError (load paths only catch
    # ValueError), not as a bare TypeError from the dataclass constructor.
    with pytest.raises(ValueError, match="RunMeta"):
        _from(RunMeta, {})
