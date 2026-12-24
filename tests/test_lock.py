"""An analysis section must be locked once and stay unchanged."""
import pytest

from sameteacher.core.lock import LockError, verify_lock, write_lock


def test_a_section_must_be_locked_and_unchanged(tmp_path):
    cfg = {"analysis": {"threshold": 0.5}}
    with pytest.raises(LockError, match="not locked"):
        verify_lock(cfg, tmp_path, "analysis")
    write_lock(cfg, tmp_path, "analysis")
    verify_lock(cfg, tmp_path, "analysis")
    with pytest.raises(LockError, match="already locked"):
        write_lock(cfg, tmp_path, "analysis")
    with pytest.raises(LockError, match="changed after locking"):
        verify_lock({"analysis": {"threshold": 0.4}}, tmp_path, "analysis")
