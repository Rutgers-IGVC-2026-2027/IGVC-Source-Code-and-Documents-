import pytest

from shadow_policy import Shadow


def test_absent_passive_weights_disable_only_diagnostics(tmp_path):
    shadow = Shadow(tmp_path / "absent.npz")
    assert shadow.observe(None, 0, 0, 0, 0) == {
        "available": False,
        "reason": "weights_missing",
    }


def test_corrupt_weights_remain_visible(tmp_path):
    weights = tmp_path / "actor.npz"
    weights.write_bytes(b"invalid")
    with pytest.raises(ValueError):
        Shadow(weights)
