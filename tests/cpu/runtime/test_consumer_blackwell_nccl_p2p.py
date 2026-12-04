#!/usr/bin/env python
"""SM12x boxes get NCCL's PCIe P2P settings before the process group comes up; other GPUs and launcher-set levels
other than NVL are left alone."""

import os

import pytest

from halo.runtime import process_group
from halo.runtime.process_group import _ensure_consumer_blackwell_nccl_p2p


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv("NCCL_P2P_LEVEL", raising=False)
    monkeypatch.delenv("NCCL_P2P_READ_ENABLE", raising=False)
    return monkeypatch


def test_consumer_blackwell_turns_on_p2p_at_system_distance(clean_env):
    clean_env.setattr(process_group, "is_consumer_blackwell_gpu", lambda: True)
    _ensure_consumer_blackwell_nccl_p2p()
    assert os.environ["NCCL_P2P_LEVEL"] == "SYS"
    assert os.environ["NCCL_P2P_READ_ENABLE"] == "1"


def test_the_images_nvlink_only_level_is_lifted(clean_env):
    """NVL forbids P2P on a GPU with no NVLink, so the image default would keep every hop in host memory."""
    clean_env.setattr(process_group, "is_consumer_blackwell_gpu", lambda: True)
    clean_env.setenv("NCCL_P2P_LEVEL", "NVL")
    _ensure_consumer_blackwell_nccl_p2p()

    assert os.environ["NCCL_P2P_LEVEL"] == "SYS"


def test_another_launcher_level_wins(clean_env):
    clean_env.setattr(process_group, "is_consumer_blackwell_gpu", lambda: True)
    clean_env.setenv("NCCL_P2P_LEVEL", "PIX")
    _ensure_consumer_blackwell_nccl_p2p()
    assert os.environ["NCCL_P2P_LEVEL"] == "PIX"


def test_other_gpus_keep_nccl_defaults(clean_env):
    clean_env.setattr(process_group, "is_consumer_blackwell_gpu", lambda: False)
    _ensure_consumer_blackwell_nccl_p2p()
    assert "NCCL_P2P_LEVEL" not in os.environ
    assert "NCCL_P2P_READ_ENABLE" not in os.environ


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
