#!/usr/bin/env python
"""SM12x lifts the image's NVLink-only NCCL P2P level only when the peer-copy probe passes; other GPUs, a failed or
slow probe, and launcher-set levels other than NVL keep NCCL's setting."""

import os

import pytest

from halo.runtime import nccl_p2p
from halo.runtime.nccl_p2p import P2P_MIN_PEER_COPY_GBPS, ensure_consumer_blackwell_nccl_p2p


@pytest.fixture
def sm12x(monkeypatch):
    monkeypatch.setenv("NCCL_P2P_LEVEL", "NVL")
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "run")
    monkeypatch.delenv(nccl_p2p.NCCL_P2P_PROBE_ENV, raising=False)
    monkeypatch.setattr(nccl_p2p, "is_consumer_blackwell_gpu", lambda: True)
    return monkeypatch


def _probe(monkeypatch, gbps):
    calls = []
    monkeypatch.setattr(nccl_p2p, "_node_probe_result", lambda: calls.append(1) or gbps)
    return calls


def test_a_passing_probe_lifts_the_nvlink_only_level(sm12x):
    _probe(sm12x, P2P_MIN_PEER_COPY_GBPS + 30)
    ensure_consumer_blackwell_nccl_p2p()
    assert os.environ["NCCL_P2P_LEVEL"] == "SYS"


@pytest.mark.parametrize("gbps", [None, P2P_MIN_PEER_COPY_GBPS / 4])
def test_a_slow_failed_or_peerless_probe_keeps_nvl(sm12x, gbps):
    _probe(sm12x, gbps)
    ensure_consumer_blackwell_nccl_p2p()
    assert os.environ["NCCL_P2P_LEVEL"] == "NVL"


def test_another_launcher_level_wins_without_probing(sm12x):
    sm12x.setenv("NCCL_P2P_LEVEL", "PIX")
    calls = _probe(sm12x, 100.0)
    ensure_consumer_blackwell_nccl_p2p()
    assert os.environ["NCCL_P2P_LEVEL"] == "PIX"
    assert not calls


def test_other_gpus_and_the_off_switch_skip_the_probe(sm12x):
    calls = _probe(sm12x, 100.0)
    sm12x.setattr(nccl_p2p, "is_consumer_blackwell_gpu", lambda: False)
    ensure_consumer_blackwell_nccl_p2p()
    sm12x.setattr(nccl_p2p, "is_consumer_blackwell_gpu", lambda: True)
    sm12x.setenv(nccl_p2p.NCCL_P2P_PROBE_ENV, "0")
    ensure_consumer_blackwell_nccl_p2p()
    assert os.environ["NCCL_P2P_LEVEL"] == "NVL"
    assert not calls


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
