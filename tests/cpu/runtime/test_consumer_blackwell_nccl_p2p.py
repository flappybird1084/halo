#!/usr/bin/env python
"""SM12x lifts the image's NVLink-only NCCL P2P level only when the peer-copy probe and the NCCL reduce-scatter check
pass; other GPUs, a failed, slow, hung or peerless probe, and launcher-set levels other than NVL keep NCCL's setting.
The node's result file is named for one launch and removed by its last reader."""

import json
import os
import subprocess
import sys
import time

import pytest

from halo.runtime import nccl_p2p
from halo.runtime.nccl_p2p import (
    NCCL_P2P_COLLECTIVE_CHECK_ENV,
    P2P_MIN_PEER_COPY_GBPS,
    P2P_MIN_REDUCE_SCATTER_GBPS,
    ensure_consumer_blackwell_nccl_p2p,
    p2p_passes,
)

FAST_COPY = P2P_MIN_PEER_COPY_GBPS + 30
FAST_NCCL = P2P_MIN_REDUCE_SCATTER_GBPS + 20


@pytest.fixture
def sm12x(monkeypatch):
    monkeypatch.setenv("NCCL_P2P_LEVEL", "NVL")
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "run")
    monkeypatch.delenv(nccl_p2p.NCCL_P2P_PROBE_ENV, raising=False)
    monkeypatch.delenv(NCCL_P2P_COLLECTIVE_CHECK_ENV, raising=False)
    monkeypatch.setattr(nccl_p2p, "is_consumer_blackwell_gpu", lambda: True)
    return monkeypatch


def _probe(monkeypatch, result):
    calls = []
    monkeypatch.setattr(nccl_p2p, "_node_probe_result", lambda: calls.append(1) or result)
    return calls


def test_a_passing_probe_lifts_the_nvlink_only_level(sm12x):
    _probe(sm12x, {"gbps": FAST_COPY, "reduce_scatter_gbps": FAST_NCCL})
    ensure_consumer_blackwell_nccl_p2p()
    assert os.environ["NCCL_P2P_LEVEL"] == "SYS"


@pytest.mark.parametrize(
    "result",
    [
        None,
        {"gbps": None},
        {"gbps": P2P_MIN_PEER_COPY_GBPS / 4},
        # Copies pass but NCCL's direct loads crawl, or its check failed or hung.
        {"gbps": FAST_COPY, "reduce_scatter_gbps": P2P_MIN_REDUCE_SCATTER_GBPS / 10},
        {"gbps": FAST_COPY, "reduce_scatter_gbps": None},
        # The check is on but its result is missing.
        {"gbps": FAST_COPY},
    ],
)
def test_a_slow_failed_or_peerless_probe_keeps_nvl(sm12x, result):
    _probe(sm12x, result)
    ensure_consumer_blackwell_nccl_p2p()
    assert os.environ["NCCL_P2P_LEVEL"] == "NVL"


def test_the_copy_probe_alone_decides_with_the_nccl_check_off(sm12x):
    sm12x.setenv(NCCL_P2P_COLLECTIVE_CHECK_ENV, "0")
    assert p2p_passes({"gbps": FAST_COPY})
    assert not p2p_passes({"gbps": P2P_MIN_PEER_COPY_GBPS / 4})


def test_another_launcher_level_wins_without_probing(sm12x):
    sm12x.setenv("NCCL_P2P_LEVEL", "PIX")
    calls = _probe(sm12x, {"gbps": FAST_COPY, "reduce_scatter_gbps": FAST_NCCL})
    ensure_consumer_blackwell_nccl_p2p()
    assert os.environ["NCCL_P2P_LEVEL"] == "PIX"
    assert not calls


def test_other_gpus_and_the_off_switch_skip_the_probe(sm12x):
    calls = _probe(sm12x, {"gbps": FAST_COPY, "reduce_scatter_gbps": FAST_NCCL})
    sm12x.setattr(nccl_p2p, "is_consumer_blackwell_gpu", lambda: False)
    ensure_consumer_blackwell_nccl_p2p()
    sm12x.setattr(nccl_p2p, "is_consumer_blackwell_gpu", lambda: True)
    sm12x.setenv(nccl_p2p.NCCL_P2P_PROBE_ENV, "0")
    ensure_consumer_blackwell_nccl_p2p()
    assert os.environ["NCCL_P2P_LEVEL"] == "NVL"
    assert not calls


def test_reduce_scatter_bus_bandwidth():
    # 3 x 256 MB over 8 ranks in 0.042 s: each rank moves 7/8 of its buffer per collective.
    assert nccl_p2p.reduce_scatter_bus_gbps(256e6, 8, 0.042) == pytest.approx(3 * 256e6 * 7 / 8 / 0.042 / 1e9)


def _python(code: str) -> list[str]:
    return [sys.executable, "-c", code]


@pytest.mark.parametrize(
    "code",
    [
        "pass",  # exits 0 printing nothing
        "print('not json')",
        "import sys; print('{\"gbps\": 50}'); sys.exit(3)",
        "print('[1, 2]')",
    ],
)
def test_a_broken_probe_process_reads_as_none(code):
    assert nccl_p2p._run_probe(_python(code), timeout=60) is None


def test_the_probe_result_is_its_last_line():
    result = {"gbps": 45.0, "reduce_scatter_gbps": 30.0}
    assert nccl_p2p._run_probe(_python(f"print('warming'); print('{json.dumps(result)}')"), timeout=60) == result


def test_a_hung_probe_is_killed_with_its_workers(tmp_path):
    """The NCCL check's workers are the probe's children: a timeout kills the whole session, not the probe alone."""
    pid_file = tmp_path / "worker.pid"
    code = (
        "import subprocess, sys, time\n"
        "worker = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(worker.pid))\n"
        "time.sleep(120)\n"
    )
    start = time.monotonic()
    assert nccl_p2p._run_probe(_python(code), timeout=3) is None
    assert time.monotonic() - start < 30
    worker = int(pid_file.read_text())
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(worker, 0)
        except ProcessLookupError:
            break
        # A killed child of a killed parent is reaped by init; until then it may linger as a zombie.
        if _is_zombie(worker):
            break
        time.sleep(0.1)
    else:
        pytest.fail(f"the probe's worker {worker} outlived the probe's timeout")


def _is_zombie(pid: int) -> bool:
    try:
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    except OSError:
        return False
    return state.startswith("Z") or not state


def test_the_result_file_names_one_launch(monkeypatch):
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "none")
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "0")
    first = nccl_p2p.probe_result_path()
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "1")
    assert nccl_p2p.probe_result_path() != first
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "0")
    # A recycled agent PID starts at another time.
    monkeypatch.setattr(nccl_p2p, "_agent_start_ticks", lambda pid: "999999")
    assert nccl_p2p.probe_result_path() != first


@pytest.fixture
def node(monkeypatch, tmp_path):
    monkeypatch.setattr(nccl_p2p.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "run")
    monkeypatch.setattr(nccl_p2p, "get_local_world_size", lambda: 3)
    return monkeypatch, tmp_path


def _as_local_rank(monkeypatch, rank):
    monkeypatch.setattr(nccl_p2p, "get_local_rank", lambda: rank)
    return nccl_p2p._node_probe_result()


def test_every_local_rank_reads_rank_zeros_result_and_the_last_removes_it(node):
    monkeypatch, tmp_path = node
    result = {"gbps": FAST_COPY, "reduce_scatter_gbps": FAST_NCCL}
    monkeypatch.setattr(nccl_p2p, "_run_probe", lambda: result)
    assert _as_local_rank(monkeypatch, 0) == result
    assert _as_local_rank(monkeypatch, 1) == result
    assert list(tmp_path.iterdir())  # one sibling has yet to read it
    assert _as_local_rank(monkeypatch, 2) == result
    assert not list(tmp_path.iterdir())


def test_a_probe_that_raises_still_publishes_none(node):
    monkeypatch, tmp_path = node

    def broken():
        raise RuntimeError("probe bug")

    monkeypatch.setattr(nccl_p2p, "_run_probe", broken)
    with pytest.raises(RuntimeError, match="probe bug"):
        _as_local_rank(monkeypatch, 0)
    assert _as_local_rank(monkeypatch, 1) is None


def test_a_lone_local_rank_leaves_no_file(node):
    monkeypatch, tmp_path = node
    monkeypatch.setattr(nccl_p2p, "get_local_world_size", lambda: 1)
    monkeypatch.setattr(nccl_p2p, "_run_probe", lambda: {"gbps": None})
    assert _as_local_rank(monkeypatch, 0) == {"gbps": None}
    assert not list(tmp_path.iterdir())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_a_reader_racing_the_last_ones_removal_does_not_fail(tmp_path, monkeypatch):
    # The last sibling unlinks the count between this rank's append and its size check.
    path = tmp_path / "halo-nccl-p2p-race.json"
    path.write_text(json.dumps({"result": None}))
    count = path.with_name(path.name + ".readers")
    count.write_bytes(b".")
    close = os.close

    def close_then_sibling_unlinks(fd):
        close(fd)
        path.unlink(missing_ok=True)
        count.unlink(missing_ok=True)

    monkeypatch.setattr(nccl_p2p.os, "close", close_then_sibling_unlinks)
    nccl_p2p._release(path, readers=2)
    assert not path.exists() and not count.exists()
