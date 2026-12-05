"""NCCL PCIe P2P on SM12x (RTX PRO 6000): lift the image's NVLink-only ``NCCL_P2P_LEVEL`` when a timed peer-copy probe
passes, so ring hops stop going through host memory. Run as ``python -m halo.runtime.nccl_p2p`` it prints the probe."""

import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from halo.env import env_flag
from halo.hardware import is_consumer_blackwell_gpu
from halo.runtime.ranks import get_local_rank

logger = logging.getLogger(__name__)

NCCL_P2P_PROBE_ENV = "HALO_NCCL_P2P_PROBE"
# Healthy PCIe Gen5 peer copies measure 50+ GB/s; a host whose P2P path is degraded falls far below.
P2P_MIN_PEER_COPY_GBPS = 20.0
_PROBE_BYTES = 256 << 20
_PROBE_TIMEOUT_S = 180


def measure_min_peer_copy_gbps() -> float | None:
    """Slowest copy bandwidth over every ordered GPU pair the driver grants peer access, or ``None`` with no such
    pair. Creates a context on every visible GPU, so it runs in a throwaway process."""
    n = torch.cuda.device_count()
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j and torch.cuda.can_device_access_peer(i, j)]
    if not pairs:
        return None
    bufs = [torch.empty(_PROBE_BYTES, dtype=torch.uint8, device=f"cuda:{i}") for i in range(n)]
    slowest = float("inf")
    for src, dst in pairs:
        bufs[dst].copy_(bufs[src])
        torch.cuda.synchronize(src)
        torch.cuda.synchronize(dst)
        start = time.perf_counter()
        for _ in range(3):
            bufs[dst].copy_(bufs[src])
        torch.cuda.synchronize(src)
        torch.cuda.synchronize(dst)
        slowest = min(slowest, 3 * _PROBE_BYTES / (time.perf_counter() - start) / 1e9)
    return slowest


def _run_probe() -> float | None:
    out = subprocess.run(
        [sys.executable, "-m", "halo.runtime.nccl_p2p"],
        capture_output=True,
        text=True,
        timeout=_PROBE_TIMEOUT_S,
        check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])["gbps"]


def _node_probe_result() -> float | None:
    """Local rank 0 probes and publishes the result beside its torchrun siblings, keyed by their shared agent process,
    so every rank of the node takes the same NCCL setting. A failed probe reads as ``None``."""
    path = Path(tempfile.gettempdir()) / f"halo-nccl-p2p-{os.getppid()}-{os.environ['TORCHELASTIC_RUN_ID']}.json"
    if get_local_rank() == 0:
        try:
            result = {"gbps": _run_probe()}
        except (subprocess.SubprocessError, OSError, ValueError, KeyError) as exc:
            logger.warning("NCCL P2P probe failed (%s); keeping NCCL_P2P_LEVEL as set.", exc)
            result = {"gbps": None}
        partial = path.with_suffix(".partial")
        partial.write_text(json.dumps(result))
        partial.rename(path)
        return result["gbps"]
    deadline = time.monotonic() + _PROBE_TIMEOUT_S + 30
    while not path.exists():
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"Local rank 0 never published the NCCL P2P probe at {path}. Set {NCCL_P2P_PROBE_ENV}=0 to skip it."
            )
        time.sleep(0.2)
    return json.loads(path.read_text())["gbps"]


def ensure_consumer_blackwell_nccl_p2p() -> None:
    """On SM12x under torchrun, set ``NCCL_P2P_LEVEL=SYS`` when the level is unset or the image's ``NVL`` (which forbids
    P2P on a GPU without NVLink) and every peer pair copies at ``P2P_MIN_PEER_COPY_GBPS`` or more. Call before
    ``init_process_group``; any other launcher-set level wins."""
    if not is_consumer_blackwell_gpu() or not env_flag(NCCL_P2P_PROBE_ENV, True):
        return
    if os.environ.get("NCCL_P2P_LEVEL", "NVL") != "NVL" or "TORCHELASTIC_RUN_ID" not in os.environ:
        return
    gbps = _node_probe_result()
    enable = gbps is not None and gbps >= P2P_MIN_PEER_COPY_GBPS
    if enable:
        os.environ["NCCL_P2P_LEVEL"] = "SYS"
    if get_local_rank() == 0:
        logger.info(
            "NCCL P2P probe: slowest peer copy %s GB/s, P2P %s", gbps and round(gbps, 1), "on" if enable else "off"
        )


if __name__ == "__main__":
    sys.stdout.write(json.dumps({"gbps": measure_min_peer_copy_gbps()}) + "\n")
