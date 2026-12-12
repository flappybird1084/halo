"""NCCL PCIe P2P on SM12x (RTX PRO 6000): lift the image's NVLink-only ``NCCL_P2P_LEVEL`` when a timed probe passes, so
ring hops stop going through host memory. The probe times a peer copy over every GPU pair and then, as NCCL itself
runs it, a reduce-scatter at ``NCCL_P2P_LEVEL=SYS``: some hosts copy at full speed yet run NCCL's direct P2P loads
far slower than its host-memory path. Run as ``python -m halo.runtime.nccl_p2p`` it prints the probe."""

import json
import logging
import multiprocessing
import os
import queue
import signal
import subprocess
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from halo.env import env_flag
from halo.hardware import is_consumer_blackwell_gpu
from halo.runtime.ranks import get_local_rank, get_local_world_size

logger = logging.getLogger(__name__)

NCCL_P2P_PROBE_ENV = "HALO_NCCL_P2P_PROBE"
# ``0`` keeps the peer-copy probe alone, without the NCCL reduce-scatter.
NCCL_P2P_COLLECTIVE_CHECK_ENV = "HALO_NCCL_P2P_COLLECTIVE_CHECK"
# Healthy PCIe Gen5 peer copies measure 50+ GB/s; a host whose P2P path is degraded falls far below.
P2P_MIN_PEER_COPY_GBPS = 20.0
# Reduce-scatter bus bandwidth P2P must reach. Measured on these nodes: healthy P2P 23-46 GB/s; NCCL's host-memory
# path ~12.5 GB/s, up to 19 GB/s on one host. Below 20 the host path can be as fast, so P2P is not worth keeping.
P2P_MIN_REDUCE_SCATTER_GBPS = 20.0
_PROBE_BYTES = 256 << 20
_PROBE_TIMEOUT_S = 180
# Cap on the NCCL check's workers, inside the probe's own timeout.
_COLLECTIVE_TIMEOUT_S = 120
_COLLECTIVE_ITERS = 3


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
    del bufs
    torch.cuda.empty_cache()
    return slowest


def _reduce_scatter_worker(rank: int, world: int, store_path: str, results) -> None:
    """One GPU of :func:`measure_p2p_reduce_scatter_gbps`: puts ``(rank, seconds for the timed reduce-scatters)``."""
    os.environ["NCCL_P2P_LEVEL"] = "SYS"
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        store=dist.FileStore(store_path, world),
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=_COLLECTIVE_TIMEOUT_S),
        device_id=torch.device("cuda", rank),
    )
    numel = (_PROBE_BYTES // 2) // world * world
    send = torch.ones(numel, dtype=torch.bfloat16, device="cuda")
    recv = torch.empty(numel // world, dtype=torch.bfloat16, device="cuda")
    dist.reduce_scatter_tensor(recv, send)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(_COLLECTIVE_ITERS):
        dist.reduce_scatter_tensor(recv, send)
    torch.cuda.synchronize()
    results.put((rank, time.perf_counter() - start))
    dist.destroy_process_group()


def reduce_scatter_bus_gbps(numel_bytes: int, world: int, seconds: float, iters: int = _COLLECTIVE_ITERS) -> float:
    """NCCL's bus bandwidth of ``iters`` reduce-scatters of ``numel_bytes`` per rank in ``seconds``."""
    return iters * numel_bytes * (world - 1) / world / seconds / 1e9


def measure_p2p_reduce_scatter_gbps() -> float | None:
    """Bus bandwidth of a bf16 reduce-scatter over every visible GPU at ``NCCL_P2P_LEVEL=SYS``, one spawned process per
    GPU, or ``None`` when a worker fails or misses :data:`_COLLECTIVE_TIMEOUT_S`. The slowest rank sets it."""
    world = torch.cuda.device_count()
    if world < 2:
        return None
    ctx = multiprocessing.get_context("spawn")
    results = ctx.Queue()
    with tempfile.TemporaryDirectory(prefix="halo-nccl-p2p-") as scratch:
        workers = [
            ctx.Process(target=_reduce_scatter_worker, args=(rank, world, f"{scratch}/store", results), daemon=True)
            for rank in range(world)
        ]
        for worker in workers:
            worker.start()
        deadline = time.monotonic() + _COLLECTIVE_TIMEOUT_S
        seconds = {}
        while len(seconds) < world and time.monotonic() < deadline:
            try:
                rank, elapsed = results.get(timeout=max(0.1, min(1.0, deadline - time.monotonic())))
                seconds[rank] = elapsed
            except queue.Empty:
                if any(worker.exitcode not in (None, 0) for worker in workers):
                    break
        for worker in workers:
            worker.join(timeout=max(0.0, deadline - time.monotonic()))
            if worker.is_alive():
                worker.kill()
    if len(seconds) < world:
        return None
    numel_bytes = (_PROBE_BYTES // 2) // world * world * 2
    return reduce_scatter_bus_gbps(numel_bytes, world, max(seconds.values()))


def probe() -> dict:
    """The peer-copy probe and, when it passes and :data:`NCCL_P2P_COLLECTIVE_CHECK_ENV` is on, the NCCL check."""
    gbps = measure_min_peer_copy_gbps()
    result: dict = {"gbps": gbps}
    if gbps is not None and gbps >= P2P_MIN_PEER_COPY_GBPS and env_flag(NCCL_P2P_COLLECTIVE_CHECK_ENV, True):
        result["reduce_scatter_gbps"] = measure_p2p_reduce_scatter_gbps()
    return result


def p2p_passes(result: dict | None) -> bool:
    """Whether a probe result lifts the level: the copies pass and so does the NCCL check, unless it was skipped."""
    if not result or result.get("gbps") is None or result["gbps"] < P2P_MIN_PEER_COPY_GBPS:
        return False
    if "reduce_scatter_gbps" not in result:
        return not env_flag(NCCL_P2P_COLLECTIVE_CHECK_ENV, True)
    collective = result["reduce_scatter_gbps"]
    return collective is not None and collective >= P2P_MIN_REDUCE_SCATTER_GBPS


def _run_probe(command: list[str] | None = None, timeout: float = _PROBE_TIMEOUT_S) -> dict | None:
    """Run the probe in its own session and kill the whole group, the NCCL workers included, past ``timeout``.
    ``None`` for any failure or a timeout."""
    command = command or [sys.executable, "-m", "halo.runtime.nccl_p2p"]
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        logger.warning("NCCL P2P probe passed %.0f s and was killed; keeping NCCL_P2P_LEVEL as set.", timeout)
        return None
    lines = stdout.strip().splitlines()
    if process.returncode != 0 or not lines:
        logger.warning(
            "NCCL P2P probe exited %s (%s); keeping NCCL_P2P_LEVEL as set.", process.returncode, stderr.strip()[-500:]
        )
        return None
    try:
        result = json.loads(lines[-1])
    except ValueError:
        return None
    return result if isinstance(result, dict) else None


def _agent_start_ticks(pid: int) -> str:
    """The start time of ``pid`` in clock ticks since boot (Linux), so a recycled agent PID never names the same file."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return "0"
    fields = stat[stat.rfind(")") + 2 :].split()
    return fields[19] if len(fields) > 19 else "0"


def probe_result_path() -> Path:
    """The node's probe file, named for this launch alone: the torchrun agent (every local rank's parent) by PID and
    start time, the run ID and the restart."""
    agent = os.getppid()
    key = "-".join(
        (
            str(agent),
            _agent_start_ticks(agent),
            os.environ.get("TORCHELASTIC_RUN_ID", "none"),
            os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"),
        )
    )
    return Path(tempfile.gettempdir()) / f"halo-nccl-p2p-{key}.json"


def _release(path: Path, readers: int) -> None:
    """Count this rank's read; the last of the ``readers`` removes the file and the count."""
    count = path.with_name(path.name + ".readers")
    fd = os.open(count, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, b".")
        # Sized through the open descriptor: a sibling that saw the last read may already have unlinked the path.
        seen = os.fstat(fd).st_size
    finally:
        os.close(fd)
    if seen >= readers:
        path.unlink(missing_ok=True)
        count.unlink(missing_ok=True)


def _node_probe_result() -> dict | None:
    """Local rank 0 probes and publishes the result to its torchrun siblings, so every rank of the node takes the same
    NCCL setting; the last sibling to read it removes it. A failed probe reads as ``None``."""
    readers = get_local_world_size() - 1
    path = probe_result_path()
    if get_local_rank() == 0:
        result = None
        try:
            result = _run_probe()
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("NCCL P2P probe failed (%s); keeping NCCL_P2P_LEVEL as set.", exc)
        finally:
            # Even when the probe raises, so no sibling waits out its deadline.
            if readers > 0:
                partial = path.with_name(path.name + ".partial")
                partial.write_text(json.dumps({"result": result}))
                partial.rename(path)
        return result
    deadline = time.monotonic() + _PROBE_TIMEOUT_S + 30
    while not path.exists():
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"Local rank 0 never published the NCCL P2P probe at {path}. Set {NCCL_P2P_PROBE_ENV}=0 to skip it."
            )
        time.sleep(0.2)
    result = json.loads(path.read_text())["result"]
    _release(path, readers)
    return result


def ensure_consumer_blackwell_nccl_p2p() -> None:
    """On SM12x under torchrun, set ``NCCL_P2P_LEVEL=SYS`` when the level is unset or the image's ``NVL`` (which forbids
    P2P on a GPU without NVLink) and the probe passes (:func:`p2p_passes`). Call before ``init_process_group``; any
    other launcher-set level wins."""
    if not is_consumer_blackwell_gpu() or not env_flag(NCCL_P2P_PROBE_ENV, True):
        return
    if os.environ.get("NCCL_P2P_LEVEL", "NVL") != "NVL" or "TORCHELASTIC_RUN_ID" not in os.environ:
        return
    result = _node_probe_result()
    enable = p2p_passes(result)
    if enable:
        os.environ["NCCL_P2P_LEVEL"] = "SYS"
    if get_local_rank() == 0:
        logger.info("NCCL P2P probe: %s, P2P %s", result, "on" if enable else "off")


if __name__ == "__main__":
    sys.stdout.write(json.dumps(probe()) + "\n")
