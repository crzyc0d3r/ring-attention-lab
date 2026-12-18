"""Single-head attention with stationary queries and circulating key/value pairs."""

import multiprocessing as mp
from dataclasses import dataclass
from queue import Empty

import numpy as np


@dataclass
class Packet:
    owner: int
    start: int
    keys: np.ndarray
    values: np.ndarray


@dataclass
class Step:
    owner: int
    skipped: bool
    maximum: float
    normalizer: float
    first_value: float


def dense(q, k, v, *, causal=False):
    """Reference for small inputs only. Materializes the whole score matrix."""
    scores = (q @ k.T) / np.sqrt(q.shape[1])
    if causal:
        scores[np.triu_indices(len(q), 1)] = -np.inf
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    return (weights / weights.sum(axis=1, keepdims=True)) @ v


def _merge(q, start, packet, state, causal, tile):
    maximum, denominator, numerator = state
    scale = 1 / np.sqrt(q.shape[1])
    for i in range(0, len(q), tile):
        rows = slice(i, i + tile)
        q_pos = start + i + np.arange(len(q[rows]))
        for j in range(0, len(packet.keys), tile):
            if causal and packet.start + j > q_pos[-1]:
                break
            cols = slice(j, j + tile)
            scores = (q[rows] @ packet.keys[cols].T) * scale
            if causal:
                k_pos = packet.start + j + np.arange(scores.shape[1])
                scores[k_pos[None, :] > q_pos[:, None]] = -np.inf

            # Our own first tile includes the first key, visible to every query.
            # A later fully masked row therefore has a finite running maximum.
            new_max = np.maximum(maximum[rows], scores.max(axis=1))
            correction = np.exp(maximum[rows] - new_max)
            weights = np.exp(scores - new_max[:, None])
            denominator[rows] *= correction
            denominator[rows] += weights.sum(axis=1)
            numerator[rows] *= correction[:, None]
            numerator[rows] += weights @ packet.values[cols]
            maximum[rows] = new_max


def _rank(q, start, value_width, packets, causal, tile):
    maximum = np.full(len(q), -np.inf)
    denominator = np.zeros(len(q))
    numerator = np.zeros((len(q), value_width))
    trace = []
    for packet in packets:
        skip = causal and packet.start >= start + len(q)
        if not skip:
            _merge(q, start, packet, (maximum, denominator, numerator), causal, tile)
        # Record the last query's running state for inspection.
        trace.append(Step(packet.owner, skip, float(maximum[-1]), float(denominator[-1]),
                          float(numerator[-1, 0] / denominator[-1])))
    return numerator / denominator[:, None], trace


def _circulate(packet, count, inbox, outbox):
    for turn in range(count):
        if turn + 1 < count:
            # The queue's feeder thread serializes this immutable payload.
            outbox.put(packet, timeout=30)
        yield packet
        if turn + 1 < count:
            packet = inbox.get(timeout=30)


def _worker(q, packet, ranks, inbox, outbox, results, causal, tile):
    rank, start, width = packet.owner, packet.start, packet.values.shape[1]
    stream = _circulate(packet, ranks, inbox, outbox)
    del packet
    output, trace = _rank(q, start, width, stream, causal, tile)
    results.put((rank, output, trace))


def _parallel(queries, packets, causal, tile):
    ctx = mp.get_context("spawn")
    count = len(queries)
    inputs = [ctx.Queue(maxsize=1) for _ in queries]
    results = ctx.Queue()
    workers = []
    received = {}
    try:
        for r, q in enumerate(queries):
            worker = ctx.Process(target=_worker, args=(
                q, packets[r], count, inputs[r], inputs[(r + 1) % count],
                results, causal, tile,
            ))
            worker.start()
            workers.append(worker)
        for _ in workers:
            try:
                rank, output, trace = results.get(timeout=45)
            except Empty as exc:
                raise RuntimeError(f"Rank timeout. Exit codes {[w.exitcode for w in workers]}") from exc
            received[rank] = output, trace
        for worker in workers:
            worker.join(timeout=10)
            if worker.exitcode != 0:
                raise RuntimeError(f"Rank exited abnormally ({worker.exitcode})")
        return [received[r] for r in range(count)]
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()
        for channel in [*inputs, results]:
            channel.close()


def ring(q, k, v, *, ranks=4, causal=False, tile=64, processes=False):
    """Return (output, traces by rank). Each input has one row per token."""
    q, k, v = (np.asarray(x, dtype=np.float64) for x in (q, k, v))
    if any(x.ndim != 2 or not x.size or not np.isfinite(x).all() for x in (q, k, v)):
        raise ValueError("Provide nonempty, finite two-dimensional arrays")
    if q.shape != k.shape or len(q) != len(v):
        raise ValueError("Expected Q and K of shape (n, d) and V of shape (n, dv)")
    if not isinstance(ranks, int) or not 1 <= ranks <= len(q):
        raise ValueError("Choose one to n ranks")
    if not isinstance(tile, int) or tile < 1:
        raise ValueError("Tile size must be a positive integer")

    queries = np.array_split(q, ranks)
    packets = []
    start = 0
    for r, (keys, values) in enumerate(zip(np.array_split(k, ranks), np.array_split(v, ranks))):
        packets.append(Packet(r, start, keys, values))
        start += len(keys)

    if processes:
        parts = _parallel(queries, packets, causal, tile)
    else:
        parts = []
        for r, local_q in enumerate(queries):
            stream = (packets[(r - turn) % ranks] for turn in range(ranks))
            parts.append(_rank(local_q, packets[r].start, v.shape[1], stream, causal, tile))
    outputs, traces = zip(*parts)
    return np.concatenate(outputs), traces
