"""Show the effect of one cross-boundary token pair on a single attention head."""

import argparse

import numpy as np

from ring import dense, ring


def boundary_example(n, ranks, seed):
    rng = np.random.default_rng(seed)
    q, k, v = rng.standard_normal((3, n, 16))
    york = (n + ranks - 1) // ranks
    new = york - 1
    # Engineer two reciprocal attention scores of 6, with all competing scores 0.
    q[[new, york]] = 0
    q[new, 0] = q[york, 1] = 4
    k[:, :2] = 0
    k[york, 0] = k[new, 1] = 6
    # Marker channels expose the weights on York and New through the actual output.
    v[:, :2] = 0
    v[york, 0] = v[new, 1] = 1
    return q, k, v, new, york


def compare(q, k, v, new, york, *, ranks, causal, tile, processes):
    result, traces = ring(q, k, v, ranks=ranks, causal=causal, tile=tile, processes=processes)
    reference = dense(q, k, v, causal=causal)
    chunks = (np.array_split(x, ranks) for x in (q, k, v))
    isolated = np.concatenate([dense(*part, causal=causal) for part in zip(*chunks)])
    np.testing.assert_allclose(result, reference, atol=1e-12, rtol=1e-12)
    print("\nCausal" if causal else "\nBidirectional")
    print("Trace for the last query on rank 1")
    print("Round     KV     Action      Max   Normalizer    New -> York")
    for turn, step in enumerate(traces[0], start=1):
        action = "skip" if step.skipped else "score"
        print(f"  {turn:>3}     {step.owner + 1:>2}     {action:<5}    {step.maximum:>5.1f}"
              f"   {step.normalizer:>10.4f}    {step.first_value:>11.3%}")
    print("              New -> York   York -> New   Max abs error vs dense")
    for label, out in [("Isolated", isolated), ("Ring", result), ("Dense", reference)]:
        error = np.max(np.abs(out - reference))
        print(f"{label:<12}  {out[new, 0]:>11.3%}   {out[york, 1]:>11.3%}   {error:>12.3g}")
    skipped = sum(s.skipped for trace in traces for s in trace)
    print(f"Skipped {skipped} of {ranks**2} block pairs. Dense comparison passed.")


def kv_bytes(tokens, width):
    """Storage of two fp16 matrices, excluding scores and runtime overhead."""
    return 2 * tokens * width * 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processes", action="store_true", help="spawn one CPU worker per rank")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--tile", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if not 2 <= args.ranks <= min(16, args.tokens) or args.tokens > 2048 or args.tile < 1:
        parser.error("Use 2 to 2048 tokens, 2 to min(16, tokens) ranks and a positive tile size.")
    sample = boundary_example(args.tokens, args.ranks, args.seed)
    mode = "CPU processes" if args.processes else "simulation"
    print(f"{mode} | {args.tokens} tokens | {args.ranks} ranks | tile {args.tile}")
    print(f"New at position {sample[3] + 1} | York at position {sample[4] + 1} (one-based)")
    for causal in (False, True):
        compare(*sample, ranks=args.ranks, causal=causal, tile=args.tile, processes=args.processes)
    total = kv_bytes(128 * 1024, 128) // (1024**2)
    print("\nStorage estimate only | 131,072 tokens | 4 ranks | one FP16 head of width 128")
    print(f"KV per rank: all-gather {total} MiB | one packet {total // 4} MiB"
          f" | two packets {total // 2} MiB")


if __name__ == "__main__":
    main()
