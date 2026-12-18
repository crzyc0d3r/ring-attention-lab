# Ring attention lab

**Can a query use a key on another worker without gathering the full sequence?**
Split “New York” across two workers and watch the answer change as the last packet arrives. This CPU experiment compares a ring of workers with full attention and with workers restricted to their own chunks.

## Run it

Use Python 3.10 or newer in a virtual environment. NumPy is the only dependency.

```sh
python -m pip install -r requirements.txt
python demo.py
python demo.py --processes --tokens 19 --tile 3
python -m unittest -v
```

By default one process simulates the whole ring. `--processes` starts a separate Python process for each rank. Try `--ranks 3 --tokens 17` for an uneven partition. Set `--seed` to vary the background vectors. The CLI caps the dense check at 2,048 tokens and the worker count at 16.

## What to look for

Each of the 16 default tokens has a query, key and value. “New” ends the first chunk and “York” starts the second. Their reciprocal scores are set to 6, and all other scores in these two rows are 0. The first two value channels mark “York” and “New”, so the output directly exposes how much weight each receives. These are constructed inputs for checking the algorithm, without a trained model.

| Attention | New → York | York → New | Entire block pairs skipped by the ring |
| --- | ---: | ---: | ---: |
| Independent chunks | 0% | 0% | — |
| Bidirectional ring and dense | 96.415% | 96.415% | 0 of 16 |
| Causal ring and dense | 0% | 99.018% | 6 of 16 |

The arrow points from the query to the key. In causal mode, “York” can see four earlier tokens and itself. “New” cannot see the future key for “York”. Every run checks the complete output against dense attention with absolute and relative tolerances of $10^{-12}$.

## Follow one packet

```mermaid
flowchart LR
    A["Rank 1 · fixed Q1"] -->|"send KV"| B["Rank 2 · fixed Q2"]
    B -->|"send KV"| C["Rank 3 · fixed Q3"]
    C -->|"send KV"| D["Rank 4 · fixed Q4"]
    D -->|"send KV"| A
    A -.-> E["Update row maximum, mass and weighted sum"]
    E --> F["Divide by mass after the last round"]
```

A rank is one worker. Each starts with its own paired keys and values. On each of the first three rounds, the worker queues the current pair for its successor, scores the pair against its fixed queries, then receives its predecessor's pair. The fourth round needs no further transfer. Even a rank that skips a future block must still forward it when another rank needs it.

| Round | Packet at rank 1 | Running maximum for “New” | Scaled mass | Weight on “York” |
| ---: | --- | ---: | ---: | ---: |
| 1 | KV1 | 0 | 4 | 0% |
| 2 | KV4 | 0 | 8 | 0% |
| 3 | KV3 | 0 | 12 | 0% |
| 4 | KV2 | 6 | 1.0372 | 96.415% |

### Why the mass changes

For each query, a visible key gets score $s_i = q \cdot k_i / \sqrt{d}$. Keep a maximum $m$, a scaled mass $z$ and a weighted value sum $u$. Start with $(-\infty,0,0)$. For a tile of scores, compute the new maximum $m' = \max(m,\max_i s_i)$ and rescale both accumulators by $a = \exp(m-m')$.

$$
z' = a z + \sum_i \exp(s_i - m')
$$

$$
u' = a u + \sum_i \exp(s_i - m') v_i
$$

The final output is $u/z$. When the score of 6 arrives, the 15 other keys contribute $15\exp(-6)$ in total and the new peak contributes 1. Dividing by their combined mass produces the observed weight. Simply averaging block outputs would give equal influence to blocks with very different scores.

## Memory and limits

For **131,072 tokens** split four ways, a single FP16 head of width 128 needs $2 \times 131072 \times 128 \times 2$ bytes for all keys and values. That is **64 MiB** replicated per rank with an all-gather, **16 MiB** for one 32,768-token packet or **32 MiB** for two packet buffers. The CLI calculates those figures without allocating the example.

Those numbers describe KV payloads alone. The lab computes in float64 and uses a parent process to prepare inputs, check the dense reference and assemble results. Python queues serialize data and may keep extra copies. Each worker tiles both query and key rows, limiting a score tile to `--tile` squared elements. Total bidirectional attention work is still quadratic in sequence length. This is a single-head forward pass. It does not measure GPU throughput, peak memory, communication overlap or backpropagation.

## Code map

| File | Responsibility |
| --- | --- |
| `demo.py` | Creates the boundary inputs, runs both masks, compares all three paths and prints the memory estimate. |
| `ring.py` | Splits rows, circulates packets by index or bounded queues, merges score tiles and provides an independent dense reference. |
| `test_ring.py` | Exercises both execution modes, routing, uneven splits, mass weighting, extreme scores, causal isolation and error handling. |
| `requirements.txt` | Declares the NumPy dependency. |
| `.gitignore` | Excludes local environments, caches, generated arrays and artifacts. |

For the distributed design, see the [Ring Attention paper](https://arxiv.org/abs/2310.01889) and [upstream JAX implementation](https://github.com/haoliuhl/ringattention). The rescaling step follows the [online softmax normalizer](https://arxiv.org/abs/1805.02867).
