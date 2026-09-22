# Re-run plan (one GPU campaign)

> **SUPERSEDED — do not execute the tier plan below.** It was written for the
> density-reconstruction campaign, which has since been **withdrawn**: the node features leaked the
> regression target (`x[:, 0]` was bit-identical to the label, and `x[:, 1]` was a global
> constant), so every result it targets — the 100K/500K/1M/2.3M baseline tables, the
> physics-versus-pure ablation, the hero figure and the cross-simulator transfer — belongs to a task
> that measured almost nothing. See `PROVENANCE.md` §3.0 and Appendix D1 of `paper.tex`.
>
> The current paper is scoped to the operator, the remainder bound, the verified multipole-order
> dependence and the cost profile. The jobs that would actually advance **it** are at the bottom of
> this file; everything between here and there is the obsolete plan, kept only because two of its
> operational notes are still true and its artifacts are still archived under `docs/provenance/`.

## The obsolete plan (kept for the record)

| Tier | Jobs | Cost | Status |
|---|---|---|---|
| **Tier 1 — done** | memory to 2.3M; cross-sim `--dump-preds` | done | obsolete target |
| **Tier 2a — done** | 100K × 5 seeds, 500K × 3 seeds (5 methods) | done | obsolete target |
| **Tier 2b — done** | 2.3M baselines | done | obsolete target |
| **Tier 3 — done** | 5-seed 200-epoch physics vs pure | done | obsolete target |
| **Tier 4 — figure** | weighted-loss rerun to brighten peaks in the hero figure | not run | obsolete target |

The artifacts these produced remain committed and archived; they are simply not evidence for
anything in the current paper.

**Two operational notes from that campaign that remain true:**

- The A800 box is **not** a git checkout, so `git pull` fails there — sync individual files.
- Scripts must set `PYTHONPATH=<repo>/src`, because `laniakea_hmmp` is not installed into the
  conda environment on that box.

## Jobs that would actually advance the current paper

| Priority | Job | Why it matters | Rough cost |
|---|---|---|---|
| **1** | Extend the brute-force exact-force check from $N=2{,}000$ to $N\sim10^5$ by **sampling query nodes** instead of summing all pairs | The single largest gap in the paper: it states that its $2.3$M result is a memory result, *not* a measured accuracy result, precisely because the exact check is small and the tree shallow | ~1 h, 1 GPU |
| **2** | Replace the centre-of-mass opening test with a **distance-to-cell** criterion, then re-run the $\theta$ sweep | The paper reports a hard failure at $\theta=0.70$ and calls the fix "a correctness fix rather than an improvement" — implementing it turns a limitation into a result | ~2 h, 1 GPU |
| **3** | Measure the **crossover** where the tree beats the direct sum | The paper brackets it (it still loses at $N=2{,}000$) but explicitly does not pin it down | ~1 h, 1 GPU |

**Job 3 is DONE (2026-09-22), on CPU and without a GPU.** `scripts/measure_crossover.py` extends the
comparison to `N=16,000` by chunking the brute-force sum over source rows: the tree becomes the cheaper
full-field method at `N` ~ 6,000-8,000, and the sampled reference (`Q=2048`) is the cheaper reference
from `N` ~ 1,100. Two runs agree on both brackets. Artifacts `outputs/crossover_cpu{,_run2}.json`; the
numbers are in `paper.tex` section "Accuracy--cost scaling" and `README.md`.
| **4** | Benchmark the operator inside a **moving** particle set (tree rebuilt per step) | The caching result currently covers only static particle sets; a simulation loop rebuilds every step | ~2 h, 1 GPU |

## If the density task is ever revived

It must first be re-run on **non-leaky** features — see `src/laniakea_hmmp/data/graph.py` and
`tests/test_graph_features.py`, which now fail if either defect returns. Be aware before committing
to it: a control run with kinematic features (`[|v|, v_z]`) at 100K/30 epochs found HMMP did **not**
beat a Graph Transformer ($0.027378$ vs $0.025726$, with every other model between $0.0275$ and
$0.0312$ and the predict-the-mean floor at $0.031807$). A revived comparison is not guaranteed to
favour HMMP, so it should be scoped as "how do these operators compare on a weak-signal task"
rather than as a win.
