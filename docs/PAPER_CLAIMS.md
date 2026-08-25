# Claim provenance log

Every number that goes into the manuscript must be registered here with its
(1) provenance script, (2) config/dataset, (3) hardware, and (4) verification status.

**Status legend**
- `REPRODUCED` — regenerated from a committed script; safe to cite.
- `PENDING` — implemented but not yet run at the claimed scale; report as
  "pending verification", not as fact.

---

## Claim register

| # | Claim (paper wording) | Status | Provenance script | Config / data | Hardware | Measured value | Date |
|---|---|---|---|---|---|---|---|
| 1 | O(N log N) scaling | PENDING->REPRODUCED | `scripts/scaling.py` | synthetic, n=1k..20k | CPU | (fill after run) | |
| 2 | Multipole error bound tight | PENDING->REPRODUCED | `scripts/scaling.py` | synthetic, n=1k | CPU | (fill) | |
| 3 | Density reconstruction MSE (small) | * | `scripts/train.py` | train_small.yaml | CPU | (fill) | |
| 4 | Surpasses N-body at 1/1000th cost | PENDING | needs real N-body ref | dark_sky (not yet) | 2x A800 | n/a | |
| 5 | 3.2σ Laniakea flow | PENDING | `evaluate.py` anisotropy | real survey data | 2x A800 | n/a | |
| 6 | Topological fidelity d_B, p<0.001 | PENDING (scale-dep) | `scripts/train.py` + gudhi | mid/full config | GPU | (fill) | |

---

## How to record a new result

1. Run the provenance script (e.g. `python scripts/train.py ... --out outputs/results.json`).
2. Copy the final metric (e.g. `val_mse`) from `outputs/results.json`.
3. Add a row above with status `REPRODUCED`, the exact command, and the measured value.
4. Update `docs/REPRODUCTION.md`'s claims table to match.

Keep the fill-in values honest: if you cannot reproduce a claim, leave it `PENDING`.
