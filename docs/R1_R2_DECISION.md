# R1 / R2 decision — reconstruction direction

*2026-09-13. Two adversarial novelty checks plus one measurement. Artifacts:
`outputs/r1_hessian_error_structure.json`, `scripts/r1_hessian_error_structure.py`,
`scripts/r1_hessian_tolerance.py`.*

---

## Why the natural reconstruction framing was already dead before R1/R2

A prior check established that "approximate gravity solver → biased inferred $P(k)/\sigma_8$" is
occupied with full inference runs (Höllinger & Leclercq 2025; Bayer et al. 2025; Nguyen et al. 2021;
Babić et al. 2025), that jz-fmm already measures the VJP error of an approximate gravity operator,
and that Bayer et al. show the solver-error → parameter-bias map is **non-monotonic** and not
predictable from a per-node error norm.

Our own D1 then removed the remaining hope: **the adjoint gradient is not the bottleneck.** It
inverts initial conditions with a direction cosine of 1.000000 and a 68× loss reduction, at an
opening angle where the per-node tidal error is 100× worse than at the operating point. If the
gradient is fine, the bias must come from the forward model — which is exactly the occupied ground.

So a reconstruction paper from this operator cannot be built on "our solver is more accurate". It has
to be built on the one quantity nobody has.

## R2 — unadjusted samplers × solver gradient error: **DEAD as stated**

- **The theory exists.** Dalalyan & Karagulyan (arXiv:1710.00095) Theorem 4 covers an inexact
  gradient with a bounded bias term δ. Critically, the induced bias is **δ√p/m — independent of the
  step size**, and it grows as √d. The intuition "bias ∝ gradient error × step size, so shrink the
  step" is **inverted** for a deterministic solver error.
- **The thesis is pre-empted.** jz-fmm §4.6 states that gradient accuracy requirements exceed force
  accuracy requirements for an approximate hierarchical operator, with explicit θ dependence. A
  referee answers R2 with that paper.
- **Citation corrections we were carrying.** (a) Clark & Kennedy (arXiv:0705.2014) does **not**
  support "adjusted HMC is robust to a wrong gradient" — it derives the fixed-point bias of inexact
  *unadjusted* algorithms. The correct support is the standard Metropolis–Hastings invariance
  argument: leapfrog is reversible and volume-preserving for an *arbitrary* force field, so an
  adjusted chain stays exact under a wrong force. (b) arXiv:2607.10983 was cited to us for "a wrong
  adjoint biases the reconstruction gradient"; one checker quoted a sentence of that shape, another
  could not confirm it establishes the result. **Do not cite it for that without re-reading it.**

**Salvageable kernel** (small but real): a **uniform** bound on δ for a Barnes–Hut VJP, pluggable
into Dalalyan–Karagulyan. jz-fmm shows empirical convergence and flags mass-centred trees as only
"approximate gradients", but nobody has published a bound. That is a methods result, not a
reconstruction.

## R1 — Hessian error as a preconditioner spec: **(c) incremental, with one open slice**

- **The link is established and measured.** Seyboldt, Carlson & Carpenter 2026 (arXiv:2603.18845)
  state the leapfrog stability condition and the κ dependence, and *measure* the induced condition
  number for mass matrices estimated from 10/20/50 warmup draws across 114 posteriordb models. Hird &
  Livingstone 2025 (JMLR 26) give mixing bounds and prove a diagonal preconditioner can *increase* κ.
  Inexact-Newton forcing-term theory is forty years old. Inexact-Krylov relaxation gives a
  preconditioner-accuracy rule.
- **Two premise errors in how we framed it.** (1) "How accurately must you know the Hessian" is not
  one scalar: step size is set by λ_max(M⁻¹H), while κ sets steps-per-orbit — a preconditioner can
  improve one and degrade the other. (2) The payoff is weakest exactly where prior art is densest:
  the groups running 10⁶-dimension HMC (BORG, LEFTfield, JAXPM) use **particle-mesh** forces whose
  Hessian is an exact k²-scaled FFT — already known, cheap, and effectively the implicit
  preconditioner. They do not need a hierarchical Hessian.

## What the measurement changed

The checker flagged one structural claim as "non-obvious and **unverified — check this first**":

> for a harmonic kernel the Hessian error is traceless, so an inexact multipole Hessian cannot
> corrupt the density (trace) sector, only the shear.

**It is false.** Measured on the lognormal cloud, $N=20{,}000$, $Q=1024$, $p{=}0$:

| θ | mean ‖ΔT‖ | max ‖ΔT‖ | max/mean | ‖Tr ΔT‖ / ‖ΔT‖_F | mean cos | **worst cos** | mean Δλ | **max Δλ** |
|---|---|---|---|---|---|---|---|---|
| 0.30 | 8.6e-4 | 3.0e-2 | **35.1×** | **0.846** | 0.999999 | 0.999954 | 6.1e-4 | 9.8e-3 |
| 0.50 | 5.7e-3 | 5.9e-2 | 10.3× | 0.135 | 0.999959 | 0.999028 | 3.5e-3 | 4.2e-2 |
| 0.70 | 2.1e-2 | 3.4e-1 | 16.2× | 0.035 | 0.999528 | 0.974068 | 1.2e-2 | 1.7e-1 |
| 0.90 | 5.6e-2 | 7.0e-1 | 12.7× | 0.012 | 0.996681 | **0.792099** | 3.0e-2 | **3.6e-1** |

The exact tidal tensor is traceless to $2.5\times10^{-5}$ (confirmed on the same nodes), so a
non-zero $\mathrm{Tr}\,\Delta T$ means **the operator's own tidal tensor is not traceless** — the
ratio falls with θ only because $\|\Delta T\|$ grows while $\mathrm{Tr}\,T_{\rm op}$ stays roughly
fixed. That is a separate observation about the operator and is flagged for follow-up, not claimed as
a defect here.

**But the measurement did confirm the point both checks converged on, and it is the real finding:**

> **Every statistic this project quotes for the second-derivative error is a mean, and the worst case
> is 10–35× worse.** The direction cosine reads 0.999999 on average and **0.792** at the worst node.
> The λ_max shift — the quantity that actually sets a sampler's step size — runs from
> $3\times10^{-2}$ on average to $3.6\times10^{-1}$ at worst.

That is not a nuance. A sampler's stability is set by λ_max, and the inexact-sampling bias bound
needs a *uniform* δ. A directional average is not a bound, and a favourable one may be selecting
precisely the modes that do not matter. Our own E3 is exposed to this: it reports an amplification
factor and a mean cosine.

## Recommendation

**Do not pursue R1 or R2 as originally framed.** Both are occupied or incremental, and both rest on
premises the checks showed to be weak.

**The direction that survives is narrower and better:**

**State the second-derivative error as a worst-case object rather than a mean one, and supply the
missing error law.**

1. **Contribution** — a proved bound for the second derivative of a truncated multipole expansion:
   Dehnen-2014-shaped but one derivative higher, with explicit $p$, opening-angle and cell-aspect
   dependence. Both checks independently found this cell empty. Supporting evidence that it matters
   in practice: **Grudić & Hopkins 2020 (GIZMO) already compute the tidal tensor inside a Barnes–Hut
   tree, in the same pass, under the *same* opening criterion ($L/R<0.5$) calibrated for the force —
   and quantify only the ~2× cost, never the error.** Production codes already use a Hessian under a
   MAC that was justified for the force.
2. **The measurement that makes it necessary** — the worst/mean gap above. Mean-case statistics,
   including this project's E3, are not bounds, and the gap is 10–35×.
3. **The application, not the headline** — restate the accuracy requirement in leapfrog-stability
   language rather than "relative error": a permitted shift in λ_max, since that is the quantity a
   step size depends on.

**What to answer the two obvious referee questions with:** "why not `jax.hessian(jaxFMM)`?" — jaxFMM
is JAX-native so double-AD is available, but it gives no error law; and the cost argument is
$O(N\log N)$ plus the sampled-query exact reference at 2.3M. "Production codes already run the tidal
tensor through the tree" — yes, and that is the motivation, not the objection: they run it under a
force-calibrated MAC and nobody has said whether that is fine.

**And do not lead with the 10⁶-dimension HMC framing.** That is where the prior art is densest and
where the premise is technically weakest. Lead with the error law; the sampler consequence is the
application.

## Standing rule, applied

This is the second time in two sessions that a cheap check killed a direction before any investment
(`HANDOFF.md` §10: "Check novelty before investing"). The trace measurement above is the same pattern
at a smaller scale: the one structural claim a checker explicitly said to verify *first* turned out to
be false, and finding that out cost four seconds of compute.
