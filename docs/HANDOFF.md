# HANDOFF — Laniakea-HMMP, state as of 2026-09-12

Everything a fresh session needs to continue without the previous conversation. Read this
file first, then `docs/PROVENANCE.md` (number → artifact map) and
`literature_check_learned_multipole_bounds.md` in the **workspace root** (the three
literature reports, ~40 KB, including full-text greps).

---

## 0. One-paragraph situation

The original paper (differentiable Barnes–Hut multipole operator + a truncation bound,
applied to cosmological density reconstruction) is **not novel as originally framed**: the
remainder bound is classical, and the concurrent differentiable-FMM literature occupies the
operator. The density-reconstruction experiments were **withdrawn** for an unrelated reason (a
target leak in the node features — fixed, see §3). The paper has been **rescoped** to
(a) a first-of-its-kind exact-force validation at 2.3M particles, and (b) an error statement for
the **second** derivative (Hessian / tidal tensor), which the literature flags qualitatively but
never bounds. The user has decided to (i) attempt the theory for (b) — call it **route B** — with
a half-day feasibility scout, falling back to an empirical-only paper if no path appears, and
(ii) look for a new direction in their other assets.

**Status of route B: blocked on one decisive experiment (§5). Nothing may be written into the
paper until that experiment is run.**

---

## 1. Confirmed results (safe to use)

### 1a. Exact-N-body validation of the complete operator, by sampled query nodes (NEW, first of its kind)

Script: `scripts/exact_nbody_sampled.py`. Key idea: the brute-force reference is only needed at
the nodes you report an error for, so its cost is `O(Q·N)` not `O(N²)` — which makes the
comparison affordable at 2.3M. `BarnesHutTree.build_interaction_list` accepts `query_nodes=`
for exactly this (added this session).

Data: `camels_2M3.npz` (CAMELS L25n256, subsampled), θ=0.5, monopole, ε=1e-4,
`mass_std = 0.0` (**the particles are equal-mass — any mass-variation argument is inert here**).

| N | Q | force `mean_rel_err` | tidal `mean_rel_err` | ratio | cos(force) | cos(tidal) |
|---|---|---|---|---|---|---|
| 10,000 | 512 | 0.027775 | 0.051373 | 1.85 | 0.99999994 | 0.99999970 |
| 100,000 | 2,048 | 0.025732 | 0.049680 | 1.93 | 0.99997294 | 0.99969125 |
| 1,000,000 | 2,048 | 0.025610 | 0.049167 | 1.92 | 0.99991304 | 0.99978584 |
| 2,300,000 | 1,024 | 0.024929 | 0.049605 | 1.99 | 0.99994624 | 0.99996614 |
| 2,300,000 | 2,048 | 0.024071 | 0.050200 | 2.09 | 0.99964279 | 0.99936980 |

Two robust statements:
* **Accuracy is essentially independent of N** at fixed θ, across 230× in scale.
* **At the operating point θ=0.5 the second-derivative (tidal) relative error is ≈2× the force
  error**, consistently. This holds under all three metrics (global norm ratio, per-particle
  mean, per-particle median), so it is not a normalisation artefact.
* Caveat: the `global_rel_err` field is noisier and grows with N (it is dominated by the
  largest-|a| nodes); prefer `mean_rel_err` / `median_rel_err` for cross-N statements.

Artifacts on the GPU box: `/root/autodl-tmp/outputs/exact_sampled_n{10000,100000,1000000,2300000}_q*.json`.

### 1b. Pre-existing, still valid

| Result | Artifact |
|---|---|
| `ratio·θ = 1.171843 ± 0.064655` (scatter 5.5174%) over 21 settings, **force**, p=0 vs p=1 | `outputs/multipole_order_sweep.json` |
| Complete operator vs exact N-body at N=2000: global rel err 0.019235, cos 0.999815 | `outputs/exact_nbody.json` (⚠ keys misnamed `far_field_*`; the value **is** the complete operator) |
| Forward-pass time grows 20.245353× over N=1000→20000 | `outputs/scaling.json` |
| Peak memory at 2.3M: 11794.97 MB uncapped, 3780.78 MB capped at 2.5M entries | `outputs/memory_hmmp_2M3_{uncapped,capped}.json` |
| θ=0.70 breakdown (centre-of-mass criterion admits overlapping cells) | `outputs/multipole_order_sweep.json` rows with θ=0.70 |

### 1c. The θ sweep of the complete operator (measured, but see §2 for what it does NOT show)

N=100,000, Q=2,048, 3 seeds. `global_rel_err` (mean over seeds):

| θ | force | tidal | ratio |
|---|---|---|---|
| 0.20 | 2.37e-04 | 2.65e-03 | 11.20 |
| 0.30 | 7.27e-04 | 6.70e-03 | 9.22 |
| 0.40 | 1.82e-03 | 1.21e-02 | 6.67 |
| 0.50 | 4.53e-03 | 1.39e-02 | 3.06 |
| 0.60 | 1.26e-02 | 1.45e-02 | 1.15 |

Median-based ratios: 8.31 / 6.57 / 4.96 / 2.56 / 1.27. Same trend.
Artifacts: `/root/autodl-tmp/outputs/thetasweep_th*_seed*.json`.

The **force** column matches the classical `θ²/(1-θ)²` prediction well (measured exponent 3.22
vs predicted 3.03 over θ≤0.5) — which is a useful sanity check that the measurement pipeline is
sound.

---

## 2. RETRACTED / UNCONFIRMED — do not build on these

**(R1) "The second-derivative error has an anomalous θ-scaling (θ^1.8 vs θ^3.6 for the force),
so the classical one-order-per-derivative extrapolation fails."**
**UNCONFIRMED. Do not claim this.** The comparison conflates three things: the genuine far-field
truncation error, how much of the field the far cells carry, and — critically — the **denominator**,
since `‖T_total‖` is itself θ-dependent (as θ grows, a different set of particles is summed
exactly in the near field). Dehnen's bound is an **absolute** per-interaction remainder; our
sweep is a **relative error against the total field**. The two are not comparable as they stand.

**(R2) The far-field diagnostic written to settle (R1) is itself buggy.**
`scripts/diagnose_farfield_scaling.py` expands admitted far cells with
`tree.expand_leaf_particles(...)`. That function is **only correct for leaf cells**, but
`far_cell` contains cells at **all** levels, including internal nodes — so the expansion silently
drops entire subtrees, and the "exact reference" is not a sum over the same source set.
Symptom to recognise: the absolute far-field error barely moves with θ (42.04 → 46.22 for
θ=0.2→0.5), which is impossible for a multipole truncation error. **Do not cite its output.**
Either fix it (expand all *descendant* particles of a cell, not just leaf children) or abandon it
in favour of §5.

**(R3) The density-reconstruction section (MSE tables, baseline comparison, P(k), physics-injection
ablation, 200-epoch paired tests).**
Withdrawn. Cause: `construct_cosmic_graph` built node features as
`[log1p(true_density), velocity.std(dim=0).expand_as(...).norm(dim=1)]`, so that
`x[:,0]` was **bit-identical** to the regression target (max abs diff 0, Pearson r = 1.0,
MSE 0 for a copy) and `x[:,1]` was a **global constant** (349.1930 everywhere). Every method sat
at the predict-the-mean floor (held-out MSE 0.031807). A control with non-leaky features
(`[|v|, v_z]`, 100K, 30 epochs) found HMMP does **not** win: GT 0.025726 vs HMMP 0.027378.
Fixed in `src/laniakea_hmmp/data/graph.py`; pinned by `tests/test_graph_features.py` (6 tests).
Details: `docs/PROVENANCE.md` §3.0, and Appendix F of `paper.tex`.

**(R4) "The bound is novel for a differentiable message-passing operator."**
Retracted. See §4. The paper now says so explicitly.

---

## 3. What the paper currently claims

`paper.tex` (compiles clean with tectonic, exit 0, 11 pages, main body ≲5 pages; 57/57 CPU tests
pass). Title: *"Differentiable Barnes--Hut: A Hierarchical Multipole Operator with a Verified
Truncation Bound, at 2.3M Particles"*. Contribution structure as of now:

1. **Honest provenance of the bound.** §3.3 now cites Dehnen 2002 eqs (26)(27) and (12) directly
   and states that differentiability does not enter the remainder. Do **not** re-introduce a
   novelty claim here.
2. **The second-derivative remainder** (route B) — *not yet delivered.*
3. **Exact-force validation at 2.3M** (§1a above) — delivered.
4. **Opening-criterion failure characterisation** — partially delivered.

`Related Work` already positions against JZ-FMM, jaxFMM, Neural FMM and MGNO. Nine bibitems were
added this session (Dehnen 2002/2014, Salmon & Warren, Grama, JZ-FMM, jaxFMM, Neural FMM, MGNO).

---

## 4. Literature verdict (three independent sweeps; full detail in the workspace report)

**Occupied — cite, never claim:**
* Forward force remainder with order-dependent constants — **Dehnen 2002**, JCP 179, 27
  (arXiv:astro-ph/0202512): eq (26) potential `θ^(p+1)/(1-θ)·M/R`; eq (27) force
  `(p+1)θ^p/(1-θ)²·M/R²`; eq (12) `∝θ^(p+2)/(1-θ)²·r_max^(d-2)`. Also
  *"The dipole M¹_B vanishes by construction"* (§2.1) and *"with constant θ … the relative error
  introduced by every single interaction is approximately constant"* (§2.3).
* Rigorous worst-case treecode MAC analysis — **Salmon & Warren 1994**, JCP 111, 136: conventional
  BH MAC can give **unbounded** errors unless **θ < 1/√3 ≈ 0.577**. (Our θ=0.70 breakdown sits
  exactly across this classical threshold — it is a rediscovery, not a discovery.)
* Per-interaction error estimate driving adaptive order — **Grama, Sarin & Sameh 2000**,
  SIAM J. Sci. Comput. 21(5), 1790.
* Differentiable hierarchical multipole operator — **JZ-FMM**, Stücker & Foldal,
  arXiv:2609.09307 (2026-09-08): GPU-native differentiable FMM, 10⁷ particles in ~100 ms,
  custom VJP. **The word "bound" appears 0 times**; gradient accuracy is convergence plots only.
* **jaxFMM**, Kraft et al., JCP 564, 115130 (2026), arXiv:2511.15269: bounds the **potential** only,
  quoting Engblom et al. 2010.
* Learned hierarchical multipole operator — **Neural FMM**, Fognini, Betcke & Cox,
  arXiv:2509.20591 (2025-09): MLP translation operators, **zero theorems**.
* **MGNO**, Li et al., NeurIPS 2020, arXiv:2006.09535: borrows the FMM block structure only; the
  arXiv source contains a **commented-out** sentence from the authors — *"our derivation … is not
  rigorous"*.

**Partially occupied — position against:**
* **Dehnen 2014**, arXiv:1405.2255, §7.4 "The tidal field": *"FMM can also be used to approximate
  the Hessian T_b = ∇∇Ψ(x_b) … Note, however, that the accuracy of this approximation is lower
  than that for the acceleration."* **That sentence is the entire treatment** — no bound. Dehnen
  2002 contains "Hessian"/"tidal"/"second derivative" **zero** times.
* **JZ-FMM** §4.1/§4.6: gradient ≲10⁻² vs force ≲10⁻³ at p=5, with the practical recommendation to
  use a more conservative opening angle. Empirical only.

**Genuinely open (best current evidence):**
> An error bound for the **gradient/adjoint (second derivative, tidal/Hessian) of a hierarchical
> multipole gravity evaluation** — an inequality in expansion order p, opening angle θ and the
> forward force error, *derived* rather than plotted. Not present in the differentiable-N-body
> literature, the classical forces-and-derivatives tree/FMM literature, or the AD/adjoint
> error-analysis literature.

**Narrowing (checked; do not overclaim):** **Neural-HSS** (arXiv:2602.18248) has a real ε-rank
truncation theorem, but for an **HSS-format grid PDE solver** — bounds the *target kernel*, not a
trained network's output, and has no multipole expansion, no translation operators, no octree
near/far, no particles. **MSNN** (arXiv:2410.18439) has a rigorous **H¹ solution-error** bound for
a multiscale learned Green's-function network — but **a priori existence**, indexed by ε and
widths, not by tree depth or order. Neither touches a multipole gravity operator or the second
derivative.

**Methodological warning discovered the hard way:** a grep for `\begin{theorem}` produces **false
negatives**. MSNN uses `\begin{thm}` and was first reported as having "zero theorems". Search
abbreviated names too (`thm|prop|lem|cor|assump|defi`). Conversely, **absence of theorem
environments does not mean absence of a bound** — Dehnen 2002 has none and still proves eqs
(26)(27) as plain equations in an appendix. Verified locally: none of the saved full texts
(`lit/dehnen2002.txt`, `dehnen2014.txt`, `jaxfmm.txt`, `jzfmm.txt`, `li2023.txt`) contain any
theorem-like environment under either naming convention.

**Still unverified — highest priority:**
1. **CloudNFMM**, OpenReview `AZUkoHjSEx` (Betcke's UCL group, same as Neural FMM), *"A Hybrid
   Hierarchical and Local Neural Operator Inspired by the Fast Multipole Method"*. OpenReview is
   CAPTCHA-locked (403 on pdf/forum/api, proxy also blocked) from both the agent and the
   subagents. **Needs a human with a browser.** Search the PDF for `Theorem` and `bound`. This is
   the single thing that could unseat the "open" verdict.
2. The classical 3-D FMM error theorems — **Greengard & Rokhlin 1987**, **Cheng, Greengard &
   Rokhlin 1999**, **Barnes & Hut 1989**, **Salmon & Warren 1994** — were never read (paywalls /
   ADS 405). One report calls this "the one plausible place a pre-existing derivative bound could
   hide". **Not closed.**
3. "Optimizing Translation Operator Calculation in MLFMA Based on Neural Network Integration",
   IEEE doc 10966730 (2025) — a *learned* MLFMA translation operator; paywalled.

---

## 5. BLOCKING NEXT EXPERIMENT (do this first)

**Extend the multipole-order sweep to the tidal tensor.**

`scripts/sweep_multipole_order.py` already gives, for the **force**, `ratio·θ = 1.171843 ±
0.064655` (constant ⇒ the omitted term is one order higher than retained, as theory predicts).
Redo exactly that for the **tidal tensor**:

* same tree, same interaction list, same query nodes — only the derivative count changes;
* compute the tidal tensor for p=0 (monopole) and p=1 (monopole + quadrupole);
* compare each against the **exact** tidal tensor;
* report `ratio_p0_over_p1 · θ` as a function of θ.

Requires implementing the **quadrupole contribution to the tidal tensor**, i.e. one more spatial
derivative of the quadrupole force term already in `src/laniakea_hmmp/models/hmmp.py`
(`far_field_acceleration`, lines ~104–128). That term is
`a_quad = 0.5·[-6(D r̂) - 3 tr(D) r̂ + 15(r̂ᵀD r̂)r̂]/r⁴` with `D = Σ m (y−com)(y−com)ᵀ`.

**Interpretation:**
* If `ratio·θ` is also constant for the tidal tensor (a different constant is fine) → the order
  shift works for the second derivative, route B is viable, and the bound can be built by
  differentiating Dehnen's remainder properly.
* If it is **not** constant, or the θ power differs → that is a **clean** anomaly (same sources,
  same tree, only the derivative count differs) and is itself the result.

**Do not** use `diagnose_farfield_scaling.py` as written (see R2).

---

## 6. Route B — the theory, and its risk

Goal: a remainder bound for the second derivative of a truncated multipole expansion,
`‖R_p(∇∇Φ)‖ ≤ …`, with the order shift relative to the force remainder made explicit.

Why it is not merely bookkeeping: the naive "one order of θ per derivative" extrapolation gives
`(p+1)(p+2)θ^(p-1)/(1-θ)³·M/R³`, which is **manifestly wrong at p=0** (it would diverge as θ→0),
so the pattern cannot simply be differentiated from Dehnen eq (27). The p=0 case needs its own
treatment. That is the actual work.

Risk: this may bottom out into "a routine extension nobody bothered to write down", which a
reviewer can dismiss. Mitigation is the empirical half (§1a), which stands on its own.

Time box: the user agreed to a **half-day feasibility scout**. If no path appears, fall back to an
empirical-only paper (F1 below).

---

## 7. Fallback paper (F1), if route B fails

Empirical only, honest positioning, all numbers already in hand:
1. Exact-force **and tidal** validation of a hierarchical multipole operator at 2.3M particles by
   sampled queries — first of its kind; accuracy N-independent from 10⁴ to 2.3M; the second
   derivative's relative error is ≈2× the force's at θ=0.5.
2. The force remainder reproduces the classical `θ²/(1-θ)²` scaling (a validation of the pipeline).
3. Where the centre-of-mass criterion fails (θ=0.70), with the classical θ<1/√3 threshold cited as
   prior art.
4. Full provenance and a disclosed-defect appendix.

Realistic venue: workshop or domain journal, **not** ICML main track. The user knows this and has
chosen to submit to ICML anyway, with a fallback venue if rejected. **Condition the agent must
hold: the paper must not contain a novelty claim that a reviewer can falsify by opening Dehnen
2002 or JZ-FMM.**

---

## 8. Asset survey (the user's other projects) — where a *new* direction may live

Surveyed `D:\代码资产` and `D:\my_projects`. The two directly relevant items:

| Asset | Why it matters |
|---|---|
| **`D:\my_projects\分子动力学 (MD) + 图神经网络 (GNN) + 强化学习 (RL)\hybrid-md-gnn-rl`** | Contains a **second, independent Barnes–Hut** (`md/barnes_hut.py`, Numba/flat-array) plus `analysis/scale_bh.py` (exact vs BH scaling benchmark). Domain: DNA-templated SiO₂ nanoparticle self-assembly, with a CHARMM36+CLAYFF+TIP3P all-atom forcefield — i.e. **long-range electrostatics**. Also has GNN state encoding and a QUBO/Ising+PPO RL layer. |
| **`D:\my_projects\Ising-Decoding\octree_qubo_keyframe`** | A separate octree method (geometry-aware QUBO coupling for video keyframe selection). `FINDINGS.md` documents a **conclusion reversal** after finding a λ scale bug — same honesty culture as `PROVENANCE.md`. |

**Recommended new direction: long-range electrostatics in learned potentials (MLIPs).**
Rationale: the literature sweep found ~15 works from 2023–2026 on learned long-range
electrostatics (Ewald/PME, latent and polarizable multipoles — Group D of the report) and **all of
them are empirical with no error bounds**. MD is precisely where force **derivatives** matter
(vibrational spectra, stability, elastic constants). The user owns an MD project to ground it, a
second Barnes–Hut implementation, and the one measured result that is genuinely new (§1a). In
cosmology we compete with JZ-FMM; in MLIP electrostatics the hierarchical-multipole corner is
thinner.

Other surveyed assets, not yet assessed in depth: `GEV-SASA` (attention geometry / critical
phenomena / hardware-aware sparse attention, has PROVENANCE.md), `camel` (CAMELS, 2552 files),
`DSA+HMMP`, `CGA`, `EMPR`, `HCG-Hierarchical-Context-Gating`, `TAG`, `lmss-reference-state`,
`Professional Agent`, `具身智能`, `QUANT`, `carbon-aware-serving`; and in `D:\代码资产`:
`实验_扫描_基准`, `注意力_稀疏_算力优化`, `脑科学_连接组`, `生成模型_扩散视频`.

---

## 9. Environment and access

* **GPU box** (user must power it on; it was switched off after this session):
  `ssh -p 47335 root@connect.nma1.seetacloud.com`, 4× A800 80 GB, torch 2.8.0+cu128.
  Askpass helper: `%TEMP%\dsh_ssh\askpass47335.cmd` (password `REDACTED-SEE-LOCAL-CREDENTIALS-FILE`).
* **The box is not a git checkout.** Sync individual files with `scp -P 47335`. Never delete
  anything under `/root/autodl-tmp` outside `Laniakea-HMMP` and `_cand`.
* **`PYTHONPATH=/root/autodl-tmp/Laniakea-HMMP/src` is mandatory** — `laniakea_hmmp` is not
  installed into the box's conda env, and omitting it produces
  `ModuleNotFoundError: No module named 'laniakea_hmmp'`.
* Python on the box: `/root/miniconda3/bin/python` (there is no `python3`).
* Data: `/root/autodl-tmp/camels_2M3.npz`. Outputs: `/root/autodl-tmp/outputs/`.
* **Local** machine: CPU-only torch 2.13.0; venv at `.venv`; no LaTeX, but **tectonic 0.17.0**
  is downloaded at `%TEMP%\tectonic\tectonic.exe` — compile with
  `& "$env:TEMP\tectonic\tectonic.exe" --keep-logs paper.tex` from the repo root (exit 0 = clean).
* Static pre-flight checks (no TeX needed): `scripts/_check_tex.py`, `scripts/_check_latex.py`.
  Both have known false positives: `_check_tex.py` cannot parse natbib's
  `\bibitem[Author(Year)]{key}`, and `_check_latex.py` flags math spanning a source line break.
* `git` remote is private (`Apple-TWININGS/Laniakea-HMMP`); commits authored
  `Anon <anon@submission.neuro>`. Push over the network can exceed the 420 s command cap on the
  tag push — run it as a background job.

---

## 10. Process lessons (worth keeping)

1. **Check novelty before investing.** In this project the literature check came *after* four
   rounds of paper revision and a large experiment campaign. The order was backwards and it cost
   real time. Rule: any topic expected to take more than a day gets a novelty check first.
2. **A paper can be internally flawless and still not novel.** An external reviewer reading only
   the PDF (as the user's web-model reviewer did, and it was right about everything it could see)
   cannot detect either a data leak or a four-day-old competing preprint. These are different
   questions and need different checks.
3. **Never trust a probe you have not debugged.** Two probes in this session returned confident
   nonsense — an exact-force computation with a flipped sign (giving a constant 2.0 relative
   error) and a tidal tensor without self-interaction masking (inflated to 1e14 by `1/ε³`). Both
   were caught by sanity-checking the magnitudes, not by the code. Always ask "is this number
   physically possible?"
4. **Instrument for the alternative explanation.** Before interpreting a scaling result, ask what
   else could produce it. Here, the θ-dependent denominator was the obvious rival explanation, and
   it has not yet been excluded (§2 R1).
5. **Disclosing a defect costs less than being caught.** `docs/PROVENANCE.md` and Appendix F now
   record the leak, the quadrupole bug, two misnamed artifact keys, a table transcribed from a
   different run, and an inert seed control. That record is the strongest part of this repository.
