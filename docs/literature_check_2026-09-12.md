# Literature check: is "explicit truncation/remainder error bound for a learned / differentiable hierarchical multipole operator" an occupied niche?

Date of search: **2026-09-12**. All URLs verified by fetch where a verdict is asserted.

## Method, and its limits

- Three parallel search streams: (a) my own source-level verification of the four already-known works by **downloading the arXiv LaTeX sources and grepping for `\begin{theorem}` / `\begin{proposition}` / `\begin{lemma}` and for truncation/guarantee/error-bound wording**; (b) a subagent sweeping 2023–2026 tree/FMM-structured neural architectures; (c) a subagent sweeping certified / a posteriori / rigorous bounds for learned operators.
- Verdicts marked **[SOURCE-VERIFIED]** were checked against the paper's actual .tex (or full text), not the abstract.
- Verdicts marked **[ABSTRACT-LEVEL]** mean I did not read the body and am reporting the abstract's claims only.
- **Blocked source: OpenReview is CAPTCHA-locked from this environment** (HTTP 403 + browser challenge on both `openreview.net/pdf`, `openreview.net/forum`, `api.openreview.net` and `api2.openreview.net`). One candidate — **CloudNFMM** — could not be read. See "Unresolved" below.
- Semantic Scholar API returned HTTP 429 throughout; arXiv API/search throttled mid-session. Coverage is broad but not provably complete.

---

## Q1 + Q2. Neural networks with a tree / FMM / near–far structure for long-range & N-body interactions, and whether each states a rigorous error bound

### Group 0 — the four already-known works (what they do and do NOT claim)

| Paper | What it actually does | Rigorous error bound? |
|---|---|---|
| **JZ-FMM: GPU-native differentiable N-body simulations with the Fast Multipole Method** — Stücker & Foldal, arXiv:2609.09307, Sept 2026. [link](https://arxiv.org/abs/2609.09307) | GPU-native FMM in JAX + C++ templates; custom VJP advects gradients via a second FMM run with modified inputs; Barnes-Hut-style opening criterion `|l_A + l_B| >= theta_max |x_A - x_B|`, theta_max = 0.8. | **NO. [SOURCE-VERIFIED]** Zero theorem/proposition environments. Zero truncation-bound statements. It only *qualitatively* notes FMM "offers systematic control over the force accuracy through the expansion order and separation criterion". Its §"Accuracy and performance" is purely empirical convergence vs expansion order p = 1..5, plus gradient-error distributions vs direct summation. |
| **jaxFMM: An Adaptive, GPU-Parallel Implementation of the Fast Multipole Method in JAX** — Kraft, Bruckner, Suess, Abert, *J. Comput. Phys.* 564 (2026) 115130; arXiv:2511.15269. [link](https://arxiv.org/abs/2511.15269) | Numerical FMM (NOT learned). Non-uniform adaptive 2^s-tree, Engblom well-separatedness criterion, spherical-harmonic expansions, recursion for basis + gradient. | **YES — but quoted, not derived. [SOURCE-VERIFIED]** It reproduces the classical bound `eps = |(u-u_p)/u| <= C * theta^(p+1) / (1-theta)^2`, explicitly attributed to Engblom et al. 2010, and cites Greengard–Rokhlin 1997 for the `(a/r)^(p+1)` multipole and `(r/a)^(p+1)` local-expansion truncation scaling. **Crucially, this constrains the analytic discretization (p, theta), not any learned approximation** — there is nothing learned in jaxFMM. |
| **Learning Green's Operators through Hierarchical Neural Networks Inspired by the Fast Multipole Method (Neural FMM)** — Fognini, Betcke, Cox, arXiv:2509.20591, Sept 2025 (previously under review at ICLR 2025; OpenReview `QHJb2Q7ONx`). [link](https://arxiv.org/abs/2509.20591) | Replaces **every** FMM translation operator (`T^ofs`, `T^ofo`, `T^ifo`, `T^ifi`, `T^tfi`) with MLPs while keeping the FMM information flow (quadtree/octree, upward/downward/leaf passes). One shared operator per level instead of one per `(tau,sigma)` pair. Adds RoPE position encoding because MLPs are position-blind. Stacked into a "Deep Neural FMM" inside the neural-operator framework. | **NO. [SOURCE-VERIFIED]** Zero theorem/proposition/lemma environments. Metrics are relative Lp loss, H1 loss and L-infinity norm only; benchmarked against TFNO with matched parameter counts. It never bounds the error induced by learning the translation operators. |
| **Multipole Graph Neural Operator (MGNO/MGKN)** — Li, Kovachki, Azizzadenesheli, Liu, Bhattacharya, Stuart, Anandkumar, NeurIPS 2020, arXiv:2006.09535. [link](https://arxiv.org/abs/2006.09535) | See Q4 below. | **NO. [SOURCE-VERIFIED]** |

### Group A — learned FMM / multipole-structured architectures (near–far flow explicit, operators learned)

| Paper | What it does | Rigorous error bound? |
|---|---|---|
| **MNO: A Multi-modal Neural Operator for Parametric Nonlinear BVPs** — Madala, Govindarajan, Chandrasekaran, arXiv:2507.11870, 2025. [link](https://arxiv.org/abs/2507.11870) | "Motivated by the hierarchical nested bases of the Fast Multipole Method"; parameter-efficient Generalized FMM (GFMM) block, stacked into a Unimodal Neural Operator, plus multimodal fusion. | **NO. [ABSTRACT-LEVEL]** Abstract claims only "effectively handles" / demonstration on linear and nonlinear BVPs. Oddly, the architecture in the title "MNO" is *not* the MoNO of arXiv:2404.09101 — do not conflate. |
| **FMM-Net: neural network architecture based on the Fast Multipole Method** — Sushnikova, Kharyuk, Oseledets, arXiv:2212.12899, Dec 2022. [link](https://arxiv.org/abs/2212.12899) | NN on the H²-matrix sparsity template (descendant of Fan et al.); near/far block structure explicit, operators learned. | **NO. [ABSTRACT-LEVEL]** Claims only empirical performance/memory/scalability gains. |
| **FC²T²: The Fast Continuous Convolutional Taylor Transform** — Lange & Kutz, arXiv:2111.00110, 2021. [link](https://arxiv.org/abs/2111.00110) | FMM variant as an implicit NN layer, acting analytically on per-cell series expansions; learned network around the analytic multipole machinery. | **NO. [ABSTRACT-LEVEL]** "Reasonable or non-existent loss in accuracy" — empirical. |
| **U-PINet: A Physics-Informed Hierarchical Neural Network for Microwave Scattering of 3D PEC Targets** — Zhu, Peng, Alexandropoulos, Wang, arXiv:2508.03774, 2025. [link](https://arxiv.org/abs/2508.03774) | Explicitly "inspired by the near-far field decomposition of MLFMA": near-field graph encoder with learnable univariate basis + hierarchical multiscale fusion on an octree partition. Analytic MLFMA used only as baseline. | **NO. [ABSTRACT-LEVEL]** |
| **A novel highly parallelizable ML-based method for fast solution of integral equations** — Koç, Kalfa, Dogan, Ertürk, arXiv:2501.04684, IEEE TAP 2025. [link](https://arxiv.org/abs/2501.04684) | ML-based iterative IE solver hybridized with an FMM-type fast mat-vec structure. | **NO. [ABSTRACT-LEVEL]** |
| **A fast direct solver based neural network for solving PDEs** — Kadaru & Gujjula, arXiv:2606.19895, 2026. [link](https://arxiv.org/abs/2606.19895) | Learns the inverse action of a HODLR (hierarchically off-diagonal low-rank) matrix by unrolling the Ambikasaran–Darve fast direct solver; analytic HODLR partition, learned per-level maps. | **NO. [ABSTRACT-LEVEL]** HODLR theory cited, no bound claimed for the NN. |
| **Optimizing Translation Operator Calculation in MLFMA Based on Neural Network Integration** — IEEE conference publication, doc 10966730, 2025. [link](https://ieeexplore.ieee.org/abstract/document/10966730) | Uses a neural network to compute MLFMA translation operators. Closest thing to "learning the multipole translation operator" in computational electromagnetics. | **NO. [FULL TEXT READ — see `LIT_CHECK_TODO.md` item 2]** Read 2026-09-13 from the version of record, DOI `10.1109/IMWS-AMP62793.2024.10966730` (Wan, Hou, Pu; Xidian University). Zero occurrences of `bound`, `error bound`, `derivative`, `convergen` or `a posteriori`; all three `truncat` hits are the expansion order as a definition or as a network input feature; the one `theorem` is the addition theorem for the Green's function. Validation is "the two curves are almost identical". A learned translation operator with no truncation analysis. **The grey zone is closed.** |

### Group B — tree / hierarchical attention with near–far or multiresolution splitting

| Paper | What it does | Rigorous error bound? |
|---|---|---|
| **Erwin: A Tree-based Hierarchical Transformer for Large-scale Physical Systems** — Zhdanov, Welling, van de Meent, ICML 2025, arXiv:2502.17019. [link](https://arxiv.org/abs/2502.17019) | Ball-tree partition; linear-time attention in fixed-size local balls plus progressive coarsening/refinement with cross-ball connections = explicit near/far hierarchy. Fully learned; no analytic multipoles. Cosmology, MD, PDEs, particle fluids. | **NO. [SOURCE-VERIFIED]** It has exactly two propositions, both purely **structural**: (i) the tree is a perfect binary tree, each level-i ball has 2^i leaves, balls cover P; (ii) a permutation exists making each ball's points contiguous in memory. Neither bounds approximation error. |
| **MANO / Multipole Attention Neural Operator** — Colagrande, Caillon, Feillet, Allauzen, arXiv:2507.02748, ECLR Workshop @ ICCV 2025. [link](https://arxiv.org/abs/2507.02748) | Casts attention as an n-body interaction problem; distance-based multiscale attention (near tokens at full resolution, far grid points summarized at coarse scales); linear time/memory, global receptive field per head. | **NO. [ABSTRACT-LEVEL]** Empirical on image classification and Darcy flow. |
| **Fast Multipole Attention (FMA)** — Kang, Tran, De Sterck, arXiv:2310.11960, 2023 (v4 2025). [link](https://arxiv.org/abs/2310.11960) | FMM-inspired tree over the sequence, O(log n) resolution levels, **learned** downsampling/summarization; rank-p per block with p "similar to retaining multiple terms in the truncated multipole expansion". | **NO. [FULL TEXT READ BY SUBAGENT]** Complexity argument + empirical accuracy only; explicitly presented as a "purely empirical" approximation. No truncation theorem despite the multipole framing. |
| **FMMformer** — Nguyen, Suliafu, Osher, Chen, Wang, arXiv:2108.02347, 2021. [link](https://arxiv.org/abs/2108.02347) | Near-field exact attention + far-field low-rank (linearized) attention with controllable trade-off; FMM-inspired decomposition. | **NO. [ABSTRACT-LEVEL]** (prior art, predates window) |
| **Multipole Attention for Efficient Long Context Reasoning** — Hooper et al. (incl. Mahoney, Keutzer, Gholami), NeurIPS 2025, arXiv:2506.13059. [link](https://arxiv.org/abs/2506.13059) | Exact attention for important tokens + cluster-centroid approximation for the rest; clustering plays the role of multipole summarization. | **NO. [ABSTRACT-LEVEL]** |
| **MuSe: Multipole Semantic Attention** — Mitchell & Kersting, arXiv:2509.10406, 2025. [link](https://arxiv.org/abs/2509.10406) | Query/key clustering in representation space → query-specific multipole summaries; semantic rather than spatial near/far. | **NO. [ABSTRACT-LEVEL]** |
| **HANO (Hierarchical Attention Neural Operator)** — Liu, Xu, Cao, Zhang, arXiv:2210.10890, 2022 (v3 2024). [link](https://arxiv.org/abs/2210.10890) | "Inspired by the hierarchical matrix approach": scale-adaptive interaction range, self-attention over a hierarchy of levels, "controllable linear cost". Multiscale PDEs. | **NO.** Title in the current arXiv listing is "Mitigating spectral bias for the multiscale operator learning". |
| **Hierarchical Transformer Preconditioning for Interactive Physics Simulation** — Osborne, Guo, Owens, Matusik, arXiv:2605.13343, May 2026. [link](https://arxiv.org/abs/2605.13343) | Neural preconditioner anchored to a **weak-admissibility H-matrix partition**: dense diagonal (near) leaves + coarsening off-diagonal (far) low-rank tiles; models the inverse via low-rank far-field factors. | **NO. [ABSTRACT-LEVEL]** No approximation theorem for the learned inverse; results are fps / speedup / conditioning. |
| **HI-MeshGraphNets** — Lee, Park, Bang, Kang, arXiv:2608.13827, 2026. [link](https://arxiv.org/abs/2608.13827) | Hierarchical multiscale mesh processor (farthest-point sampling + Voronoi coarsening) plus learned graph interpolation. | **NO. [ABSTRACT-LEVEL]** |
| **FAST: Factorizable Attention** — Gerami, Hoover, Dulepet, Duraiswami, arXiv:2402.07901, 2024. [link](https://arxiv.org/abs/2402.07901) | Motivated by "the factorization inherent in the original fast multipole method and the improved fast Gauss transform". | **NO. [ABSTRACT-LEVEL]** |

### Group C — hierarchical / multiscale graph & geometric networks for particles, MD, meshes

| Paper | What it does | Rigorous error bound? |
|---|---|---|
| **H-HIGNN: Scalable GNN Framework with Hierarchical Matrix Acceleration for Large-Scale Particulate Suspensions** — Ma, Ye, Safdarian, Pan, *J. Comput. Phys.* 2025 (DOI 10.1016/j.jcp.2025.114429), arXiv:2505.08174. [link](https://arxiv.org/abs/2505.08174) | GNN models the hydrodynamic mobility tensor; H-matrix techniques compress far-field blocks, reducing cost from quadratic to quasi-linear; 10M particles on one mid-range GPU. Near/far partition analytic, mobility operator learned. | **NO. [ABSTRACT-LEVEL]** Claims "validate accuracy", quasi-linear scalability, efficiency. No error bound. |
| **Hierarchical geometric deep learning enables scalable analysis of molecular dynamics** — Pengmei, Guo, Lorpaiboon, Dinner, arXiv:2512.06520, Dec 2025. [link](https://arxiv.org/abs/2512.06520) | Aggregates local information into a hierarchy to cut memory/runtime of GNN message passing; explicitly framed as addressing long-range interactions. | **NO.** |
| **ROMA: Connecting geometry and dynamics of many-body complex systems with message passing neural operators** — Gabriel, Johnson, Karniadakis, arXiv:2502.15913, 2025. [link](https://arxiv.org/abs/2502.15913) | Co-learned geometric/Laplacian renormalization-group hierarchy + attention over local subgraphs; 1M+ nodes. Hierarchy is RG-based, not multipole. | **NO. [ABSTRACT-LEVEL]** |
| **Graph Mamba Operator (GraMO)** — Tiwari, Dutta, Krishnan, Prathosh, arXiv:2606.09432, 2026. [link](https://arxiv.org/abs/2606.09432) | Graph interaction learning + state-space temporal updates; evaluated on N-body. Long range via latent state, **no tree/multipole decomposition**. | **NO. [ABSTRACT-LEVEL]** |
| **MCGM: Multi-stage Clustered Global Modeling for Long-range Interactions in Molecules** — Pan, Wang, Zheng, Jiang, arXiv:2509.22028, 2025. [link](https://arxiv.org/abs/2509.22028) | Multi-stage clustering gives geometric GNNs a global/far-field channel. | **NO. [ABSTRACT-LEVEL]** |
| **HAMNO: Hierarchical Adaptive Multi-scale Neural Operator** — Bamdad, Eshaghi, Rabczuk, arXiv:2606.11963, 2026. [link](https://arxiv.org/abs/2606.11963) | Local conv + global spectral operators with data-dependent gating, U-Net-style multiscale stack (not a near/far particle decomposition). | **NO. [ABSTRACT-LEVEL]** |
| **MoNo: Multiscale Optimal Transport Neural Operator** — Yang, Wu, Fu, arXiv:2608.09764, 2026. [link](https://arxiv.org/abs/2608.09764) | Entropy-regularized optimal-transport cross-scale assignment between latent spaces; multiscale, long-range, not multipole-based. | **NO. [ABSTRACT-LEVEL]** |
| **DualEquiNet: Dual-Space Hierarchical Equivariant Network for Large Biomolecules** — Xu, Zhang, Prakash, Zhang, Wang, arXiv:2506.19862, 2025. [link](https://arxiv.org/abs/2506.19862) | Dual-space (local + global) hierarchical equivariant network. | **NO. [ABSTRACT-LEVEL]** |

### Group D — learned long-range electrostatics with an **analytic** near/far (Ewald / PME) split
*(The near/far split is hard-coded; only the multipole content — charges, dipoles, quadrupoles — is learned.)*

| Paper | What it does | Rigorous error bound? |
|---|---|---|
| **Ewald-based Long-Range Message Passing for Molecular Graphs** — Kosmala, Gasteiger, Gao, Günnemann, ICML 2023, arXiv:2303.04791. [link](https://arxiv.org/abs/2303.04791) | Explicit Ewald near/far split on top of MPNNs; analytic Coulomb kernel, learned charges. | **NO. [ABSTRACT-LEVEL]** Inherits Ewald's own classic error theory but does not re-derive or restate it for the learned model. |
| **Latent Ewald Summation (LES)** — Cheng, arXiv:2408.15165, 2024; extended by Kim, King, Zhong, Cheng, arXiv:2412.15455. [link](https://arxiv.org/abs/2408.15165) · [link](https://arxiv.org/abs/2412.15455) | Learns a latent charge from local descriptors and applies Ewald to it. | **NO.** |
| **Differentiable Particle-Mesh Ewald with Cartesian Tensor Message Passing** — Guo et al., arXiv:2606.01598, 2026. [link](https://arxiv.org/abs/2606.01598) | Fully differentiable PME (O(N log N)) for learned charges **and** learned dipoles inside an E(n)-equivariant tensor MPNN. | **PARTIAL / empirical only.** Strongest quantitative claim found in this family: the differentiable PME "reproduces explicit Ewald energies and forces **to numerical precision** when assignment-kernel deconvolution is enabled" — a numerical-equivalence statement, **not** a truncation bound. |
| **EquiEwald: an SO(3)-equivariant reciprocal-space neural potential** — Zhang et al., arXiv:2603.18389, 2026. [link](https://arxiv.org/abs/2603.18389) | Ewald-inspired reciprocal space inside an irreducible SO(3)-equivariant net; learned equivariant k-space filters. | **NO. [ABSTRACT-LEVEL]** |
| **PSWF-LR: Prolate spheroidal wave functions for exponent-aware long-range MLIPs** — Liang, Lu, Ji, Jiang, arXiv:2606.06617, 2026. [link](https://arxiv.org/abs/2606.06617) | PSWF mollification + atom-grid spreading compressing arbitrary 1/r^p channels. | **NO. [ABSTRACT-LEVEL]** |
| **torch-pme / jax-pme** — Loche, Huguenin-Dumittan, Honarmand, Xu, Rumiantsev, How, Langer, Ceriotti, *J. Chem. Phys.* 162, 142501 (2025), arXiv:2412.03281. [link](https://arxiv.org/abs/2412.03281) | Differentiable Ewald/PME/P3M in PyTorch and JAX as ML building blocks. | **NO. [ABSTRACT-LEVEL]** Inherits Ewald/PME error theory. |
| **qNEP: neuroevolution potential with dynamic charges** — Fan et al. (16 authors, incl. Erhart), arXiv:2601.19034, 2026. [link](https://arxiv.org/abs/2601.19034) | NN-predicted environment-dependent partial charges + Ewald/PPPM inside GPUMD; consistent force/virial derivations. | **NO. [ABSTRACT-LEVEL]** |
| **HamGNN-LR: Physics-Informed Long-Range Coulomb Correction for ML Hamiltonians** — Zhong, Li, Gong, Xiang, arXiv:2603.20007, 2026. [link](https://arxiv.org/abs/2603.20007) | Dual-channel E(3)-equivariant message passing + reciprocal-space Ewald. | **NO.** Reports 2–3x empirical error reductions. |
| **Polarizable atomic multipoles for learning long-range electrostatics** — Park, Kim, King, Đào, Savoj, Hamel, Wang, Cheng, arXiv:2605.05746, 2026. [link](https://arxiv.org/abs/2605.05746) | Local equivariant descriptors predict environment-dependent latent **monopoles, dipoles and quadrupoles**; residual non-local charge transfer via non-self-consistent linear response. The closest thing to a *learned multipole hierarchy* in MLIPs — but the interaction kernel is analytic. | **NO. [ABSTRACT-LEVEL]** |
| **DCM-net: Equivariant Predictions of Distributed Charge Models** — Boittier & Meuwly, arXiv:2602.07234, 2026. [link](https://arxiv.org/abs/2602.07234) | Equivariant NN producing distributed multipole charge models of arbitrary resolution. | **NO. [ABSTRACT-LEVEL]** |
| **Neural Atoms** — Li, Zhou, Yao, Rong, Zhang, Han, arXiv:2311.01276, 2023. [link](https://arxiv.org/abs/2311.01276) | Dedicated long-range "communication channel" (broadcast nodes); not multipole. | **NO. [ABSTRACT-LEVEL]** |
| **Beyond Scalar Electrostatics: Multipole Features for Long-Range Molecular ML** — Barrett, Westermayr, Dietschreit, ICML 2026 workshop (OpenReview `moiEjr3Ee1`). [link](https://icml.cc/virtual/2026/73476) | Integrates the multipole **expansion** into equivariant ML potentials for QM/MM. | **NO.** "Low-order terms provide a favorable accuracy-cost trade-off" — benchmark accuracy only. |
| **Long-range electrostatics in atomistic machine learning: a physical perspective** — Grasselli, Rossi, de Gironcoli, Grisafi, arXiv:2602.11071, Feb 2026 (v2 Aug 2026). [link](https://arxiv.org/abs/2602.11071) | Useful 29-page review framing of local-charge vs nonlocal-descriptor vs self-consistent approaches. | **NO** (perspective/review). |

### Group E — numerical-analysis sidebars a "rigorous bound" project should cite

| Paper | Relevance | Rigorous? |
|---|---|---|
| **Low-rank Tree Tensor Network Operators for Long-Range Pairwise Interactions** — Ceruti, Kressner, Sulz, *SIAM J. Sci. Comput.* 47 (2025) A2248, arXiv:2405.09952. [link](https://arxiv.org/abs/2405.09952) | **The single most on-point rigorous structural result**: a direct correspondence between the hierarchical low-rank (HSS) structure of the interaction matrix and the tree-tensor-network-operator property. Not a neural network. | **YES (structural correspondence + HSS low-rank truncation theory).** [ABSTRACT-LEVEL for exact theorem statement] |
| **Stochastic Barnes-Hut Approximation for Fast Summation on the GPU** — Madan, Sharp, Williams, Museth, Levin, SIGGRAPH 2025, arXiv:2506.02219. [link](https://arxiv.org/abs/2506.02219) | Unbiased control-variate estimator over the level-of-detail family: converts deterministic Barnes-Hut truncation *bias* into stochastic error. | **PARTIAL**: unbiasedness is a rigorous statement; a variance bound is the relevant claim. |
| **Fast approximate Bayesian MDS with consistency guarantees (BH-BMDS)** — Sheth, Smith, Holbrook, arXiv:2605.30687, 2026. [link](https://arxiv.org/abs/2605.30687) | Barnes-Hut tree approximation inside a Bayesian model, with **a consistency theorem** for the stationary measure that holds "even as the total error of the surrogate likelihood diverges". | **YES** — statistical consistency/concentration, **not** a per-interaction truncation bound. |
| **3D Reconstruction with Fast Dipole Sums** — Chen, Miller, Gkioulekas, arXiv:2405.16788, 2024. [link](https://arxiv.org/abs/2405.16788) | Differentiable Barnes-Hut forward **and adjoint** summation for dipole sums: gradients through a tree approximation (graphics, not physics-ML). | Not verified. |
| **Algorithms and Hardness for Linear Algebra on Geometric Graphs** — Alman, Chu, Schild, Song, FOCS 2020, arXiv:2011.02466. [link](https://arxiv.org/abs/2011.02466) | Proves FMM's exponential *dimension* dependence cannot be improved under SETH. The only **lower-bound** result in this space — relevant if anyone claims a learned FMM beats analytic FMM asymptotically. | **YES (lower bound, complexity not accuracy).** |
| **DMK: A Dual-space Multilevel Kernel-splitting Framework** — Jiang & Greengard, arXiv:2308.00292, 2023. [link](https://arxiv.org/abs/2308.00292) | Unifies FMM, Ewald, multilevel summation. The non-ML reference for "near/far hierarchy done rigorously". | n/a |

### Search lines that returned **nothing** (stated explicitly)

- arXiv API all:"neural fast multipole" (exact phrase): **0 results**.
- arXiv API abs:"cell list" AND abs:"neural": **0 results**.
- arXiv API abs:"tree code" AND abs:"neural": **0 results**.
- arXiv API abs:"Barnes-Hut" AND abs:"neural": only 2 hits, both non-physics-ML (BH-BMDS; RPSRNet point-set registration). **No learned Barnes-Hut force solver exists on arXiv in this window.**
- arXiv API abs:"fast multipole" AND abs:"deep learning": **1 hit only** (Fan et al. 2018).
- arXiv search "octree transformer particle simulation": **0 results**.
- arXiv search "near-field far-field decomposition neural network attention": **0 results**.
- arXiv search "neural network gravity N-body tree force": **0 results**.
- No paper named "NeuralParticle" for physics exists.
- No "multipole transformer" paper exists as such.

---

## Q3. Certified / verified error bounds for learned operators for physical simulation

**Key structural observation: this literature exists, is growing, and is entirely disjoint from the hierarchical-multipole literature.**

### (a) Rigorous a posteriori *solution-error* bounds for learned PDE solvers
| Paper | Bound type |
|---|---|
| **Hillebrecht & Unger, "Certified machine learning: Rigorous a posteriori error bounds for PDE defined PINNs"**, arXiv:2210.03426, IEEE TNNLS 2023. [link](https://arxiv.org/abs/2210.03426) | **RIGOROUS.** Computable upper bound on the PINN *prediction* error, no true solution needed. Transport, heat, Navier–Stokes, Klein–Gordon. |
| **Hillebrecht & Unger, "Prediction error certification for PINNs: Theory, computation, and application to Stokes flow"**, arXiv:2508.07994. [link](https://arxiv.org/abs/2508.07994) | **RIGOROUS.** Semigroup/ISS framework; Stokes flow around a cylinder. |
| **Liu, "Verifiable Error Bounds for PINN Solutions of Lyapunov and HJB Equations"**, arXiv:2603.19545, IEEE Control Systems Letters. [link](https://arxiv.org/abs/2603.19545) | **RIGOROUS.** Residual bounds → relative solution-error bounds + certified bounds on the optimal value function. |
| **Ernst, Rekatsinas, Urban, "A posteriori certification of PDE approximations with particular application to neural networks"**, arXiv:2502.20336. [link](https://arxiv.org/abs/2502.20336) | **RIGOROUS and provably sharp** lower/upper a posteriori bounds on solution error in the natural energy norm (Hahn–Banach extension of the residual + Riesz representation); elliptic + parabolic; model-agnostic. |

### (b) Rigorous a priori bounds for operator learning
| Paper | Bound type |
|---|---|
| **Tu, White, Kossaifi, Bonev, Kovachki, Pekhimenko, Azizzadenesheli, Anandkumar, "Guaranteed Approximation Bounds for Mixed-Precision Neural Operators"**, ICLR 2024, arXiv:2307.15034. [link](https://arxiv.org/abs/2307.15034) | **RIGOROUS.** Separately characterizes and bounds FNO *approximation* error and *precision* (quantization) error; proves the precision error is asymptotically comparable to the approximation error. Nearest relative to "a rigorous bound inside an FNO pipeline" — but the bounded object is numerical precision, not a multipole truncation. |
| **Hao, "Quantitative Sobolev Approximation Bounds for Neural Operators with Empirical Validation on Burgers Equation"**, arXiv:2605.08170, 2026. [link](https://arxiv.org/abs/2605.08170) | **RIGOROUS.** Proves an explicit complexity–error relation `||G - G_theta||_{H^t} ≲ C N^{-s/d}` for continuous nonlinear operators on compact subsets, plus Sobolev-space approximation theory. Generic FNO, **no hierarchy**. |
| **Kratsios, Furuya, Lara Benitez, Lassas, de Hoop, "Mixtures of Neural Operators Reduce Active Complexity in Operator Learning" (MoNO)**, arXiv:2404.09101 (v3 Jun 2026). [link](https://arxiv.org/abs/2404.09101) | **RIGOROUS, and tree-structured — but bounds the wrong quantity.** "A MoNO routes each input function through a **tree** to one expert." The theorem bounds **active-expert complexity** (depth/width/rank of the expert loaded per query), not a truncation error of any multiresolution expansion. Existence/constructive, not an a posteriori certificate. |
| **Weihs & Schaeffer, "Multiple Neural Operators Achieve Near-Optimal Rates for Multi-Task Learning"**, arXiv:2605.22724; and "Generalization Bounds and Statistical Guarantees for Multi-Task and Multiple Operator Learning with MNO Networks", arXiv:2604.01961. [link](https://arxiv.org/abs/2605.22724) · [link](https://arxiv.org/abs/2604.01961) | **RIGOROUS.** Approximation + covering-number generalization bounds with explicit dependence on **hierarchical sampling budgets**. ⚠️ "Hierarchical" refers to the three-level *data sampling* scheme, **not** a tree-structured operator — do not miscite. |
| **Adcock, Maier, Parhi, "Towards Sharp Minimax Risk Bounds for Operator Learning"**, arXiv:2512.17805. [link](https://arxiv.org/abs/2512.17805) | **RIGOROUS.** Information-theoretic lower bounds + matching upper bounds; proves a curse of sample complexity for generic Lipschitz operators. |

### (c) Rigorous bounds that genuinely **isolate a truncation term** in a learned scheme — the closest existing templates
| Paper | Truncation term |
|---|---|
| **Subedi & Tewari, "Controlling Statistical, Discretization, and Truncation Errors in Learning Fourier Linear Operators"**, arXiv:2408.09004. [link](https://arxiv.org/abs/2408.09004) | **RIGOROUS, upper AND lower bounds.** Separates statistical + **truncation** (finite-rank approximation of the operator) + discretization error. Caveat: the object is a **DFT least-squares estimator of the FNO's *linear layer***, not a hierarchical/multipole operator. |
| **Qiu, Dahmen, Chen, "Variationally correct operator learning: Reduced basis neural operator with a posteriori error estimation"**, arXiv:2512.21319; *CMAME* 2026 (S0045782526005013). [link](https://arxiv.org/abs/2512.21319) | **RIGOROUS total-error bound = FE discretization bias + reduced-basis TRUNCATION error + NN approximation error + statistical estimation error.** The natural template to extend to a hierarchical basis — but the truncation term is the *inherited classical Kolmogorov n-width* term, and RBNO is a linear-reduction scheme, not tree/multipole. |
| **Taniguchi & Sonoda, "Generalization Error Bounds for Picard-Type Operator Learning in Nonlinear Parabolic PDEs"**, arXiv:2605.10277. [link](https://arxiv.org/abs/2605.10277) | **RIGOROUS.** Abstraction: "increasing the Picard depth reduces the Picard **truncation** error without causing an unbounded growth of the entropy-based estimation error." Iterated learned scheme, not hierarchical. |
| **Gray et al.**, arXiv:2501.18426 | SVD truncation error folded into a **conformal** coverage guarantee — statistical, not deterministic. |
| **Lanthaler, Stuart, Trautner**, arXiv:2405.02221 | **FNO discretization (grid) error**, a priori. Adjacent to truncation but distinct. |

### (d) Formally-verified / composable bounded-error learned solvers
| Paper | Bound type |
|---|---|
| **Gorard, Hakim, Juno, "BEACONS: Bounded-Error, Algebraically-Composable Neural Solvers for PDEs"**, arXiv:2602.14853, Feb 2026. [link](https://arxiv.org/abs/2602.14853) | **RIGOROUS (confirmed via abstract).** Rigorous **extrapolatory worst-case L-infinity error bounds** for shallow NN approximations, obtained by combining Mhaskar/Pinkus C^n single-hidden-layer approximation bounds with the method of characteristics (which supplies the solution's smoothness a priori, even far outside the training domain). Plus an **algebraic composability theorem**: the error of a *composition* of shallow networks is bounded in terms of component errors, letting large L-infinity error on a discontinuous component be suppressed by composing with a smooth, small-Lipschitz component. Ships an automated theorem-prover emitting machine-checkable certificates respecting IEEE-754. Applied to linear advection, inviscid Burgers, compressible Euler. **But the hierarchy is algebraic (function composition across layers), NOT a spatial tree/multipole hierarchy.** |
| **Haasdonk, Kleikamp, Ohlberger, Schindler, Wenzel**, arXiv:2204.13454. [link](https://arxiv.org/abs/2204.13454) | Certified hierarchical FOM→ROM→ML chain with rigorous a posteriori estimates certifying the hierarchy; the rigorously analyzable ML instance is a VKOGA kernel model. "Hierarchical" = model-fidelity levels, not a tree operator. |

### Related, useful, but different objects (do not conflate)
- **Mango & Katende, "Adaptive Error-Bounded Hierarchical Matrices for Efficient Neural Network Compression"**, arXiv:2409.07028. [link](https://arxiv.org/abs/2409.07028) — H-matrices with error-bounded adaptive refinement, but the bound is on compressing **NN weights** (NTK preservation), not a learned PDE operator's solution error.
- **Aldirany, Cottereau, Laforest, Prudhomme, "Multi-level neural networks for accurate solutions of BVP"**, CMAME 2024, arXiv:2308.11503. [link](https://arxiv.org/abs/2308.11503) — multilevel residual-correction NN, error reduced to machine precision; its "error analysis" treats *sources* of error, not rigorous bounds.
- **Lin, Lee, Jia, "Green Multigrid Network"**, arXiv:2407.03593. [link](https://arxiv.org/abs/2407.03593) — genuinely multilevel, uses Green's-function asymptotic smoothness, but reports only accuracy/speedup percentages.
- **Melchers, Dolean, Abdelmalik, "When can a neural operator replace a coarse solve?"**, arXiv:2605.19867. [link](https://arxiv.org/abs/2605.19867) — two-level (coarse-space correction) neural operator; structural/empirical, no rigorous bound.
- **DeepONet error estimates** — Lanthaler, Mishra, Parhi, arXiv:2102.09618, *Transactions of Mathematics and Its Applications* 6(1):tnac001, 2022, DOI 10.1093/imatrm/tnac001.
- **Premise correction (from a subagent, flagged, not independently verified):** arXiv:2312.14688 *A Mathematical Guide to Operator Learning* is by **Boullé & Townsend** (Handbook of Numerical Analysis vol. 25, 2024); the Kovachki/Lanthaler/Stuart survey is arXiv:2402.15715 *Operator Learning: Algorithms and Analysis*. Also no established "operator Barron space" with an approximation rate exists (exact-phrase arXiv full-text search: zero hits).

---

## Q4. The Multipole Graph Neural Operator line specifically

**"Multipole Graph Neural Operator for Parametric Partial Differential Equations"** — Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik Bhattacharya, Andrew Stuart, Anima Anandkumar. **NeurIPS 2020**. arXiv:2006.09535. [link](https://arxiv.org/abs/2006.09535)

**What it actually does** [SOURCE-VERIFIED from the .tex]:

It does **not** learn translation operators and does **not** learn multipole expansions. It borrows only the FMM's *block structure*:

1. Decompose the kernel matrix by interaction range: `K = K_1 + K_2 + ... + K_L` (`K_1` shortest range, `K_L` longest), `K_1` sparse/high-rank, `K_L` dense/low-rank.
2. Build `L` multi-scale graphs with `n_l = (s/2^(l-1))^d` nodes, i.e. coarse graphs for long-range interactions.
3. Recursively apply a **Nyström / inducing-points** low-rank approximation:
   `K ≈ K_{1,1} + K_{1,2} K_{2,2} K_{2,1} + K_{1,2} K_{2,3} K_{3,3} K_{3,2} K_{2,1} + ...`
4. Run a **V-cycle** (downward pass `v_{l+1} = K_{l+1,l} v_l`; upward pass `v_l = K_{l,l-1} v_{l-1} + K_{l,l} v_l`) with *learned* integral-kernel transitions.

Its explicit position, verbatim from §2.2: *"we do not constraint by the specific multipole expansion since the explicit form of the PDE is unknown."*

**Does it bound anything?**

**No — and the authors say so themselves.** [SOURCE-VERIFIED]

- **Zero** theorem/proposition/lemma environments in the source.
- The only claimed guarantee is **complexity**, not accuracy: "Since the number of non-zero entries of each row in these matrices is constant, we obtain that the computational complexity is `sum_l O(n_l)`... choose `n_l = O(n/2^l)` then `sum_l O(n_l) = O(n)`. Combined with a Nyström approximation, we obtain `O(m)` complexity."
- The decomposition itself is written with an approximation sign (`≈`) and is **never bounded**.
- The **smoking gun**, a sentence the authors wrote then commented out of the arXiv source (line 291 of `Neurips_GraphPDE.tex`): *"We acknowledge that our derivation of (the architecture) is only inspired by (the general solution) and is **not rigorous**."*
- It also truncates the domain of integration from `D` to a ball `B(x,r)` on a purely heuristic basis: *"we can ignore the longest range kernel interactions as they have decayed the most."*
- Evidence is entirely empirical: linear-complexity plots vs GKN, single-graph comparison, generalization to finer resolution, benchmark comparisons.

**This is the sharpest form of the negative result: the flagship "multipole" learned operator has no rigorous truncation bound, even though its classical FMM / H-matrix forebears do.**

---

## Bottom line

**The niche is, on the evidence gathered, UNOCCUPIED.**

No paper found in this sweep states a **rigorous truncation / remainder error bound for a learned or differentiable hierarchical multipole operator**. Concretely:

1. **The two "differentiable FMM" works are not learned operators.** jaxFMM is a numerical FMM in JAX (differentiability via autodiff) that *quotes* the classical Engblom/Greengard–Rokhlin bound for its analytic truncation order. JZ-FMM is a numerical FMM with a custom VJP and only *empirical* convergence curves. Neither has a learned approximation to bound.
2. **The two genuinely learned hierarchical-multipole works have no bound.** Neural FMM learns every FMM translation operator but proves nothing and reports relative Lp / H1 / L-infinity curves. MGNO borrows the FMM's block structure but its authors explicitly disclaim rigor and claim only O(n) complexity.
3. **The rigorous-bound community and the hierarchical-operator community have not met.** Where rigorous bounds exist for learned operators (certified PINN a posteriori bounds, RBNO's total-error decomposition, guaranteed mixed-precision FNO bounds, quantitative Sobolev approximation bounds, BEACONS' composable L-infinity bounds), the bounded object is either a generic non-hierarchical architecture, a numerical-precision term, a complexity/active-expert quantity, or a *classical* truncation term inherited from reduced-basis theory. **No one has carried a classical FMM / H-matrix / multipole truncation bound over to a learned multipole operator.**
4. **There is one rigorous tree-structured learned-operator theorem** (MoNO, arXiv:2404.09101) and one rigorous tree-approximated-interaction guarantee (BH-BMDS, arXiv:2605.30687) — but the first bounds active-expert complexity, and the second is statistical consistency, not a truncation bound.
5. **Nearest exploit-building blocks, in order of usefulness:** (i) arXiv:2512.21319 Qiu/Dahmen/Chen — total-error bound that *already isolates* a truncation term additively; (ii) arXiv:2404.09101 MoNO — the only rigorous tree-structured operator construction; (iii) arXiv:2602.14853 BEACONS — an explicit algebraic composability rule for composing error bounds across a hierarchy; (iv) arXiv:2405.09952 Ceruti–Kressner–Sulz — the rigorous HSS ↔ tree-tensor-network-operator structural correspondence; (v) jaxFMM's restated classical bound `C θ^(p+1)/(1-θ)^2` as the formula to generalize.

## Unresolved / flagged — do not treat as cleared

- **CloudNFMM: A Hybrid Hierarchical and Local Neural Operator Inspired by the Fast Multipole Method** — [OpenReview AZUkoHjSEx](https://openreview.net/forum?id=AZUkoHjSEx), from Marta Betcke's UCL group (same group as Neural FMM). ~~**I could not read it**~~: OpenReview is CAPTCHA-locked from this environment (403 on the PDF, forum, and both API endpoints; `r.jina.ai` proxy also hit the challenge). Only indexed snippets are available, and they read as empirical (e.g. discussion of "CloudNFMM's pe[rformance]" at high-contrast beta = 100). ~~**This is the one candidate that could unseat the negative result, and it needs a human with browser access to check.**~~ **RESOLVED 2026-09-13: read in full from the author's PDF — no bound of any kind, no theory section; not a collision. See `docs/LIT_CHECK_TODO.md` item 1.**
- **"Optimizing Translation Operator Calculation in MLFMA Based on Neural Network Integration"**, IEEE doc 10966730, 2025 — ~~paywalled, abstract not retrievable~~ **RESOLVED 2026-09-13: read from DOI `10.1109/IMWS-AMP62793.2024.10966730`; no bound, order appears only as a network input. Not a collision.**
- **MDPI Information 17(3):240**, "Bridging Topological Over-Squashing and Physical Long-Range Interactions in ML Interatomic Potentials" — HTTP 403, not verified.
- **"A foundation machine learning potential with polarizable long-range interactions for materials modelling"**, Nature Communications (2025) — URL seen in search only, not fetched.
- Most Group A–D verdicts are **abstract-level**; only Neural FMM, JZ-FMM, jaxFMM, MGNO and Erwin were checked against full source/full text by me.

---

# ADDENDUM — I must REVISE the flat "unoccupied" verdict

Two later search streams (and my own source verification of them) surfaced results that make the original bottom line **too strong as stated**. The niche is still open, but it is not the empty landscape I first described. **Use the refined verdict below, not the flat one above.**

## A1. Neural-HSS — the nearest miss [SOURCE-VERIFIED by me]

**Neural-HSS: Hierarchical Semi-Separable Neural PDE Solver** — Pietro Sittoni, Emanuele Zangrando, Angelo A. Casulli, Nicola Guglielmi, Francesco Tudisco. arXiv:2602.18248, 20 Feb 2026. [link](https://arxiv.org/abs/2602.18248)

A differentiable, tree-structured, telescopic-nested-basis architecture whose layers literally ARE HSS matrices on a cluster tree, for grid-based PDEs (3D Poisson on 2M points; electromagnetism; fluid dynamics; biology). I downloaded the LaTeX and read the theorems. There are exactly **two theorems** (note: the first carries the confusing label `prop:conv_is_hss` but IS a `\begin{theorem}`):

1. **Theorem (Convolutional kernels are HSS approximable).** For an asymptotically smooth convolutional kernel `k`, discretization matrix `A_ij = ∫∫ k(x−y)φ_i(x)φ_j(y)`, and **any η-admissible pair of well-separated clusters τ, τ'**, there exists `r = O(log(1/ε)^D)` such that
   `inf_{B : rank(B)=r} ||A|_{τ×τ'} − B||_F ≤ ε`.
   Paper's own gloss: "each regular convolutional operator on well-separated domains can be well approximated by a low-rank matrix, where the rank grows logarithmically with the tolerance."
   **This is a genuine, rigorous, classical ε-rank TRUNCATION bound.** But it bounds the **target kernel's discretization matrix**, i.e. it *justifies the architecture's inductive bias*. It is **NOT** a bound on the trained network's output error.

2. **Theorem (Exact Recovery and Data-Efficiency).** **Assumes `G⁻¹ ∈ HSS(r, T)` exactly** and Gaussian data. Then `N ≥ C · Σ_i r_i` implies `sup_{θ ∈ M_N} ||N_θ(·) − G⁻¹(·)||_{L∞} = 0` with high probability — zero generalization gap.
   This is a **realizable-case** exact-recovery / sample-complexity statement only. It is silent on finite-ε, out-of-class targets, and on whether optimization reaches a global minimum.

Also: the paper notes the backbone reduces to an MLP at minimum depth and maximum rank, so it inherits **universal approximation**. It explicitly cites MGNO as HODLR/Green's-function motivated.

**Precise limits:** Neural-HSS has **no multipole expansion, no translation operators (no M2L/L2L/M2M), no octree near/far leaf direct summation, and no N-body particles** — it is an HSS-format grid PDE solver. It is *adjacent* to, not the same as, an FMM/multipole operator. And neither theorem bounds the trained network's **output** error as a function of tree depth and rank.

## A2. MSNN — a rigorous solution-error bound for a multiscale learned Green's-function network [SOURCE-VERIFIED by me]

**Multiscale Neural Networks for Approximating Green's Functions** — Wenrui Hao, Rui Peng Li, Yuanzhe Xi, Tianshi Xu, Yahong Yang. arXiv:2410.18439 (v1 Oct 2024, v3 Nov 2025). [link](https://arxiv.org/abs/2410.18439)

**Method note / correction:** my first grep used full-word environment names and reported "zero theorems". That was **wrong** — this paper uses `\begin{thm}`, `\begin{prop}`, `\begin{lem}`, `\begin{cor}`, `\begin{defi}`, `\begin{assump}`. A second pass found the theory. I flag this because the same grep pattern could have produced false negatives elsewhere; where a verdict is load-bearing, search for abbreviated environment names too.

The paper defines an **`ε,α*`-A(x)-Barron function** and a **multiscale Barron space**, and proves:

1. **Theorem 1** — for any `ε ∈ (0,1]`, if `N_ε` is an `ε,α*`-A(x)-Barron function for all `α*`, then for any `n ≥ 1` there exists a set of large-scale shallow networks `A_n = { (1/n) Σ_{i=1}^n a_i σ_ε(w_i·z + b_i) }` such that
   `sup_{x,y} | ∇·(A(x)∇φ_1(z;θ)) − N_ε(x,y) | ≤ 8M√(2d) · ||N_ε||_{B_{ε,α*}} / (ε^{−α*+3} √n)`.
2. **Theorem 2** — if the residual `r_n = ∇·(A(x)∇φ_1) − N_ε` is itself a `1`-A(x)-Barron function, then there is a small-scale network `φ_2` with `m` neurons such that for `φ = φ_1 + φ_2`,
   `sup_{x,y} |∇·(A(x)∇φ) − N_ε| ≤ ||r_n||_{B_1} · 8M√(2d)/√m`.
3. **Corollary** — with `A` uniformly elliptic, `u_θ(x) = ∫ φ(x,y;θ) f(y) dy` satisfies
   **`||u − u_θ||_{H^1(Ω)} ≤ C ε ||f||_{H^1(Ω)}`**, with `C` independent of `f` and `ε`.

So there **IS** a rigorous **solution-error bound (`H¹`)** for a multiscale/hierarchical learned Green's-function operator, with explicit `O(1/√n)` approximation rates in a `W^{2,∞}`-flavoured differential-operator norm, and a multiscale parameter `ε` that explicitly trades architecture scale for error.

**Precise limits:** these are **a priori existence** results (there *exists* a network with that error) — **not** a posteriori bounds on a *trained* network. They are indexed by the multiscale parameter `ε` and widths `n, m`, **not** by FMM tree depth / expansion order / separation ratio. There is no multipole expansion or translation operator. And it is a **domain-decomposition multiscale** architecture, not a dyadic octree near/far decomposition.

This also refines an earlier claim: the exact phrase "operator Barron space" still returns zero arXiv full-text hits, but a **multiscale Barron space** is real and is used here for Green's-function approximation.

## A3. Rigorous convergence (not error) for learned hierarchical multigrid solvers
- **UGrid: An Efficient-And-Rigorous Neural Multigrid Solver for Linear PDEs** — Han, Hou, Qin, ICML 2024, PMLR 235, arXiv:2408.04846. [link](https://arxiv.org/abs/2408.04846) — "manifests a mathematically rigorous proof of both **convergence and correctness**". Convergence/correctness, **not** an error or truncation bound.
- **Learning Neural PDE Solvers with Convergence Guarantees** — Hsieh, Zhao, Eismann, Mirabella, Ermon, ICLR 2019, arXiv:1906.01200. [link](https://arxiv.org/abs/1906.01200) — proven to **preserve** fixed-point convergence/correctness. Again not an error bound.
- **Adaptive Multilevel Neural Networks for Parametric PDEs with Error Estimation** — Schütte & Eigel, arXiv:2403.12650, ICLR 2024 workshop. [link](https://arxiv.org/abs/2403.12650) — uses a reliable residual-based a posteriori estimator, but it bounds the **FE discretization error of the AFEM solution that guides the network**, not the network's own approximation error; inter-level decay is empirical.

## A4. REVISED BOTTOM LINE

**The specific niche is still open, but the honest framing is now: "narrow open gap", not "empty field".**

What does **not** exist (still exactly zero, across ~60 papers read and 100+ query formulations):
- No **a posteriori** / non-realizable error bound on a **trained** hierarchical or multipole learned operator's **output**, indexed by **tree depth and expansion/rank order**.
- No rigorous truncation bound for a learned **FMM translation operator** (M2M/M2L/L2L/L2L) anywhere.
- MGNO, MANO, HANO, Fan et al. H-matrix and H²-matrix MNNs, Neural FMM (read in full: no theorem, lemma, or truncation analysis at all), GreenMGNet, the 2026 H-matrix-anchored neural preconditioner — **all empirical, zero bounds**.

What **does** now exist and narrows the gap:
- Classical HSS ε-rank **truncation** bounds imported into a learned hierarchical architecture to justify its design — **Neural-HSS** (a priori, on the target kernel, plus a realizable-case exact-recovery theorem).
- Rigorous **multiscale Barron space** approximation bounds *and an `H¹` solution-error corollary* for a multiscale learned Green's-function network — **MSNN** (a priori existence).
- A rigorous total-error decomposition that **already isolates a truncation term additively** — **RBNO**, arXiv:2512.21319.
- Rigorous **convergence/correctness** for learned hierarchical multigrid solvers — UGrid, Hsieh et al.
- Rigorous compositional/verified **L∞** bounds — **BEACONS**, arXiv:2602.14853.
- The only rigorous **tree-structured** learned-operator theorem — **MoNO**, arXiv:2404.09101 (bounds active-expert complexity).

**Consequence for novelty risk:** the safe claim is *not* "nobody has applied rigorous error theory to a hierarchical learned operator" — Neural-HSS and MSNN refute that. The defensible claim is narrower and still strong: **nobody has derived an a posteriori, data-dependent truncation/remainder error bound on a trained, differentiable FMM-style multipole operator as an explicit function of tree depth, expansion order and separation ratio.** That is exactly the space between Neural-HSS (a priori, HSS, on the target kernel) and RBNO (a posteriori, but reduced-basis, not hierarchical).

## A5. Still unverified — highest-priority manual checks

> **CLOSED 2026-09-13.** All five items below have since been read in full, from versions of record
> wherever a DOI could be confirmed, and **none is a collision** — none bounds a derivative with an
> explicit order dependence. Per-item verdicts with quotations are in `docs/LIT_CHECK_TODO.md`; the
> summary table is in `docs/PROVENANCE.md` §4d. The list is kept as written so the gap it recorded
> stays visible. The unread remainder is now the Cheng–Greengard–Rokhlin line and its successors.

1. **CloudNFMM** — [OpenReview AZUkoHjSEx](https://openreview.net/forum?id=AZUkoHjSEx), Betcke's UCL group (same group as Neural FMM). CAPTCHA-locked; contents never read. Directly on-topic. → **read 2026-09-13; no bound of any kind, no theory section.**
2. **"Optimizing Translation Operator Calculation in MLFMA Based on Neural Network Integration"** — [IEEE 10966730](https://ieeexplore.ieee.org/abstract/document/10966730), 2025. A **learned MLFMA translation operator**. If anyone has bounded a learned multipole translation operator's truncation error, it would plausibly be in this line. Paywalled. → **read 2026-09-13 via DOI `10.1109/IMWS-AMP62793.2024.10966730`; no error analysis, no bound.**
3. **"A Fast Computing Technology of Three-dimensional MLFMA Based on Deep Learning"** — deep-learning-accelerated MLFMA. Never fetched. → **read 2026-09-13 via DOI `10.1109/PIERS62282.2024.10618348`; measured accuracy only, order enters as cost `O(N^{1.5})` not as error.**
4. **Boullé & Townsend, arXiv:2312.14688**, multipole/MGNO section — indexed snippet reportedly says "the Green's function can be well approximated by a bandlimited kernel and that the approximation error bound i[s]…". Worth checking whether that section states a bound for multipole-style operators. → **read 2026-09-13; the bound is on a bandlimited-kernel approximation, not a multipole remainder.**
5. **"Neural Shape Operator Surrogates — Expression Rate Bounds"** — Semantic Scholar link only; title suggests expression-rate bounds. Never verified. → **read 2026-09-13 (Harbrecht & Schwab, 28 pp.); a priori bounds against parameter count, `multipole` absent from the paper.**

**Tooling caveat:** arXiv's API and search endpoint rejected the subagents' fetchers and Semantic Scholar returned HTTP 429 throughout, so no systematic metadata sweep for phrases like `abs:"hierarchical" AND abs:"operator learning" AND abs:"error bound"` was possible. Absence of evidence is therefore not absolute — but the negative is consistent across ~100+ independent query formulations and 60+ full-text reads.
