Yuchen Wang
Department of Computer Science and Technology
Tsinghua University
Beijing 100084, China
yagamilight0620@qq.com

27 December 2026

The Editors
Astronomy and Computing
Elsevier

**Re: “A Second-Derivative Remainder Bound for Differentiable Barnes–Hut Gravity, with Validation to 16.7 Million Particles” — Full Length Article**

Dear Editors,

On behalf of my co-author, Dr Xin Wang, I am pleased to submit our manuscript for consideration as a Full Length Article in *Astronomy and Computing*.

We are submitting it as a Full Length Article rather than a Software Release Paper because the scientific contribution is an error theorem for differentiable hierarchical gravity and its quantitative validation on cosmological N-body data. The open-source implementation is the vehicle for that validation. The manuscript is not presented as a standalone software-package release, and the claims do not depend on treating it as one.

Gradient-based inference differentiates the force, so what enters a vector–Jacobian product is the tidal tensor, the second derivative of the potential. Published remainder bounds for tree and fast-multipole operators control the potential or the force. We derive a per-interaction remainder bound for the second derivative of a truncated multipole expansion about the centre of mass. The bound is Dehnen-shaped but one derivative higher, with exact per-order constants and explicit dependence on multipole order, size-to-distance ratio, and the cell's mass distribution. We implement the operator in Laniakea-HMMP and report four results:

- The bound has no violations on controlled single cells, where it is 11–48 times loose, and on the 1.64 million far interactions admitted by a real CAMELS snapshot at 2.3 million particles. Median looseness is 426 and 436 on the 2.3 and 16.7 million particle snapshots.
- The control length is the distance from the centre of mass to the farthest particle, not the cell's geometric size. A size-based opening test at fixed opening angle is therefore not a fixed error bound.
- Sampled comparisons with brute-force summation validate the complete operator's force and its Jacobian to 16.7 million particles. The tests also characterise the tail: the worst node is 10–35 times worse than the mean.
- Self-certification by the operator's own next-order surplus looks reasonable at the median but understates the worst-node error by five orders of magnitude. We report this negative result because an error estimator is not a substitute for a bound.

We are explicit from the abstract onward about the scope of the theorem. The bound is structural rather than numerical: it fixes the scaling and the geometry dependence, and it is conditional on assumptions A1–A3, while an absolute constant for the complete operator remains uncomputed. The per-interaction bound does have exact constants and is verified against measured remainders. The complete-operator error figures at scale are measurements against brute-force summation, not evaluations of the bound. We think this distinction matters for readers who will use the operator inside inference pipelines.

The work sits at the intersection of computational astrophysics and astronomical software that defines *Astronomy and Computing*. It supplies an error statement for the second derivative that production gravity solvers and gradient-based inference both consume, tests it on a real CAMELS snapshot, and gives an open implementation that makes the tests reproducible. We also state clearly what is classical: the first-derivative force remainder is Dehnen's, and our claims are limited to the second-derivative bound, its exact constants, the centre-of-mass-versus-size distinction, and the per-interaction verification.

All code, analysis scripts, and per-result provenance are publicly available at <https://github.com/Apple-TWININGS/Laniakea-HMMP> under the release tag `v1.7-paper`, which contains the geometry correction used for every accuracy result. The manuscript sources are in the same repository. The project carries an Apache License 2.0 and a `docs/PROVENANCE.md` file that maps measured numbers to the script and output that produced them. The CAMELS data analysed here are publicly released by the CAMELS collaboration. No private repository link or request-based access is required.

We suggest the following reviewers for their expertise in hierarchical N-body error analysis and differentiable multipole methods:

- **Walter Dehnen** (LMU Munich) — multipole force algorithms and truncation error analysis.
- **John K. Salmon** (Princeton University) — treecode acceptance criteria and error bounds.
- **Volker Springel** (Max Planck Institute for Astrophysics) — cosmological N-body simulation and gravity solvers.
- **Jens Stücker** (University of Vienna) — hierarchical gravity and differentiable N-body methods.
- **Robert Kraft** (University of Vienna) — fast multipole methods and differentiable software.

The manuscript is original, is not under consideration for publication elsewhere, and all authors have approved its submission. We would be glad to answer any questions.

Sincerely,

Yuchen Wang
(on behalf of all authors)
