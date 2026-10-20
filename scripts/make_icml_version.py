"""Generate the ICML-format version of the paper from the AAS version, without duplicating numbers.

Why a generator rather than a hand-maintained second file: `paper.tex` is the single source of truth
for every measured number, and this session has already spent hours repairing numbers that drifted
away from their artifacts. Rewriting prose for a second venue is where numbers silently change, so
the ICML version is *derived* by

  * taking the main body verbatim, and
  * DELETING whole subsections whose detail already lives in the shared `appendices.tex`,

rather than by paraphrasing. Everything that survives is byte-identical to the AAS version. The two
venue-specific pieces -- the abstract and the Related Work section -- are written here on purpose,
because that is exactly where the framing has to differ.

Run:  python scripts/make_icml_version.py
Then: tectonic paper_icml.tex   and check the 8-page limit.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(REPO, "paper.tex")
OUT = os.path.join(REPO, "paper_icml.tex")

# Subsections compressed to a labelled stub in the ICML main text: `appendices.tex` carries the
# detail, and the 8-page limit is binding. A *stub* rather than a deletion, because appendices.tex
# cross-references these labels -- deleting the block outright leaves dangling \ref{}s.
# ⚠️ 每一条 stub 文案都必须是 **raw 字符串**（r"…"）。这些文案里含 LaTeX 的引用命令，
# 少了那个 r，反斜杠转义会被 Python 当成控制字符 —— 实测就是这里出过一次：
# 某一条漏了 r，于是 paper_icml.tex 里出现了一个裸回车字节（**全文件唯一一个**），
# 把一处 Appendix 交叉引用打断成 `ef{…}`，ICML 版编译出来指不到附录。
# 同一条列表里的其它项本来都带 r，只有它漏了：一个文件里少一个字母，
# 坏掉的是另一个文件里的一个字节，而且**编译不报错**。
STUB_SUBSECTIONS = [
    (r"\subsection{Beyond accuracy: a neighbour cutoff, and the conservation laws}",
     r"\label{sec:conservation}",
     "The neighbour-cutoff baseline and the conservation-law checks are in "
     r"Appendix~\ref{app:baseline} and Appendix~\ref{app:critic}."),
    (r"\subsection{Accuracy--cost scaling}",
     r"\label{sec:scaling}",
     r"Forward-pass timings and memory scaling are in Appendix~\ref{app:tables} and "
     r"Appendix~\ref{app:memtable}."),
]

TITLE = (r"Differentiable Barnes--Hut Gravity: a Provable Second-Derivative Error Bound, \\"
         r" and Its Validation at 16.7 Million Particles")

ABSTRACT = r"""
Cosmological $N$-body simulation needs pairwise gravity without $O(N^2)$ cost, and a learned or
differentiable surrogate for it needs a \emph{stated} error rather than a small observed one. We give
one. Our operator is a differentiable Barnes--Hut tree: exact near-leaf sums plus a truncated
multipole far field, with the interaction list cached across evaluations.

\textbf{The object we bound is the derivative that no published remainder covers.} Every remainder
for tree and fast-multipole operators bounds the potential or the force. Gradient-based inference
differentiates once more, so what enters the vector--Jacobian product is the Hessian of the potential
--- the tidal tensor, equivalently the Jacobian of the force --- and the bound governing \emph{that}
is one order higher, with an extra power of $1/r$ and a higher-order pole. We derive it in
Dehnen's shape but one derivative up, with the multipole order, the size-to-distance ratio and the
cell's mass distribution and aspect ratio entering explicitly, and with \textbf{exact} rather than
fitted per-order constants. It holds with no violation on controlled single cells at
$11$--$48\times$ looseness, and on the real CAMELS snapshot at $2.3$M particles over the $1.64$M far
interactions actually admitted, on \emph{every} sampled node, at $426\times$ median looseness.
The bound is controlled by the distance from the centre of mass to the farthest particle, not by the
cell's geometric size, so a size-based opening test at fixed $\theta$ is not a fixed error bound.

We then show why a bound, and not a better statistic, is what is missing: on the runs producing our
averages the worst node is $10$--$35\times$ worse than the mean, and a step size is set by the worst
node. We also measure the obvious cheap alternative --- self-certification from the operator's own
next-order surplus --- and find that it \emph{fails} on a real tree: honest at the median, but understating
the error by five orders of magnitude at its worst node, across four tree sizes and 30 seed-runs.

Finally, because the brute-force reference is needed only at sampled queries, we validate the complete
operator against the exact force and its Jacobian at \textbf{16.7M particles}, and we measure the
adjoint that a reconstruction actually descends on: it \emph{contracts} the per-node errors rather
than amplifying them.
"""

RELATED_WORK = r"""\section{Related Work}
\textbf{Gravity solvers and the accuracy parameter.} The operator here is the classical truncated
multipole expansion: Barnes--Hut~\cite{barnes1986} with a centre-of-mass opening criterion, and the
fast multipole method~\cite{greengard1987} with its translation operators. Its remainder is the
classical one~\cite{salmon1994skeletons,dehnen2002hierarchical}, and the classical FMM error
analysis~\cite{cheng1999fast} is the line most likely to already contain a derivative bound; we could
not obtain it (D7), so our negative claim is limited to the literature we could read. That line is
still active --- recent work performs a systematic treecode error analysis and uses it to choose the
expansion order adaptively~\cite{cui2024padaptive} --- but it bounds the \emph{potential}, not a
derivative of it. Production
cosmological codes expose one accuracy parameter and calibrate it on the
\emph{force}~\cite{springel2005} --- \textbf{that calibration is the gap this paper is about}, because
the same codes are increasingly controlled by the second derivative: GIZMO now advances particles on a
timestep set by the tidal tensor~\cite{grudic2020tidal}.

\noindent\textbf{Differentiable and learned hierarchical operators.} JZ-FMM~\cite{stucker2026jzfmm} is
a GPU-native differentiable FMM reporting force performance ``notably more than an order of
magnitude'' above established codes, validated against direct summation at $N=1024^{2}$ and at
$4\times10^{7}$ particles, and scaling to $6.4\times10^{9}$;
jaxFMM~\cite{kraft2026jaxfmm} is an adaptive JAX FMM differentiated through the exact algorithm.
\emph{Both are numerical FMMs rather than learned operators.} On the learned side, Neural
FMM~\cite{fognini2025neuralfmm} replaces the translation operators with MLPs while preserving the FMM
information flow but reports empirical accuracy only, and the multipole graph neural
operator~\cite{li2020multipole} borrows the FMM block structure while explicitly not using the
multipole expansion. Graph networks and their scalable
variants~\cite{hamilton2017,chenj2018,ying2018} and the broader geometric deep learning
programme~\cite{bronstein2021} supply the message-passing machinery; interaction
networks~\cite{battaglia2016}, equivariant~\cite{satorras2021}, Hamiltonian~\cite{greydanus2019},
Lagrangian~\cite{sanchez2020} and learned-simulator~\cite{pfaff2021} architectures embed physical
structure or symmetries into the learned function, and neural surrogates for cosmological structure
formation~\cite{he2019} typically operate on gridded fields. Cluster-GCN-style sampling and attention
operators~\cite{kipf2017,velickovic2018,vaswani2017} are the usual scaling tools. Machine learning
has been applied throughout cosmology --- parameter inference~\cite{ntampaka2019} and generative
modelling of cosmological fields~\cite{lanusse2021} --- and neural operators approximate parametric
PDE solutions directly~\cite{lu2021} while physics-informed networks~\cite{raissi2019} put the
governing equation into the loss. \textbf{Our claim is not architectural}: we keep the classical
expansion, make it differentiable, and bound its error.

\noindent\textbf{The application this operator sits under.} Field-level initial-condition
reconstruction differentiates a scalar objective through the solver, so the Hessian of the potential
enters the vector--Jacobian product; surrogates that reconstruct a continuous field from discrete
tracers~\cite{kvasiuk2024} sit one level downstream of the operator bounded here. A code and an
inference pipeline therefore both consume the second derivative, while the accuracy parameter they
rely on was calibrated on the first.

\noindent\textbf{What JZ-FMM identifies and leaves open.} Their most useful statement for us is that
the force reaches $\lesssim10^{-3}$ relative error at $p=5$ while the position VJP ``only
reach[es] $\lesssim10^{-2}$'', accounted for in exactly the terms this paper is built on --- the
gradient is ``fundamentally a second-order quantity -- similar to the tidal field''. \textbf{We take
that characterisation as the statement of the problem.} What is not available there is a \emph{law}
for the quantity they name: their convergence studies are empirical distributions rather than bounds,
and their gradient validation is a cancellation-tolerant scalar-consistency ratio. We read that as
correct scoping for a performance paper and claim only the complementary half, which
Appendix~\ref{app:secondorder} supplies.
"""


def git_show(rev: str, path: str) -> str:
    """Read a file from git history with bytes preserved (PowerShell pipes re-encode)."""
    out = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=REPO,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if out.returncode != 0:
        raise SystemExit(f"git show failed: {out.stderr.decode('utf-8', 'replace')}")
    return out.stdout.decode("utf-8")


def cut_section(text: str, start_marker: str, end_marker: str) -> tuple[str, str]:
    i = text.index(start_marker)
    j = text.index(end_marker, i)
    return text[i:j], text[:i] + text[j:]


def _strip_braced_command(text: str, command: str) -> str:
    r"""Remove ``command{...}`` with BALANCED braces, not "up to the first }".

    Replaces ``re.sub(r"\\software\{[^}]*\}", "", text)``, which cannot see a nested brace. The
    moment the paper's ``\software`` line gained a braced macro inside it (``\texttt{laniakea\_hmmp}``,
    to name the import package), the regex stripped only as far as that inner ``}`` and left
    `), PyTorch, NumPy, ... hdf5plugin}` behind; the derived file then died with "Too many }'s" at a
    line hundreds away from the cause. Same family as the missing ``r`` prefix documented above --
    a fragile pattern quietly corrupting the file it writes. A "one level of nesting" regex would
    only move the cliff, so this scans.

    (This docstring is raw on purpose: it documents backslash escapes, and a non-raw one would warn
    about exactly the kind of invalid escape sequence the paragraph above is about. `ruff` does not
    lint scripts/, only src/ and tests/, so the warning would have gone unnoticed here.)
    """
    out = []
    i = 0
    while True:
        j = text.find(command + "{", i)
        if j < 0:
            out.append(text[i:])
            return "".join(out)
        out.append(text[i:j])
        k = j + len(command) + 1          # just past the opening brace
        depth = 1
        while k < len(text) and depth:
            if text[k] == "{" and text[k - 1] != "\\":
                depth += 1
            elif text[k] == "}" and text[k - 1] != "\\":
                depth -= 1
            k += 1
        i = k


def _check_generated(text: str) -> None:
    """Fail loudly on the two malformations this generator has actually produced."""
    if text.count("{") != text.count("}"):
        raise SystemExit(
            "generated file has unbalanced braces: {} '{{' vs {} '}}' -- something stripped a "
            "command up to the first '}}' instead of its matching one; see "
            "_strip_braced_command.".format(text.count("{"), text.count("}")))
    lone = [i for i, c in enumerate(text) if c == "\r" and (i + 1 >= len(text) or text[i + 1] != "\n")]
    if lone:
        raise SystemExit(
            "generated file contains {} lone CR byte(s) at offsets {} -- a string literal in this "
            "file is missing its r prefix, so a LaTeX backslash escape became a control character. "
            "Check STUB_SUBSECTIONS and any other literal holding LaTeX.".format(len(lone), lone[:5]))


def main() -> int:
    paper = open(PAPER, encoding="utf-8", newline="").read()

    body = paper[paper.index(r"\section{Introduction}"): paper.index(r"\begin{thebibliography}")]

    # AASTeX-only markup that a plain `article` class cannot process. \software is AASTeX's, and the
    # acknowledgments environment likewise; carrying either makes the derived file uncompilable, which
    # is how adding \software to the journal version broke this build once already.
    body = _strip_braced_command(body, r"\software")
    body = re.sub(r"\\begin\{acknowledgments\}.*?\\end\{acknowledgments\}", "", body, flags=re.S)
    _AASTEX_ONLY = [r"\software", r"\begin{acknowledgments}", r"\submitjournal", r"\keywords",
                    r"\facility", r"\facilities", r"\collaboration", r"\affiliation",
                    r"\altaffiliation", r"\tablecomments", r"\tablenotemark", r"\startdata",
                    r"\enddata", r"\plotone", r"\plottwo", r"\figurenum", r"\tablenum",
                    r"\eqnum", r"\allauthors", r"\received", r"\revised", r"\accepted",
                    r"\published"]
    _left = sorted({c for c in _AASTEX_ONLY if c in body})
    if _left:
        raise SystemExit("derived file would carry AASTeX-only markup: " + ", ".join(_left))
    bib = paper[paper.index(r"\begin{thebibliography}"): paper.index(r"\end{thebibliography}")]

    # replace the physics-framed Related Work with the ML-framed one
    _, body = cut_section(body, r"\section{Related Work}", r"\section{Method}")
    body = body.replace(r"\section{Method}", RELATED_WORK + "\n" + r"\section{Method}", 1)

    # compress subsections whose detail is already in the shared appendix, keeping the label
    for marker, label, stub in STUB_SUBSECTIONS:
        start = body.index(marker)
        # the block ends at the next \section or \subsection, whichever comes first -- searching only
        # for \subsection silently deletes to end-of-file when the last stubbed block is followed by
        # a \section, which is how an earlier version of this generator ate the Conclusion.
        nxt = re.search(r"\n\\(?:sub)?section\{", body[start + len(marker):])
        end = start + len(marker) + (nxt.start() + 1 if nxt else len(body))
        replacement = f"{marker}{label}\n{stub}\n\n"
        body = body[:start] + replacement + body[end:]

    # venue-specific bibliography: this paper's entries plus the ML ones the journal version dropped
    # (kept in bib_ml.tex rather than re-read from git history, so a rebase cannot break the build)
    ml_path = os.path.join(REPO, "bib_ml.tex")
    ml = [ln for ln in open(ml_path, encoding="utf-8").read().splitlines() if ln.startswith(r"\bibitem")]
    ml_block = "\n".join(ml)

    front = rf"""\documentclass{{article}}
\usepackage[margin=1in]{{geometry}}
\usepackage{{icml2026}}
\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}   % aastex631 loads this; icml2026.sty does not, and the paper now has figures
% aastex631 gets the proposition counter from paper.tex's own preamble; this venue has its own
% preamble, so the environment has to be declared here as well or the derived file will not compile.
\newtheorem{{proposition}}{{Proposition}}[section]
% Mirrors paper.tex: a bare \ref in a \section title is upper-cased by the running head, turning the
% label key into \ref{{PROP:BOUND}}. appendices.tex is shared by both venues, so this must exist here
% too or the derived build loses the reference.
\DeclareRobustCommand{{\Propref}}{{\ref{{prop:bound}}}}

% ICML-format version, DERIVED from paper.tex (the AAS Journals version, and the single source of
% truth for every measured number) by scripts/make_icml_version.py. The main body below is the AAS
% body verbatim minus two subsections whose detail already lives in the shared appendices.tex; the
% abstract and Related Work are intentionally venue-specific. Do not edit measured values here --
% edit paper.tex and re-run the generator, then run scripts/check_version_consistency.py.

\begin{{document}}

\icmltitle{{{TITLE}}}
\icmlauthor{{Anonymous Authors}}{{anon@submission.neuro}}
\icmlaffiliation{{anon}}{{Anonymous Institution, Anonymous City, Anonymous Country}}
\icmlcorrespondingauthor{{Anonymous Authors}}{{anon@submission.neuro}}
\icmlkeywords{{gravitation, N-body simulations, fast multipole method, error bounds, differentiable
simulation, geometric deep learning}}

\printAffiliationsAndNotice{{}}

\begin{{abstract}}
{ABSTRACT.strip()}
\end{{abstract}}

"""

    tail = ("\n" + bib + "\n" + ml_block
            + "\n\\end{thebibliography}\n\n\\clearpage\n\\appendix\n\\onecolumn\n\\input{appendices}\n\n\\end{document}\n")
    out = front + body.rstrip() + tail
    # Two checks, each for a bug that actually shipped out of this file: an orphan brace from the
    # strip above (LaTeX error hundreds of lines away) and a lone CR from a stub literal missing its
    # r prefix (compiled clean and printed "??"). Both are cheap, both run in CI, neither can be
    # silenced by an allow-list.
    _check_generated(out)
    open(OUT, "w", encoding="utf-8", newline="\n").write(out)
    print(f"wrote {OUT}: {out.count(chr(10))} lines")
    print(f"  ML bibliography entries restored: {len(ml)}")
    print(f"  subsections stubbed: {len(STUB_SUBSECTIONS)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
