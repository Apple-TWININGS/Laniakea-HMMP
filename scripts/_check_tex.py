"""Quick structural sanity check for a LaTeX manuscript (used during editing, not part of the paper).

Follows ``\\input{...}`` recursively before counting, because the paper's appendix block lives in a
shared ``appendices.tex`` that both venue versions include. Without that, every appendix label looks
undefined and the table count is wrong -- which is the same failure mode this file has already had
once (a ``\\bibitem`` regex that could not match, so a check that could never fail).

It also reads the compiled ``.log``, because a source-only ``\\ref``/``\\label`` comparison cannot see
a label key that is mangled at TeX time (see the comment at the log check), and it refuses to report a
log older than the sources it came from.

Usage:
    python scripts/_check_tex.py [main.tex]
"""
from __future__ import annotations

import collections
import os
import re
import sys


def strip_comments(text: str) -> str:
    """Drop TeX comments before anything is counted.

    Every check in this file is a regex over raw source, and raw source is not what TeX reads. A
    ``\\ref`` written inside a comment is not a reference, and a ``\\label`` written inside one does
    not define anything -- so comments can produce both a false positive and, worse, a false
    negative that hides a real undefined reference. Found the first time this check ran against a
    source that documented this very defect in prose: the comment itself was then reported as an
    undefined reference. An unescaped ``%`` starts a comment; ``\\%`` does not, and verbatim-like
    environments are passed through untouched.
    """
    out: list[str] = []
    in_verbatim = False
    for line in text.splitlines():
        if re.search(r"\\begin\{(verbatim|lstlisting|Verbatim|minted)\}", line):
            in_verbatim = True
        if not in_verbatim:
            for i, ch in enumerate(line):
                if ch != "%":
                    continue
                backslashes = 0
                j = i - 1
                while j >= 0 and line[j] == "\\":
                    backslashes += 1
                    j -= 1
                if backslashes % 2 == 0:  # an odd run means \% -- an escaped percent
                    line = line[:i]
                    break
        out.append(line)
        if re.search(r"\\end\{(verbatim|lstlisting|Verbatim|minted)\}", line):
            in_verbatim = False
    return "\n".join(out)


def load_with_inputs(path: str, seen: set[str] | None = None) -> str:
    """Return `path` with every \\input{...} expanded, guard against cycles."""
    seen = seen or set()
    real = os.path.abspath(path)
    if real in seen:
        return ""
    seen.add(real)
    base = os.path.dirname(real)
    # Comments are stripped per file, before the \\input substitution: a commented-out \\input must
    # not be followed either.
    text = strip_comments(open(real, encoding="utf-8").read())

    def repl(m: re.Match) -> str:
        target = m.group(1).strip()
        for cand in (target, target + ".tex"):
            full = os.path.join(base, cand)
            if os.path.exists(full):
                return load_with_inputs(full, seen)
        return ""  # missing include: leave nothing, the compile is the authority on that

    return re.sub(r"\\input\{([^}]+)\}", repl, text)


def main() -> int:
    # Resolve the default against the repo root, not the caller's cwd. As a bare relative name this
    # raised FileNotFoundError whenever the script was invoked from anywhere but the repo root -- and
    # this script's whole history is checks that quietly stopped checking, so a crash that produces no
    # verdict line is not an acceptable failure mode for it.
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(repo, "paper.tex")
    t = load_with_inputs(path)
    n_inputs = len(re.findall(r"\\input\{", strip_comments(open(path, encoding="utf-8").read())))
    print(f"main: {path}   inputs followed: {n_inputs}   expanded lines: {t.count(chr(10))}")

    beg = collections.Counter(re.findall(r"\\begin\{(\w+\*?)\}", t))
    end = collections.Counter(re.findall(r"\\end\{(\w+\*?)\}", t))
    bad = [k for k in set(beg) | set(end) if beg[k] != end[k]]
    print("env mismatch:", bad or "NONE")
    print("tables:", t.count("\\begin{table}"), "/", t.count("\\end{table}"))
    print("tabul (not tabular):", len(re.findall(r"\\begin\{tabular\}", t)), "/",
          len(re.findall(r"\\end\{tabular\}", t)))

    # Must accept the natbib family, not just \cite: the AASTeX Guide asks for \citep/\citet, and a
    # pattern that only knows the deprecated form reports every reference as uncited once the
    # manuscript is converted -- a large, confident, wrong answer. Optional arguments and the
    # starred form included.
    CITE_RE = r"\\(?:cite|citep|citet|citealp|citeauthor|Cite|Citep|Citet)\*?(?:\[[^\]]*\])*\{([^}]+)\}"
    cites = {x.strip() for c in re.findall(CITE_RE, t) for x in c.split(",")}
    # The pattern must allow the optional argument: \bibitem[Author(Year)]{key}. A bare
    # r"\\bibitem\{([^}]+)\}" matches nothing here, which silently made both lines below vacuous.
    keys = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", t))
    n_cite_cmds = len(re.findall(r"\\(?:cite|citep|citet)", t))
    print(f"citation commands found: {n_cite_cmds}   distinct keys cited: {len(cites)}"
          f"{chr(10) if n_cite_cmds else '   <-- NO CITATIONS MATCHED, this check is not running'}")
    print("missing cites:", sorted(cites - keys) or "NONE")
    print("uncited bibitems:", sorted(keys - cites) or "NONE")

    refs = set(re.findall(r"\\eqref\{([^}]+)\}", t)) | set(re.findall(r"\\ref\{([^}]+)\}", t))
    labels = set(re.findall(r"\\label\{([^}]+)\}", t))
    print("undefined refs:", sorted(refs - labels) or "NONE")

    # The line above is source-only and cannot see a key that is mangled at TeX time, so this is the
    # pre-check for the defect the log check below catches only after the fact: a bare \ref inside a
    # *moving argument* is upper-cased by AASTeX's running head, and TeX's \uppercase changes the
    # case of character tokens inside braces too, so \ref{prop:bound} becomes a lookup of PROP:BOUND.
    #
    # Demonstrated, not assumed: with both forms side by side in one section title, the compiled PDF
    # printed "7. PROBE: 3.1 AND ??" -- \Propref resolved to the proposition number, the bare \ref to
    # "??", and the log warned `Reference `PROP:BOUND' ... undefined`.
    #
    # Sectioning commands only. Captions are *not* checked, because in this class they are not
    # upper-cased: paper.tex and appendices.tex already carry two captions with a bare \ref{sec:...}
    # and both compile with no undefined reference, so flagging them would be a false positive --
    # and a check that cries wolf is worse than the gap it closes. The log check remains the
    # authority for anything this misses.
    for m in re.finditer(r"\\(section|subsection|subsubsection|paragraph)\*?(?:\[[^\]]*\])?\{", t):
        depth, i, start = 1, m.end(), m.end()
        while i < len(t) and depth:
            if t[i] == "{" and t[i - 1] != "\\":
                depth += 1
            elif t[i] == "}" and t[i - 1] != "\\":
                depth -= 1
            i += 1
        body = t[start:i - 1]
        if re.search(r"\\ref\{", body) and "\\Propref" not in body:
            print(f"moving-argument ref: \\{m.group(1)} title contains a bare \\ref -- it will print "
                  f"'??' in the running head; use \\Propref or spell the number out: {body[:60]!r}")

    # The comparison above is source-only, and that is a real blind spot rather than a theoretical
    # one. AASTeX upper-cases a section title into the running head, and TeX's \uppercase changes the
    # case of character tokens *inside braces* as well, so \section{...\ref{prop:bound}...} looked up
    # the label PROP:BOUND -- which has no \label. Nothing in the source is misspelled, so this
    # script printed "undefined refs: NONE" while the compiled manuscript warned
    # "Reference `PROP:BOUND' on page 18 undefined" and printed "??" on every appendix page.
    # The compiled log is the only authority on whether a reference actually resolved.
    log = os.path.splitext(path)[0] + ".log"
    if not os.path.exists(log):
        print("log: ABSENT -- recompile with `tectonic -X compile <main>.tex --keep-logs`; the line "
              "above cannot see a reference that fails only at TeX time")
    else:
        lg = open(log, encoding="utf-8", errors="replace").read()
        bad_refs = re.findall(r"Reference `([^']*)' on page \d+ undefined", lg)
        bad_cites = re.findall(r"Citation `([^']*)' .*?undefined", lg)
        print("log: undefined refs:", sorted(set(bad_refs)) or "NONE")
        print("log: undefined citations:", sorted(set(bad_cites)) or "NONE")

        # A log older than its sources is a verdict about a different document -- the same failure
        # class this whole file exists to catch, so it must not be reported silently.
        sources = [path]
        for inc in re.findall(r"\\input\{([^}]+)\}", strip_comments(open(path, encoding="utf-8").read())):
            for cand in (inc, inc + ".tex"):
                full = os.path.join(os.path.dirname(os.path.abspath(path)), cand)
                if os.path.exists(full):
                    sources.append(full)
                    break
        if os.path.getmtime(log) < max(os.path.getmtime(s) for s in sources):
            print("log: STALE -- sources are newer than the log; recompile before trusting the "
                  "two lines above")

    # A source word count is NOT the AAS compliance number. Markup inflates it by roughly 45%, so
    # the 250-word limit is checked against the extracted text of the built PDF between "ABSTRACT"
    # and "Keywords:" (PROVENANCE.md section 4). This line is for spotting an accidental doubling.
    # It used to read 425 here because a *commented* \begin{abstract} in the preamble was matched
    # before the real one -- the comment bug above, in the same script that hit it twice.
    ab = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", t, re.S)
    print("abstract source words (NOT the AAS count -- measure the built PDF):",
          len(ab.group(1).split()) if ab else "N/A")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
