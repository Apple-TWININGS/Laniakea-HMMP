"""Quick structural sanity check for paper.tex (used during editing, not part of the paper)."""
from __future__ import annotations

import collections
import re
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "paper.tex"
t = open(path, encoding="utf-8").read()

beg = collections.Counter(re.findall(r"\\begin\{(\w+\*?)\}", t))
end = collections.Counter(re.findall(r"\\end\{(\w+\*?)\}", t))
bad = [k for k in set(beg) | set(end) if beg[k] != end[k]]
print("env mismatch:", bad or "NONE")
print("tables:", t.count("\\begin{table}"), "/", t.count("\\end{table}"))
print("tabul (not tabular):", len(re.findall(r"\\begin\{tabular\}", t)), "/",
      len(re.findall(r"\\end\{tabular\}", t)))

cites = {x.strip() for c in re.findall(r"\\cite\{([^}]+)\}", t) for x in c.split(",")}
# FIXED: the pattern was r"\\bibitem\{([^}]+)\}", which cannot match this file's entries because
# they all carry an optional argument: \bibitem[Author(Year)]{key}. It matched nothing, so `keys` was
# always empty, `missing cites` listed every cited key as missing (a permanent false alarm) and
# `uncited bibitems` was vacuously NONE. Two genuinely uncited entries (kipf2017, velickovic2018)
# sat in the bibliography unseen. The optional group below is what makes the check real.
keys = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", t))
print("missing cites:", sorted(cites - keys) or "NONE")
print("uncited bibitems:", sorted(keys - cites) or "NONE")

refs = set(re.findall(r"\\eqref\{([^}]+)\}", t)) | set(re.findall(r"\\ref\{([^}]+)\}", t))
labels = set(re.findall(r"\\label\{([^}]+)\}", t))
print("undefined refs:", sorted(refs - labels) or "NONE")

ab = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", t, re.S)
print("abstract words:", len(ab.group(1).split()) if ab else "N/A")
print("stray \\\\<letter>:", bool(re.search(r"\\\\[A-Za-z]", t)))
