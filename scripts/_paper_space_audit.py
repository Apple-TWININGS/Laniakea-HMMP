"""Where does paper.tex actually spend its space, and how much of it is hedging?

Diagnostic only: reports words per section, split into main body vs appendix, and counts
defensive/hedging phrases inside the MAIN BODY (appendices do not count against the page limit).

Usage:  python scripts/_paper_space_audit.py [paper.tex | paper_icml.tex]
"""
import os
import sys

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _pick_source(argv):
    """挑一个**真的含 `\\appendix`** 的源文件。

    ⚠️ 这里曾经把 `paper.tex` 写死，并用 `next(...)` 直接找那一行 —— 而 `paper.tex`（AAS 版）
    里 `\\appendix` **一次都没有**（附录在独立的 appendices.tex 里，ICML 版则内联）。
    结果是这个诊断脚本抛 `StopIteration`，报错信息完全没提"我找的标记不在这个文件里"，
    看上去像脚本坏了而不是"你指错了文件"。现在：显式传入优先，否则自动挑一个有的；
    一个都没有就明说并退出 2（用法/前提问题，不是崩溃）。
    """
    if len(argv) > 1:
        cand = [argv[1]]
    else:
        cand = ["paper.tex", "paper_icml.tex", "appendices.tex"]
    for name in cand:
        p = os.path.join(repo, name)
        if not os.path.isfile(p):
            print("[skip] %s 不存在" % name)
            continue
        lines = open(p, encoding="utf-8").read().splitlines()
        idx = [i for i, l in enumerate(lines) if l.strip() == "\\appendix"]
        if idx:
            return name, lines, idx[0]
        print("[skip] %s 里没有独立成行的 \\appendix —— 它的附录在别的文件里" % name)
    print("\n[abort] 候选文件里都找不到 `\\appendix`。这个脚本要的是"
          "\"正文 / 附录\"的分界行；请显式指定含有它的文件，例如：\n"
          "        python scripts/_paper_space_audit.py paper_icml.tex")
    sys.exit(2)


SRC, lines, split = _pick_source(sys.argv)
print("source: %s" % SRC)
print("main body: lines 1-%d   appendix: %d-%d\n" % (split, split + 1, len(lines)))

import re  # noqa: E402  (放在 _pick_source 之后，保持上面的说明紧贴用法)

sec_re = re.compile(r"^\\(section|subsection)\*?\{")
current = "(preamble)"
buckets = []


def wordcount(s):
    return len(s.split())


for i, line in enumerate(lines):
    if sec_re.match(line):
        current = line.strip()
        buckets.append([current, i + 1, 0, i < split])
    if buckets:
        buckets[-1][2] += wordcount(line)
if buckets:
    buckets[-1][2] += 0

main = [b for b in buckets if b[3]]
appx = [b for b in buckets if not b[3]]

print("=== MAIN BODY sections, by word count ===")
for name, ln, wc, _ in sorted(main, key=lambda b: -b[2]):
    print("  %6d words  (L%-5d) %s" % (wc, ln, name[:74]))
print("  ---- main body total: %d words" % sum(b[2] for b in main))

print("\n=== APPENDIX sections, by word count ===")
for name, ln, wc, _ in sorted(appx, key=lambda b: -b[2]):
    print("  %6d words  (L%-5d) %s" % (wc, ln, name[:74]))
print("  ---- appendix total: %d words" % sum(b[2] for b in appx))

HEDGES = [
    "we do not claim", "we do not", "must not be read", "does not establish",
    "we are not aware", "unverified", "not verified", "caveat", "note that",
    "must not", "should not", "cannot be", "is not a", "no such claim",
    "we report that bracket", "rather than", "honest", "limitation",
    "not enough", "we caution", "beware", "misread", "trap",
]
body = "\n".join(lines[:split]).lower()
print("\n=== hedging / defensive phrases inside the MAIN BODY ===")
total_hedge = 0
for h in HEDGES:
    c = body.count(h)
    if c:
        total_hedge += c
        print("  %-24s %d" % (h, c))
print("  ---- total occurrences: %d" % total_hedge)

bold = re.findall(r"\\textbf\{([^}]{0,60})", "\n".join(lines[:split]))
print("\n=== bolded lead-ins in the main body (%d) ===" % len(bold))
for b in bold[:60]:
    print("  -", b)
