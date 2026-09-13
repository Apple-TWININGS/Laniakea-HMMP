"""Where does paper.tex actually spend its space, and how much of it is hedging?

Diagnostic only: reports words per section, split into main body vs appendix, and counts
defensive/hedging phrases inside the MAIN BODY (appendices do not count against the page limit).
"""
import os
import re

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
txt = open(os.path.join(repo, "paper.tex"), encoding="utf-8").read()
lines = txt.splitlines()

split = next(i for i, l in enumerate(lines) if l.strip() == "\\appendix")
print("main body: lines 1-%d   appendix: %d-%d\n" % (split, split + 1, len(lines)))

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
