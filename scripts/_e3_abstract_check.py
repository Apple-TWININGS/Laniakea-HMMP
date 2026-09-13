import re
import sys
import os

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def abstract_words(text):
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", text, re.S)
    if not m:
        return None
    body = m.group(1)
    body = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", body)
    body = body.replace("$", " ").replace("---", " ").replace("--", " ")
    return len(body.split())


for label, path in (("HEAD", sys.argv[1]), ("NOW ", os.path.join(repo, "paper.tex"))):
    txt = open(path, encoding="utf-8-sig", errors="replace").read()
    print("%s abstract words : %s" % (label, abstract_words(txt)))

pat = re.compile(r"abstract.{0,60}(word|limit|char)|(word|char).{0,30}abstract", re.I)
print("\n-- abstract-length rules found in the tree --")
hits = 0
for root, dirs, files in os.walk(repo):
    dirs[:] = [d for d in dirs if d not in (".git", ".venv", "outputs", "data_cache", "__pycache__")]
    for f in files:
        if not f.endswith((".md", ".txt", ".tex", ".sty")):
            continue
        p = os.path.join(root, f)
        try:
            txt = open(p, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        for i, line in enumerate(txt.splitlines(), 1):
            if pat.search(line):
                hits += 1
                print("  %s:%d  %s" % (os.path.relpath(p, repo), i, line.strip()[:130]))
if not hits:
    print("  (none)")
