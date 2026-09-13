"""Assert every tracked text file is valid UTF-8, and report CRLF endings.

Why this exists. `configs/train_full.yaml` was tracked with the bytes b'\\xe2\\x80?' in it -- the
first two bytes of a UTF-8 em dash whose tail had been replaced by '?'. That is what a PowerShell
round-trip through a GBK console does to a non-ASCII character, and it had been sitting in a
tracked, README-documented config file. It was found only because the file could not be read, i.e.
by accident. An invalid byte in a source or config file is silent until something tries to parse it.

A valid encoding is NOT the same as intact content, which this check learned the hard way.
`docs/provenance/run_matched.sh` held a Chinese comment that a GBK round-trip had partly destroyed:
some characters survived, the rest became U+FFFD replacements and private-use-area characters. Both
of those are *perfectly valid UTF-8*, so this script passed the file for as long as the damage sat
there. It is now scanned for them explicitly, because "decodes cleanly" was never the property that
mattered -- "was not mangled" is.

CRLF is reported but does not fail the check: a checkout with `core.autocrlf=true` produces CRLF
working-tree files from correct LF blobs, so failing on it would fail on a legitimate clone. The
committed content is what matters, and this reads the working tree, so it says so rather than
pretending to be authoritative about line endings.

Usage:
    python scripts/_check_encoding.py [repo-root]
"""
from __future__ import annotations

import os
import subprocess
import sys

SKIP_EXT = {".pdf", ".png", ".jpg", ".jpeg", ".gif", ".npz", ".zip", ".gz", ".h5",
            ".pt", ".pth", ".ico", ".woff", ".woff2", ".ttf", ".so", ".dll", ".exe"}

# Valid UTF-8, and still evidence of corruption. U+FFFD is the decoder's own admission that a byte
# could not be mapped; the private use area is where a mis-decoded multi-byte sequence lands.
MANGLED = [(0xFFFD, "U+FFFD REPLACEMENT CHARACTER"),
           (0xE000, 0xF8FF, "private use area")]


def mangled_in(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in MANGLED:
        if len(item) == 2:
            cp, label = item
            n = text.count(chr(cp))
        else:
            lo, hi, label = item
            n = sum(1 for c in text if lo <= ord(c) <= hi)
        if n:
            counts[label] = n
    return counts


def main() -> int:
    repo = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else \
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    try:
        out = subprocess.run(["git", "-C", repo, "ls-files"],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except FileNotFoundError:
        print("FAILED: git not found on PATH; cannot enumerate tracked files")
        return 2
    if out.returncode != 0:
        print("FAILED: git ls-files failed:\n" + out.stdout.decode("utf-8", "replace"))
        return 2

    tracked = [p for p in out.stdout.decode("utf-8", "replace").split("\n") if p.strip()]
    bad: list[tuple[str, int, bytes, str]] = []
    mangled: list[tuple[str, int, dict[str, int], str]] = []
    crlf: list[str] = []
    scanned = 0

    for rel in tracked:
        if os.path.splitext(rel)[1].lower() in SKIP_EXT:
            continue
        path = os.path.join(repo, rel.replace("/", os.sep))
        if not os.path.isfile(path):
            continue
        scanned += 1
        raw = open(path, "rb").read()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            bad.append((rel, raw[: exc.start].count(b"\n") + 1,
                        raw[exc.start:exc.end], exc.reason))
            continue
        counts = mangled_in(text)
        if counts:
            first = min((i for i, c in enumerate(text)
                         if c == "\ufffd" or 0xE000 <= ord(c) <= 0xF8FF), default=0)
            ctx = text[max(0, first - 50): first + 50].replace("\n", " ")
            mangled.append((rel, text[:first].count("\n") + 1, counts, ctx))
        if b"\r\n" in raw:
            crlf.append(rel)

    print(f"repo   : {repo}")
    print(f"tracked: {len(tracked)}   scanned as text: {scanned}")
    print(f"control: {scanned} file(s) decoded, so the loop ran"
          f"{'' if scanned else '   <-- NOTHING SCANNED, this check is not running'}")

    for rel, line, raw_bytes, reason in bad:
        print(f"\n  BAD UTF-8  {rel}  line {line}: {raw_bytes!r}  ({reason})")

    for rel, line, counts, ctx in mangled:
        detail = ", ".join(f"{k} x{n}" for k, n in counts.items())
        print(f"\n  MANGLED    {rel}  line {line}: {detail}")
        # `!r` is not enough: U+FFFD counts as printable, so repr leaves it literal and a GBK console
        # raises UnicodeEncodeError *while reporting*, which is how this checker first behaved. `ascii`
        # escapes every non-ASCII character, and it is also the more useful form -- the point is to show
        # which bytes are damaged, not to reproduce them.
        print(f"             ctx: {ascii(ctx)}")
        print("             valid UTF-8, so only this scan can see it")

    if crlf:
        print(f"\n  note: {len(crlf)} file(s) have CRLF in the working tree "
              f"(harmless under core.autocrlf, listed for information):")
        for rel in crlf[:10]:
            print(f"        {rel}")
        if len(crlf) > 10:
            print(f"        ... and {len(crlf) - 10} more")

    if bad or mangled:
        print(f"\nFAILED: {len(bad)} file(s) not valid UTF-8, "
              f"{len(mangled)} file(s) carry U+FFFD or private-use characters")
        return 1
    print("\nPASSED: every tracked text file is valid UTF-8 and free of U+FFFD / private-use characters")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

