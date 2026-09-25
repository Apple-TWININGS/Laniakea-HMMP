"""Measure the ABSTRACT's typeset word count from the built PDF.

ApJS enforces a 250-word limit on the *typeset* abstract, which is not the same as the
source word count (`scripts/_check_tex.py` prints the source count and says so).  The
difference matters: `\\citep{...}`, `$...$`, `\\textbf{...}` and equation references expand
or collapse when typeset, and a source count can sit comfortably under the limit while the
PDF sits over it.

Two traps this script exists to avoid, both of which produced a wrong answer when this
measurement was first done by hand:

  * **The keywords line is not part of the abstract.**  Searching for the end marker
    ``Key words`` (AAS spells it ``Keywords:``) misses, and the whole keyword list gets
    counted as abstract words.
  * **Hyphenation splits words across lines.**  A two-column PDF renders "Hessian" as
    ``Hes-`` / ``sian``, so a naive ``text.count("Hessian")`` returns 0 for a word that is
    present.  Count on the de-hyphenated text.

Usage:  python scripts/_measure_abstract_words.py [paper.pdf]
"""
import re
import sys

import pypdf

END_MARKERS = ("keywords", "key words", "1. introduction", "1 introduction")


def dehype(text):
    """Join words broken by end-of-line hyphenation."""
    return re.sub(r"-\n", "", text)


def abstract_block(pdf_path):
    reader = pypdf.PdfReader(pdf_path)
    pages = [(p.extract_text() or "") for p in reader.pages]
    # Keep the document-wide text separate from the head: the abstract lives on page 1, but
    # the strings we grep for later (the tidal-tensor definition) are in the body, so
    # slicing the head and calling it "the PDF" silently reports 0 for words that are there.
    doc = dehype("\n".join(pages))
    text = dehype("\n".join(pages[:2]))  # AAS two-column: the abstract is on page 1
    m = re.search(r"abstract", text, re.I)
    if not m:
        raise SystemExit("could not locate the abstract heading in %s" % pdf_path)
    start = m.end()
    low = text.lower()
    ends = [low.find(k, start) for k in END_MARKERS]
    ends = [e for e in ends if e > 0]
    end = min(ends) if ends else len(text)
    block = text[start:end]
    return block, doc, len(reader.pages), "keywords" in block.lower()


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "paper.pdf"
    block, full, npages, saw_keywords = abstract_block(path)
    # Count on the de-hyphenated block: a word broken as "Hes-" / "sian" is one word.
    words = len(block.split())
    print("%s: %d pages" % (path, npages))
    print("abstract typeset words: %d   (ApJS limit 250)" % words)
    print("over limit: %s" % ("YES" if words > 250 else "no"))
    print("keywords line excluded: %s" % ("yes" if not saw_keywords else "NO -- it is being counted"))
    # Case-sensitive on purpose: the *term* is capitalised, and a case-insensitive count also
    # picks up the lowercase matches inside the script name _hessian_constant.py, which are
    # not uses of the term.
    print("'Hessian' (the term) in PDF: %d" % full.count("Hessian"))
    print("bare '??' in PDF: %d" % full.count("??"))
    print("-- abstract opens --")
    print(" ".join(block.split())[:200])
    print("-- abstract closes --")
    print(" ".join(block.split())[-200:])


if __name__ == "__main__":
    main()
