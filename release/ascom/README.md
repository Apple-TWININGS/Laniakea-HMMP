# Astronomy and Computing submission package

**Manuscript:** *A Second-Derivative Remainder Bound for Differentiable Barnes–Hut Gravity, with Validation to 16.7 Million Particles*

**Article type:** Full Length Article

**Authors:** Yuchen Wang (corresponding), Xin Wang

## What to upload

| Editorial Manager item | File | Notes |
|---|---|---|
| Manuscript PDF | `main.pdf` | 70 pages, Elsevier `elsarticle` preprint layout |
| LaTeX source | `Laniakea-HMMP-ASCOM-manuscript.zip` | Self-contained: main file, shared appendix, figures, `elsarticle.cls` |
| Highlights | `Highlights.docx` | Editable; five bullets, each at most 85 characters |
| Cover letter | `Cover_Letter.pdf` | Also available as editable `Cover_Letter.docx` |
| Suggested reviewers | `Suggested_Reviewers.docx` | Enter the institutional e-mail addresses in Editorial Manager |

The journal's current Guide for Authors was checked for the limits used here: abstract at most 250 words; 1–7 keywords; and, where highlights are supplied, 3–5 bullets of at most 85 characters each. The manuscript uses `elsarticle` with `preprint,12pt,authoryear`.

## Checks completed

- Abstract: 226 words; no citations or cross-references; one conceptual paragraph sequence.
- Keywords: 6, none containing “and” or “of”.
- Highlights: 5 bullets of 70, 77, 64, 75 and 67 characters.
- Cross-references: no undefined references or citations after two `pdflatex` passes.
- Appendix references: no duplicated `Appendix Appendix` strings; numbering is produced once by `elsarticle`.
- Layout: no overfull boxes after the final compile.
- Repository: public, with the release tag `v1.7-paper` available on the remote.
- Data availability statement: points to the public repository and tag; no request-based access wording remains.
- Provenance: detailed D6/D7/D8 history is retained in the appendix. The main narrative states current results and points to that appendix once.

## Before clicking submit

1. Confirm the author list, affiliations and corresponding author in Editorial Manager.
2. Enter complete institutional e-mail addresses for the suggested reviewers; the names and affiliations are in the table.
3. Confirm the statements in the cover letter: original work, not under consideration elsewhere, and approval by all authors.
4. Read the declaration of competing interests and funding information in Editorial Manager; the manuscript currently has no such statements beyond the acknowledgements.
5. Download the generated PDF once more after the final upload and check the title page, abstract and figure placement.

The root `main.tex` is the ASCOM version. The AAS (`paper.tex`), ICML (`paper_icml.tex`) and preprint (`preprint.tex`) formats are generated separately and were not replaced.
