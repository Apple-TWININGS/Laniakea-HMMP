# Anonymity Guide for Submission

This repository is set up so that it can be submitted to a **double-anonymous**
venue (e.g. NeurIPS / ICLR / ICML, and many cosmology journals) **without leaking
author identity**. This document tells you exactly what is already anonymous, what
to check before submitting, and what to flip back to real names at **camera-ready**.

> **Golden rule:** the repo is a *reproducibility artifact*. What reviewers judge is
> that they can regenerate every number. The author identity should be invisible
> until acceptance.

---

## Already anonymous (no action needed)

- **Code and docs** use a neutral author string `Laniakea-HMMP contributors`
  (`README.md`, `pyproject.toml`, `LICENSE`).
- **No real usernames, file paths, or emails** appear anywhere in `src/`, `scripts/`,
  `configs/`, `docs/`, `tests/`.
- **`docs/PAPER_CLAIMS.md`** already labels unverified results as `PENDING` rather
  than presenting placeholders as measured facts.
- **Data files** (`outputs/`) are git-ignored, so no downloaded catalogues or
  generated plots are pushed.

---

## Check before you submit the repo (or send as an anonymous link)

### 1. Git author identity in history
The **commit author** is the most common leak. Verify:

```bash
git log --format="%an <%ae>" | sort -u
```

If it shows your real name/email, rewrite history (see `scripts/explore/` is not
needed — do it once now):

```bash
# Back up first!
git filter-branch --env-filter '
  GIT_AUTHOR_NAME="Anonymous Author"; GIT_AUTHOR_EMAIL="anonymous@submission.neuro"
  GIT_COMMITTER_NAME="Anonymous Author"; GIT_COMMITTER_EMAIL="anonymous@submission.neuro"
' HEAD
git push --force origin main        # REQUIRED: rewrites remote history too
git reflog expire --expire=now --all && git gc --prune=now
```

> Because your org may forbid history rewrite, **do this on a clean anonymized
> account / a fresh fork** rather than on your personal repo if you prefer.

### 2. Local git identity
Set a repo-local (not global) anonymous identity so future commits are clean:

```bash
git config user.name "Anonymous Author"
git config user.email "anonymous@submission.neuro"
```

This already set in this repo. Your **global** git config can stay as your real
identity for other projects.

### 3. GitHub account / repo visibility
The repo was pushed from a personal account (`<your-personal-github>`). For
double-anonymity you have three safe options:

| Option | What to do | Best for |
|---|---|---|
| A. Fresh anonymous account | Push to a brand-new account with no identifying info | Full double-anonymity, public link |
| B. Private repo + anonymous link | Set repo private, share a one-time review link (GitHub > Settings > General > Danger zone > "Create review link") | Venues that accept private review links |
| C. Anonymized (non-personal) fork | Fork under a neutral name/org with no profile picture | Public but not traceable to you |

> Check your venue's policy: some require a *public* anonymized repo; others accept
> private review links. Follow that.

### 4. Dataset licences and redistribution
Only publish **code + loaders**, not raw data files that forbid redistribution
(e.g. a licensed N-body snapshot). Public catalogues used here (2MASS, SDSS, DESI,
Tully 2015, CAMELS, IllustrisTNG) are cited, not re-hosted.

### 5. No work-in-progress claims as fact
Keep any not-yet-reproduced number labelled `pending verification`. A reviewer
should never read a placeholder as a measured result.

---

## What to flip back at camera-ready

| Place | Anonymized (now) | Camera-ready (restore) |
|---|---|---|
| `README.md` citation block | `Laniakea-HMMP contributors` | real author names |
| `pyproject.toml` authors | `Laniakea-HMMP contributors` | real authors + ORCID |
| `LICENSE` copyright | `Laniakea-HMMP contributors` | real copyright holder |
| git author | `Anonymous Author` | real name + email |
| Manuscript acknowledgements | `[anonymous institution]` / `[anonymous grant]` | real institution/grant |
| GitHub account | anonymized | real account |

---

## One-line summary

Publish **code + loaders + reproducible scripts** with a neutral author string,
keep **data files out and unverified numbers labelled**, and **rewrite git history
to an anonymous identity** — then switch it all back to real names at camera-ready.
