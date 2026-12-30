# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working on the technical report in this folder. The root `CLAUDE.md` also applies, including its mandatory collaboration workflow.

## State of the report

This folder holds the LaTeX source of the technical report on `doudizhu-ai`. The text is a draft in the [arxiv-style](https://github.com/kourgeorge/arxiv-style) layout. `\tbd` and `\todo{...}` mark missing facts in red: authors and all real-game results. Never replace them with estimates.

Sources of the numbers: `research/ledger.json` (scores, information gain), `research/hidden_hand_stats.py` (hidden hands before the first play), `research/report_figures.py` (the two-deal example and the belief curve), `doudizhu-ai selfplay --games 100 --budget 0 --seed 1` (plays per game), and `research/real_games.py --source real --latex` (rows of the real-game table; report each engine version and budget separately).

## Commands

Run these inside `technical-report/`.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error template.tex   # full build (pdflatex + bibtex + reruns)
latexmk -c template.tex                                             # remove intermediates, keep the PDF
```

- The build overwrites the tracked `template.pdf`. Add `-outdir=<dir>` to build elsewhere.
- `.gitignore` covers LaTeX intermediates and `/build/`, but not PDFs: `orcid.pdf` and figures are build inputs, and `template.pdf` is tracked.
- The warning `Font shape 'T1/ptm/m/scit' undefined` is expected with the template: `\shorttitle` is italic.
- There are no tests or linters. To check a change, build and look in the `.log` for undefined references or citations.

## Structure

- `template.tex` is the single main file. It loads `arxiv.sty` for layout and `references.bib` via natbib (`\citet`/`\citep`, style `unsrtnat`).
- `arxiv.sty` is derived from the NIPS 2018 style. It already loads `geometry` and `fancyhdr`, so do not load them again in the paper.
- The title appears in three places that must be kept in sync: `\title`, `\shorttitle` (running header) and `pdftitle` in `\hypersetup`. Authors likewise appear in both `\author` and `pdfauthor`.
- `\headeright` and `\undertitle` default to "A Preprint"; override them with `\renewcommand` in the preamble, not by editing `arxiv.sty`.
- In `\author`, `\And` separates authors and `\AND` also forces a line break. `orcid.pdf` is the icon used there.
- `arxiv.sty` swaps the caption spacing for `table`, so table captions go above the table and figure captions below the figure.

## Submitting to arXiv

Submit a self-contained `.tex`: build locally, paste the contents of the generated `.bbl` into the main file, and comment out `\bibliography{references}`. The `.bbl` already includes its own `thebibliography` environment.
