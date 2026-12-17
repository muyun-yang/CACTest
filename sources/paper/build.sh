#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if command -v pdflatex >/dev/null && command -v bibtex >/dev/null; then
  pdflatex -interaction=nonstopmode -halt-on-error main.tex
  bibtex main
  pdflatex -interaction=nonstopmode -halt-on-error main.tex
  pdflatex -interaction=nonstopmode -halt-on-error main.tex
elif command -v tectonic >/dev/null; then
  tectonic --keep-logs main.tex
else
  echo 'Install a TeX distribution with IEEEtran, or upload this project to Overleaf (main document: main.tex).' >&2
  exit 1
fi
