# TESSERON — LaTeX Structural Shell Template

This directory contains **only** the venue-neutral structural shell (`tesseron_shell_template.tex`) showing the document preamble, mathematical environments, and section layout used for manuscript preparation.

> **Note on Manuscript Sources & Figures:**  
> To preserve author pre-submission control and Overleaf plagiarism/typesetting workflows, the full manuscript `.tex` source, BibTeX bibliography (`.bib`), and 300-DPI rasterized figures (`.png`) are excluded from git tracking via `.gitignore` and stored strictly in the private Google Drive `TESSERON/paper/` archive.

## Compiling the Structural Shell

```bash
pdflatex tesseron_shell_template.tex
```
