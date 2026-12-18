# Certified Unitary Exponentiation of Non-Anti-Hermitian Effective Generators

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/matematicas521GitHub/certified-unitary-exponentiation/blob/main/notebook/certified_unitary_exponentiation_colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/paper-main.pdf-blue)](paper/main.pdf)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--5132--2769-A6CE39.svg)](https://orcid.org/0000-0002-5132-2769)
<!-- Once Zenodo mints the DOI after publishing the v1.0.0 release, uncomment:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
-->

Companion repository for the manuscript:

> **Certified Unitary Exponentiation of Non-Anti-Hermitian Effective Generators:
> Projection Bounds, Logarithmic Perturbation, and A Posteriori Error Certification**  
> Fernando José Hernández Gómez (2026)  
> Department of Investigation & Department of General Education (Mathematics),  
> Keiser University Latin American Campus, San Marcos, Nicaragua · [ORCID: 0000-0002-5132-2769](https://orcid.org/0000-0002-5132-2769)

> **TL;DR (ES).** Este repositorio contiene todo lo necesario para reproducir el
> manuscrito `paper/main.tex`: el código del benchmark (`code/`), los datos
> liberados de la corrida auditada (`data/`), las figuras suplementarias
> (`figures/`), un notebook de Google Colab que ejecuta el pipeline completo y los
> metadatos para Zenodo (`.zenodo.json` y `CITATION.cff`). Modo rápido en Colab:
> abrir el notebook y *Runtime → Run all*.

## What the paper does

Structure-preserving matrix-exponential methods return unitary matrices for
anti-Hermitian generators, but effective generators from non-unitary multi-product
formulas, noisy reconstructions, or perturbed models carry a Hermitian part
`S`, and `exp(K + S)` is then not unitary. The paper combines:

1. standard projection bounds via Duhamel's formula and the logarithmic-norm
   growth bound,
2. a perturbation estimate for the principal matrix logarithm under an explicit
   **checkable** spectral-path condition, and
3. a computable Padé-error enclosure,

into an **a posteriori certificate** for `|| Û − U⋆ ||₂` built from a priori
quantities alone, with the same certificate form covering the polar-factor
correction. Numerical experiments (dense, Pauli-structured, Heisenberg
multi-product) cover every tested configuration with zero false accepts.

## Repository layout

```text
├── paper/                main.tex (self-contained source, inline bibliography) + main.pdf
├── code/                 benchmark_reproducible.py, verify_*.py, experiments_fixed.py, lint_tex.py
├── data/                 released CSVs (results_E1..E5_raw.csv), article_tables.tex, benchmark_log.txt
├── figures/              make_figures.py + 4 supplementary figures (PDF/PNG)
├── notebook/             certified_unitary_exponentiation_colab.ipynb (Google Colab)
└── outputs_verification/ (target directory created/used by the verification scripts)
```

`code/benchmark_reproducible.py` is **byte-identical** to the audited script that
generated `data/`; the two other scripts were only adapted to write their outputs
to relative paths (`outputs_verification/`) so the repository runs anywhere.

## Quick start

```bash
pip install -r requirements.txt

# fast mathematical verifications (~2 min): theorems, Padé bound, corrected E1/E3
python code/verify_math.py
python code/verify_pade_bound.py
python code/experiments_fixed.py

# full verification suite (~3 min): certificate coverage, branch condition, E1-E3 spot runs
python code/verify_integration.py

# full benchmark (≈ 2 min; measured 77 s): regenerates data/ artifacts bit-for-bit
python code/benchmark_reproducible.py     # writes code/outputs_benchmark/

# supplementary figures from the released CSVs (~5 s)
python figures/make_figures.py
```

All scripts pin BLAS to one thread at import time for reproducible timings, use
`numpy.random.default_rng` with the seeds documented in the paper (42, 123, 77,
2024), and take their error references from 50-digit `mpmath` exponentials.

## Reproducing the published numbers

* `data/` contains the **exact artifacts of the audited run** referenced in the
  manuscript (`benchmark_log.txt` includes the per-experiment aggregates: MPF
  order-4 ratios 16.0/17.2, checkable condition 11/18, coverage 480/480,
  135/135, 18/18, polar/PEGE factors 1.4–2.7, Wilcoxon p = 0.55 pooled, etc.).
* Running `code/benchmark_reproducible.py` regenerates every CSV and
  `article_tables.tex` deterministically: in the audit environment the full run
  takes **77 s**, and excluding the wall-clock timing columns every value and
  validity flag matches the released CSVs **exactly** (verified E1–E5: 480,
  18, 135, 20 and 5 rows; max numeric deviation 0.0; all boolean flags equal).
  Only `time_*` columns differ, as they depend on machine load.
* `code/verify_integration.py` reproduces the certificate-chain checks quoted in
  the paper (sections *Certificate chain* and *Consistency*).

## Google Colab

The badge above opens `notebook/certified_unitary_exponentiation_colab.ipynb`,
which runs the whole pipeline on a free CPU runtime:

1. environment setup,
2. fast verifications,
3. benchmark in **quick mode** (reduced trial counts, ≈ 1 min) or **full
   canonical mode** (`python code/benchmark_reproducible.py`, ≈ 2 min measured),
4. side-by-side comparison of regenerated vs. released tables,
5. supplementary figures.

## Building the paper

`paper/main.tex` is fully self-contained (inline `thebibliography`, no external
figures or data files are required for compilation).

```bash
tectonic -X compile paper/main.tex --outdir paper   # single command
# or, with a classic TeX distribution (inline bibliography, no BibTeX needed):
cd paper && pdflatex main.tex && pdflatex main.tex
```

## Zenodo

Upload the repository archive (`certified-unitary-exponentiation.zip`) to Zenodo,
or link this repository directly via the GitHub–Zenodo integration after
publishing the `v1.0.0` release; `.zenodo.json` and `CITATION.cff` provide the
prefilled metadata (title, creator, ORCID, affiliation, license, and
keywords). Once Zenodo mints the concept DOI, record it in `CITATION.cff`,
`.zenodo.json`, the DOI badge at the top of this file, and `paper/main.tex`
(verifying any remaining `\pending{}` placeholders in the manuscript source).

## License

MIT — see [LICENSE](LICENSE).

## Researcher & Outreach

- **ORCID:** [0000-0002-5132-2769](https://orcid.org/0000-0002-5132-2769)
- **GitHub:** [matematicas521GitHub](https://github.com/matematicas521GitHub)
- **Google Scholar:** [Fernando José Hernández Gómez](https://scholar.google.com/citations?hl=es&user=BhplfG8AAAAJ)
- **YouTube:** [Math with Fernando Hernández](https://www.youtube.com/@fernandojosehernandezgomez7912)
