# Overleaf Project — Performance Evaluation of Parallel Image Filtering Using MPI

## Files

- `main.tex` — IEEE conference-format LaTeX source (4 core figures, 5 tables, Algorithm 1, 20 references).
- `figs/` — Core figures used in the paper:
  - `model_endtoend.pdf` — Analytical filtering-only vs. end-to-end speedup
  - `measured_strong_scaling.png` — Measured strong scaling speedup and efficiency
  - `measured_phase_breakdown.png` — Measured phase time breakdown (Scatter, Halo, Compute, Gather)
  - `paper_vs_measured_comparison.png` — Analytical predictions vs. measured speedup across workloads
- `scripts/make_model_graphs.py` — Script used to regenerate the analytical figures.

## Upload and compile

1. In Overleaf, choose **New Project → Upload Project**.
2. Upload this ZIP file.
3. Set `main.tex` as the main document if needed.
4. Select **pdfLaTeX** and compile twice so references, figures, and numbering settle.
