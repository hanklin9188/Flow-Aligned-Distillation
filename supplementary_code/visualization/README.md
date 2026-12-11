# Experimental figure reproduction

The selected manuscript figures are generated from archived evidence only. No model training, inference, calibration or benchmark is required or invoked.

Install the plotting requirements in `scripts/requirements.txt` and an accessible LaTeX installation (Times fonts; Matplotlib uses LaTeX). From this directory:

```bash
python scripts/publication_figures.py --mode all --output figure_candidates
python scripts/verify_publication_figures.py --candidates figure_candidates
```

This exports A/B/C candidates at 6.55-inch width, copies the selected B/C/B vector PDFs into `figures/`, and renders the appendix panels. The normal `scripts/build.ps1` uses shipped figure PDFs and needs only LaTeX/BibTeX/TikZ, without Python.

`data/verified_results.json` is the unchanged numerical source. All primary means and sample SDs are retained; single-run studies have no uncertainty intervals. The nested study retains approximate original graphical precision. Legacy implementation names such as `velocity_pca` are unchanged; their display correspondence is residual-update PCA, as documented in `data/terminology_correspondence.json`.

The replacement-cost matrix and some original six-objective diagnostics were supplied as graphics rather than numeric arrays. `replacement_graphic_manifest.json` preserves the original RGB field/nonlinear colorbar and its coordinates. `diagnostic_graphic_manifest.json` preserves normalized original PDF bar heights and tick positions, without claiming new raw measurements. `scale_graphic_manifest.json` records exact field/colorbar crop hashes and original tick locations. Prepared PNG fields are included; no values are reverse-engineered from color. These heatmaps are hybrid raster/vector PDFs; ordinary score/diagnostic/nested plots are vector with embedded Type-1 fonts. Figure 1 is unchanged.

Do not use the legacy `generate_assets.py` to rebuild scientific data: it is an archival reconstruction utility. Use the dedicated publication renderer above. The legacy `refresh_terminology_figures.py` entry point now forwards to this renderer.

The separate [synthetic recoverability illustration](SYNTHETIC_RECOVERABILITY.md) uses only deterministic matrices and independent exact-rational verification. It reads no model/checkpoint or historical experiment data.
