# BACI HS92 Trade Network Spillover Project

This repository contains code and manuscript materials for the analysis of spillover effects in international trade network formation using BACI HS92 data (1995-2024).

## Repository Structure

- `overleaf_upload/`: article and LaTeX tables/figures
- `trade_network_pipeline/`: data processing, null-model simulation, and inference scripts
- `notebooks/`: project notebooks tracked in the repository
- `docs/`: thesis draft documents and compiled thesis PDF
- `country_*.csv`, `product_codes_HS92_V202601.csv`: country/product metadata and controls used by the pipeline

Local-only (not tracked on GitHub):

- `Analysis_1/`: intermediate analysis workspace
- `Testing_Networks-main/`: external testing materials

## Data

Raw BACI datasets are large and are excluded from version control by default.

- Source: CEPII BACI
- Website: http://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=37

## Reproducibility Notes

1. Install Python dependencies from `trade_network_pipeline/requirements.txt`.
2. Place BACI source files in `BACI_datasets/` (ignored by git).
3. Run scripts in `trade_network_pipeline/` to regenerate processed outputs.

## Citation Link for Article

Use this repository URL in the manuscript:

`https://github.com/gemre/BACI_HS92_V202601`
