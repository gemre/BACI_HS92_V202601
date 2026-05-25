# BACI HS92 Trade Network Spillover Project

This repository contains code and manuscript materials for the analysis of spillover effects in international trade network formation using BACI HS92 data (1995-2024).

## Repository Structure

- `overleaf_upload/`: article and LaTeX tables/figures
- `trade_network_pipeline/`: data processing, null-model simulation, and inference scripts
- `Analysis_1/`: intermediate analysis notebooks and summary outputs
- `Testing_Networks-main/`: external testing notebooks and sample network files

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

`https://github.com/your-username/BACI_HS92_V202601`

Replace `your-username` with your GitHub username after creating the remote repository.
