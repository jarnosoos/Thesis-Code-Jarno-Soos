# Drivers of apparel lifetime and end-of-life pathways: microsimulation and dynamic MFA

Code, calibration results and processed data accompanying the MSc Industrial Ecology thesis

> **Incorporating the dynamics of apparel lifetime and end-of-life pathways in their model representations** — Jarno Soos, Leiden University & Delft University of Technology, [2027].
> [Link to the thesis in the repository, once available]

The code builds an agent-based microsimulation of consumers (agents) and their garments for the Netherlands and India (2000–2049). Each agent and garment is assigned the attributes identified in the thesis as drivers of apparel lifetime and end-of-life pathways (age, gender, education, income, environmental awareness, charity concern, fashion awareness, repair skills, purchase amount, garment type, occasionality, brand, price, quality, fit and convenience). Calibrated models then estimate, per garment:

- the disposal reason (quality, fit or fashion; multinomial model),
- the repair probability (logistic model),
- the probability of sustainable disposal versus discarding and, conditional on sustainable disposal, the choice between recycling, donation to charity, donation to friends or family and selling (two-stage logit/softmax model),
- the expected lifetime (base lifetime per garment type plus additive driver effects).

Monte Carlo runs give yearly, mass-weighted end-of-life pathway distributions and lifetime distributions (with 90% simulation ranges). These are converted into cohort survival matrices and used in a dynamic material flow analysis (dMFA) of Dutch apparel. Its outflows are compared with a conventional fixed lifetime distribution and with observed textile waste data.

---

## Repository structure

```
├── Transform raw data.ipynb              # 1. Raw data -> model input distributions
├── Lifespan_simulation.ipynb             # 2. Calibration, microsimulation, Monte Carlo, contribution analyses
├── MFA_simulation.ipynb                  # 3. Dynamic MFA and comparison with observations
├── Data_quality_vs_contribution_plot.ipynb  # 4. Data quality vs. contribution figure (thesis Figure 17)
├── Functions_for_lifespan_simulation.py  # All model functions used by the simulation notebook
├── Functions documentation.ipynb         # Explanation of every function in the .py file
├── environment.yml                       # Conda environment
├── Raw data/                             # Source data, per country and attribute
│   ├── India/
│   └── The Netherlands/
├── Transformed data/                     # Output of step 1, input of step 2
├── Calibration results/                  # Calibrated model parameters (output of step 2)
└── Lifespan simulation results/          # Cohort matrices and pathway distributions (output of step 2, input of step 3)
```

## Installation

Install [Miniconda or Anaconda](https://docs.conda.io/), then run from the repository folder:

```bash
conda env create -f environment.yml
conda activate Thesis
jupyter lab
```

The code was developed and run with Python 3.12 on Windows 11. The main package versions are listed in `environment.yml`.

## How to reproduce the results

Run the notebooks in this order, each from top to bottom ("Run all"), with the repository folder as the working directory:

| Step | Notebook | What it does | Main outputs |
|---|---|---|---|
| 1 | `Transform raw data.ipynb` | Cleans the raw data and derives the yearly distributions per attribute and country, extended to 2000–2050. Also derives the base end-of-life pathway distributions. | `Transformed data/*.csv` |
| 2 | `Lifespan_simulation.ipynb` | Creates the agent and garment populations, calibrates the disposal reason, repair and disposal pathway models and the base lifetimes, runs the Monte Carlo simulations and the contribution analyses (Shapley values and leave-one-out). | `Calibration results/*.csv`, `Lifespan simulation results/*.csv`, thesis figures 9–16 |
| 3 | `MFA_simulation.ipynb` | Builds the apparel inflow time series, runs the dMFA with the microsimulation cohort matrices and with a conventional lifetime distribution, and compares both with observed textile waste. | Thesis figures 18–19, tables 8–9 |
| 4 | `Data_quality_vs_contribution_plot.ipynb` | Plots attribute contributions against data quality scores. | Thesis figure 17 |

Step 1 only needs to be re-run if the raw data change. The outputs of each step are included in the repository, so you can start at any step.

*Runtime.* The Monte Carlo part of step 2 (100 simulations × 2 countries × all years, with 100 agents each) takes a long time; expect several hours on a laptop. The number of simulations (`n_simulations`) and agents (`n_agents`) can be lowered in the notebook for a quick test run.

*Randomness.* Each simulation and year uses its own fixed random seed (see `Functions documentation.ipynb`), so the results are reproducible with the same settings.

*Internet access.* Step 3 downloads apparel trade data from the Eurostat Comext API, so it needs an internet connection.

## Data

All data sources are listed in Appendix K of the thesis, with the evaluation of their quality in Appendix L. Most raw data are included in `Raw data/` (e.g. CBS, UN Comtrade, UN World Population Prospects, World Bank, Rijkswaterstaat and Indian government statistics). Their original licences and terms of use apply.

The following data are not included because their terms of use do not allow redistribution. Download them yourself and place them in the folder shown:

| Data | Source | Place in |
|---|---|---|
| H&M article and transaction data (`articles.csv`, `transactions_train.csv`) | Kaggle competition *H&M Personalized Fashion Recommendations* (accept the competition rules to download) | `Raw data/The Netherlands/Garment prices/` |

If you only want to re-run steps 2–4, you do not need these files: their processed results are in `Transformed data/`.

## Model documentation

- `Functions documentation.ipynb` explains each function in `Functions_for_lifespan_simulation.py`: its inputs, outputs and assumptions.
- The markdown cells in each notebook explain the data transformations and modelling choices step by step.
- The full methodology is described in Section 4 and Appendices C–I of the thesis.

## Citation

If you use this code, please cite the thesis and the archived version of this repository:

> Soos, J. (2027). *Incorporating the dynamics of apparel lifetime and end-of-life pathways in their model representations* (Code, version 1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25096946

## Licence

Code: [MIT licence](LICENSE). Processed data and calibration results created in this project: CC BY 4.0. Raw data remain subject to the licences of their original providers.

## Contact

Jarno Soos - www.linkedin.com/in/jarno-soós-04879020a
