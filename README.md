# Beyond the 60/40 Portfolio

## Online-Feedback Scenario-Wealth Adaptive CVaR and the Role of Listed Alternative Assets

This repository contains the final Python implementation and reproducible result files for the UCL MSc dissertation by Wen-Ling Chen. The study evaluates an online-feedback, scenario-wealth adaptive Conditional Value-at-Risk (CVaR) portfolio model across traditional, all-asset and alternatives-only investment universes.

The empirical design uses 2008–2017 for calibration, 2018–2021 for model development and 2022–2025 for final evaluation. Eight strategies are reproduced, together with the main performance tables, figures and robustness diagnostics used in the dissertation.

## Repository contents

- `output/Online_Feedback_Scenario_Wealth_Adaptive_CVaR_Final.py`: final standalone model and analysis code.
- `results/tables/`: final performance, hypothesis and robustness tables.
- `results/figures/`: final dissertation figures.
- `results/gfc_exclusion/`: robustness test excluding the Global Financial Crisis from calibration.
- `requirements.txt`: pinned Python dependencies used for the reproducibility run.
- `SHA256SUMS.txt`: file hashes for integrity checking.

## Data availability

The underlying LSEG Workspace data are proprietary and are therefore not redistributed in this public repository. Access to the licensed inputs may be requested from the author and is available to authorised UCL reviewers through the separately supplied institutional materials.

The model expects these input files:

- `output/online_feedback_scenario_wealth_adaptive_cvar/inputs/daily_asset_returns_2008_to_2025.csv`
- `output/online_feedback_scenario_wealth_adaptive_cvar/inputs/monthly_returns_2008-01_to_2025-12.csv`
- `data/DGS3MO_2008_2025.csv`

The asset-return panels use a date index and decimal returns, with the following columns:

`Global_Equity`, `Bond`, `Listed_Private_Equity`, `Infrastructure`, `Real_Estate`, `Gold`, `Commodity`, and `Natural_Resources`.

`DGS3MO_2008_2025.csv` contains the public Federal Reserve three-month Treasury constant-maturity yield series. See the README files in the input directories for the expected formats.

## Reproducing the results

Python 3.12.13 was used for the final verified run. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
MPLCONFIGDIR=.matplotlib-cache python output/Online_Feedback_Scenario_Wealth_Adaptive_CVaR_Final.py
```

The script writes the full generated output to `output/online_feedback_scenario_wealth_adaptive_cvar/`. The principal summary tables and figures from the completed run are committed separately under `results/`, allowing the reported outputs to be inspected without redistributing the licensed inputs.

## Verified implementation

The final code SHA-256 is:

`9f6369949194f7d9ac0f3effc714e49860dbbe11b6dd0762c5c918bf7108ba9d`

The committed outputs cover all eight strategies, the development-only parameter grid, hypothesis analyses, diversification-ratio diagnostics, leave-one-alternative-out tests, Global Financial Crisis calibration exclusion, one-at-a-time sensitivity analysis, paired block bootstrap and accounting audits.

## Citation

Chen, W.-L. (2026) *Beyond the 60/40 Portfolio: Online-Feedback Scenario-Wealth Adaptive CVaR and the Role of Listed Alternative Assets*. MSc dissertation, University College London.
