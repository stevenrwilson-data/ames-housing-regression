# Ames Housing MLR

How accurately can property characteristics predict residential sale prices in Ames, Iowa, and how closely do R and Python agree on predictor selection and individual house prices?

**Full write-up:** https://srw-data-portfolio.pages.dev/projects/regression-diagnostics.html

## Data

Dean De Cock's Ames Housing dataset covers 2,930 homes and 82 variables from city assessor records and residential sales from 2006 through 2010. Cleaning excluded sales labeled `Abnorml`, homes with more than 4,000 square feet of above-ground living area, and nine records with unresolved missing values. Both analyses used the same 2,182 training houses and 546 test houses.

## Methods

- Modeled log sale price using 10-fold cross-validated LASSO for screening, then refit the selected predictors with ordinary least squares.
- Compared the refit with smaller models selected by backward AIC and BIC. Used a paired bootstrap with 10,000 resamples to compare test errors.
- Compared predictions house by house and inspected residuals, leverage and rare categories in the model matrix.

## Key findings

- Test RMSE was $21,081 in R and $21,134 in Python, a difference of $53.
- All 43 predictors in the final R model appeared in Python's 45. At the LASSO stage, all 56 predictors selected in R appeared in Python's 62.
- The median absolute difference between the models' predictions was $308. For 90% of test houses, the predictions were within $929 of each other.

## Repository contents

- `ames_mlr.R` — cleans the data, creates the train/test split, fits models and runs diagnostics.
- `ames_mlr.py` — repeats model selection in Python and compares held-out predictions.
- `AmesHousing.xls`, `DataDocumentation.txt` — the source data and its variable documentation.
- `train.csv`, `test.csv` — the committed train/test split written by the R script.
- `py_test_predictions.csv` — Python's test-set predictions.
- `bootstrap_comparison.txt` — paired bootstrap comparison of the three Python models.
- `images/` — figures.

## How to run

From the project directory:

1. Run `Rscript ames_mlr.R` with `AmesHousing.xls` present. R packages: `ggplot2`, `dplyr`, `readxl`, `broom`, `car`, `lmtest`, `Matrix`, `glmnet`, `patchwork`, `ragg`, `scales`.
2. Run `python ames_mlr.py` with NumPy, pandas, statsmodels, Matplotlib and scikit-learn installed. It reads `train.csv` and `test.csv` written by R.

Both scripts load a shared chart theme from a `templates` folder one level above the project (`../templates/srw-charts-theme.R` and `../templates/srw-charts.mplstyle`). Those theme files are not part of this repository, so remove or replace those lines to run the scripts elsewhere.

## Limitations

- Only five homes exceeded the size cutoff, leaving too little evidence to model prices in that range.
- A category represented by a single training house could fit that house exactly while leaving both Cook's distance and the standardized residual undefined.
