# ============================================================
# TABLE OF CONTENTS
# ============================================================
#
# A. Load and prepare train/test data
#    1. Load the already-clean train and test sets
#    2. Separate the response variable
#    3. Verify data against the R reference values
#    4. Temporarily combine predictors for consistent encoding
#    5. Split back into the original train and test sets
#    6. Verify alignment
#
# B. LASSO variable selection
#    1. Standardize predictors using the training set only
#    2. Run 10-fold cross-validated LASSO
#    3. Apply the 1-SE rule
#    4. Fit LASSO at the 1-SE alpha
#    5. Identify selected predictors
#
# C. OLS refit on LASSO-selected predictors
#    1. Remove the exact duplicate predictor
#    2. Build the OLS design matrix
#    3. Check matrix rank before fitting
#    4. Fit ordinary least squares
#    5. Report basic model statistics
#
# D. Backward AIC and BIC model selection
#    1. Define the backward-selection function
#    2. Run backward AIC selection
#    3. Run backward BIC selection
#    4. Compare the selected models
#
# E. Test-set model performance
#    1. Define a function for test-set predictions
#    2. Evaluate all three models
#    3. Report out-of-sample performance
#
# F. Paired bootstrap comparison of test performance
#    1. Generate dollar-scale predictions for each model
#    2. Define metric calculations
#    3. Run paired bootstrap resampling
#    4. Calculate 95% bootstrap confidence intervals
#    5. Report paired performance differences
#    6. All three pairs, saved to bootstrap_comparison.txt
#
# G. Final model selection
#    1. Designate the BIC model as the final model
#
# H. Final model visualization
#    1. Predicted vs actual — test set
# ============================================================

# ============================================================
# A. Load and prepare train/test data
# ============================================================

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import Lasso, LassoCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from matplotlib import font_manager

# ---------------------------------------------------------------------------
# PORTFOLIO CHART THEME — SINGLE SOURCE OF TRUTH
# Edit srw-charts.mplstyle in the shared templates folder to change global
# chart styling.
# EDIT 2026-10-31: the style file now lives only in github/templates, one
# level up from this project folder, instead of a copy next to this script.
# ---------------------------------------------------------------------------
SRW_THEME_FILE = Path(__file__).resolve().parent.parent / "templates" / "srw-charts.mplstyle"
if not SRW_THEME_FILE.is_file():
    raise FileNotFoundError(f"Portfolio chart theme not found: {SRW_THEME_FILE}")
plt.style.use(str(SRW_THEME_FILE))
# EDIT 2026-10-29: colours are read from the loaded style file instead of
# being typed here, so changing srw-charts.mplstyle changes this chart too.
SRW_FIELD = plt.rcParams["figure.facecolor"]      # page background
SRW_PANEL = plt.rcParams["axes.facecolor"]        # plot area
SRW_SAND = plt.rcParams["axes.titlecolor"]        # titles
SRW_SALMON = plt.rcParams["text.color"]           # body text, axis labels
SRW_TICK = plt.rcParams["xtick.labelcolor"]       # tick labels
SRW_FRAME = plt.rcParams["axes.edgecolor"]        # axis lines
SRW_PALETTE = plt.rcParams["axes.prop_cycle"].by_key()["color"]  # series colours
# EDIT 2026-10-29: font roles. Titles in Montserrat (set here); everything
# else uses the style file's body font (Helvetica, Arial fallback).
SRW_FONT = "Montserrat"                              # titles only
SRW_BODY_FONT = plt.rcParams["font.sans-serif"]      # body text, from style file
SRW_DPI = 200


# ------------------------------------------------------------
# 1. Load the already-clean train and test sets
# ------------------------------------------------------------

train = pd.read_csv("train.csv", keep_default_na=False)
test = pd.read_csv("test.csv", keep_default_na=False)


# ------------------------------------------------------------
# 2. Separate the response variable
# ------------------------------------------------------------

y_train = np.log(train["SalePrice"])
y_test = np.log(test["SalePrice"])

# ------------------------------------------------------------
# 3. Verify data against the R reference values
# ------------------------------------------------------------

# These values were recorded from the final R train/test datasets.
# They verify that Python is using the exact same observations.
expected_train_shape = (2182, 78)
expected_test_shape = (546, 78)

expected_train_log_sum = 26283.13468112
expected_test_log_sum = 6561.66730467

if train.shape != expected_train_shape:
    raise ValueError(
        f"Unexpected train shape: {train.shape}; "
        f"expected {expected_train_shape}"
    )

if test.shape != expected_test_shape:
    raise ValueError(
        f"Unexpected test shape: {test.shape}; "
        f"expected {expected_test_shape}"
    )

if not np.isclose(
    y_train.sum(),
    expected_train_log_sum,
    rtol=0.0,
    atol=1e-8
):
    raise ValueError(
        "Training log(SalePrice) checksum does not match R."
    )

if not np.isclose(
    y_test.sum(),
    expected_test_log_sum,
    rtol=0.0,
    atol=1e-8
):
    raise ValueError(
        "Test log(SalePrice) checksum does not match R."
    )

print("\nDATA VERIFICATION")
print("Train/test dimensions match R.")
print("log(SalePrice) checksums match R.")

X_train_raw = train.drop(columns="SalePrice")
X_test_raw = test.drop(columns="SalePrice")
# MS_SubClass contains category codes, not a continuous numeric measurement.
# R retained it as a factor; CSV export loses that factor metadata, so restore
# its categorical meaning explicitly before one-hot encoding.
X_train_raw["MS_SubClass"] = X_train_raw["MS_SubClass"].astype(str)
X_test_raw["MS_SubClass"] = X_test_raw["MS_SubClass"].astype(str)

# ------------------------------------------------------------
# 4. Temporarily combine predictors for consistent encoding
# ------------------------------------------------------------

combined = pd.concat(
    [X_train_raw, X_test_raw],
    keys=["train", "test"]
)

combined_encoded = pd.get_dummies(
    combined,
    drop_first=True,
    dtype=float
)


# ------------------------------------------------------------
# 5. Split back into the original train and test sets
# ------------------------------------------------------------

X_train = combined_encoded.loc["train"].copy()
X_test = combined_encoded.loc["test"].copy()


# ------------------------------------------------------------
# 6. Verify alignment
# ------------------------------------------------------------

print("Train design matrix:", X_train.shape)
print("Test design matrix: ", X_test.shape)
print("Columns identical:   ", X_train.columns.equals(X_test.columns))



# ============================================================
# B. LASSO variable selection
# ============================================================

# ------------------------------------------------------------
# 1. Standardize predictors using the training set only
# ------------------------------------------------------------

scaler = StandardScaler()

# Only the training matrix is scaled. Scaling exists so LASSO penalizes
# predictors on comparable scales; the OLS refit and all predictions use
# the original unscaled values.
X_train_scaled = scaler.fit_transform(X_train)


# ------------------------------------------------------------
# 2. Run 10-fold cross-validated LASSO
# ------------------------------------------------------------

# Shuffle the training rows before assigning folds so the folds
# behave more like the randomized folds used by cv.glmnet in R.
cv = KFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

lasso_cv = LassoCV(
    cv=cv,
    max_iter=100000,
    n_jobs=-1
)

lasso_cv.fit(X_train_scaled, y_train)


# ------------------------------------------------------------
# 3. Apply the 1-SE rule
# ------------------------------------------------------------

# Mean validation error for each tested alpha.
mean_mse = lasso_cv.mse_path_.mean(axis=1)

# Standard error of validation error for each tested alpha.
se_mse = (
    lasso_cv.mse_path_.std(axis=1, ddof=1)
    / np.sqrt(lasso_cv.mse_path_.shape[1])
)

# Locate the alpha with minimum cross-validation error.
min_index = np.argmin(mean_mse)

# The 1-SE threshold is one standard error above the minimum error.
one_se_threshold = mean_mse[min_index] + se_mse[min_index]

# LassoCV stores alphas from largest penalty to smallest penalty.
# The 1-SE rule chooses the largest alpha whose error is still
# within one standard error of the minimum.
eligible = np.where(mean_mse <= one_se_threshold)[0]
one_se_index = eligible[0]
alpha_1se = lasso_cv.alphas_[one_se_index]


# ------------------------------------------------------------
# 4. Fit LASSO at the 1-SE alpha
# ------------------------------------------------------------

lasso_1se = Lasso(
    alpha=alpha_1se,
    max_iter=100000
)

lasso_1se.fit(X_train_scaled, y_train)


# ------------------------------------------------------------
# 5. Identify selected predictors
# ------------------------------------------------------------

selected_mask = lasso_1se.coef_ != 0
selected_predictors = X_train.columns[selected_mask]

print("\nLASSO RESULTS")
print(f"CV-minimum alpha: {lasso_cv.alpha_:.8f}")
print(f"1-SE alpha:       {alpha_1se:.8f}")
print(f"Predictors kept:  {len(selected_predictors)}")

print("\nSelected predictors")
for predictor in selected_predictors:
    print(predictor)

# ============================================================
# C. OLS refit on LASSO-selected predictors
# ============================================================

# ------------------------------------------------------------
# 1. Remove the exact duplicate predictor
# ------------------------------------------------------------

# Exterior_1st_PreCast and Exterior_2nd_PreCast are identical
# across the training data. Keeping both makes the OLS design
# matrix rank-deficient, so retain only Exterior_1st_PreCast.
# EDIT 2026-10-29: only drop the column if LASSO actually selected it.
# The old line raised a KeyError on any run where it was not selected.
ols_predictors = selected_predictors.drop(
    "Exterior_2nd_PreCast", errors="ignore"
)


# ------------------------------------------------------------
# 2. Build the OLS design matrix
# ------------------------------------------------------------

# Use the original, unscaled predictor values for OLS.
X_ols = X_train.loc[:, ols_predictors].copy()

# Add an intercept explicitly for statsmodels.
X_ols = sm.add_constant(X_ols, has_constant="add")


# ------------------------------------------------------------
# 3. Check matrix rank before fitting
# ------------------------------------------------------------

matrix_rank = np.linalg.matrix_rank(X_ols.to_numpy())
matrix_columns = X_ols.shape[1]

print("\nOLS DESIGN MATRIX")
print(f"Columns including intercept: {matrix_columns}")
print(f"Matrix rank:                 {matrix_rank}")
print(f"Full rank:                   {matrix_rank == matrix_columns}")


# ------------------------------------------------------------
# 4. Fit ordinary least squares
# ------------------------------------------------------------

ols_1se = sm.OLS(y_train, X_ols).fit()


# ------------------------------------------------------------
# 5. Report basic model statistics
# ------------------------------------------------------------

print("\nOLS REFIT — LASSO 1-SE VARIABLES")
print(f"Predictors:       {len(ols_predictors)}")
print(f"Adjusted R²:      {ols_1se.rsquared_adj:.5f}")
print(f"Residual SE:      {np.sqrt(ols_1se.mse_resid):.5f}")
print(f"AIC:              {ols_1se.aic:.2f}")
print(f"BIC:              {ols_1se.bic:.2f}")
print("\nLASSO 1-SE + OLS predictors")

for predictor in ols_predictors:
    print(predictor)

print(f"\nTotal predictors: {len(ols_predictors)}")

# ============================================================
# D. Backward AIC and BIC model selection
# ============================================================

# ------------------------------------------------------------
# 1. Define the backward-selection function
# ------------------------------------------------------------

def backward_selection(X, y, criterion):
    """
    Repeatedly remove one predictor at a time when doing so
    improves the selected information criterion.

    Lower AIC or BIC is better.
    """

    criterion = criterion.upper()

    if criterion not in {"AIC", "BIC"}:
        raise ValueError("criterion must be 'AIC' or 'BIC'")

    remaining = list(X.columns)

    # Helper function for fitting OLS with an intercept.
    def fit_model(columns):
        X_model = sm.add_constant(
            X.loc[:, columns],
            has_constant="add"
        )

        return sm.OLS(y, X_model).fit()

    # Begin with the complete LASSO-selected OLS model.
    current_model = fit_model(remaining)

    if criterion == "AIC":
        current_score = current_model.aic
    else:
        current_score = current_model.bic

    # At each step, try dropping every remaining predictor.
    while len(remaining) > 1:

        candidate_results = []

        for predictor in remaining:

            trial_predictors = [
                column for column in remaining
                if column != predictor
            ]

            trial_model = fit_model(trial_predictors)

            if criterion == "AIC":
                trial_score = trial_model.aic
            else:
                trial_score = trial_model.bic

            candidate_results.append(
                (trial_score, predictor, trial_model)
            )

        # Find the single deletion producing the lowest score.
        best_score, predictor_to_drop, best_model = min(
            candidate_results,
            key=lambda result: result[0]
        )

        # Keep the deletion only if it improves the criterion.
        if best_score < current_score:

            remaining.remove(predictor_to_drop)

            current_model = best_model
            current_score = best_score

        else:
            break

    return current_model, remaining


# ------------------------------------------------------------
# 2. Run backward AIC selection
# ------------------------------------------------------------

X_stepwise = X_train.loc[:, ols_predictors].copy()

ols_aic, aic_predictors = backward_selection(
    X_stepwise,
    y_train,
    criterion="AIC"
)


# ------------------------------------------------------------
# 3. Run backward BIC selection
# ------------------------------------------------------------

ols_bic, bic_predictors = backward_selection(
    X_stepwise,
    y_train,
    criterion="BIC"
)


# ------------------------------------------------------------
# 4. Compare the selected models
# ------------------------------------------------------------

print("\nBACKWARD AIC/BIC RESULTS")

print("\nLASSO 1-SE + OLS")
print(f"Predictors:       {len(ols_predictors)}")
print(f"Adjusted R²:      {ols_1se.rsquared_adj:.5f}")
print(f"Residual SE:      {np.sqrt(ols_1se.mse_resid):.5f}")

print("\nAIC model")
print(f"Predictors:       {len(aic_predictors)}")
print(f"Adjusted R²:      {ols_aic.rsquared_adj:.5f}")
print(f"Residual SE:      {np.sqrt(ols_aic.mse_resid):.5f}")
print(f"AIC:              {ols_aic.aic:.2f}")
print(f"BIC:              {ols_aic.bic:.2f}")

print("\nBIC model")
print(f"Predictors:       {len(bic_predictors)}")
print(f"Adjusted R²:      {ols_bic.rsquared_adj:.5f}")
print(f"Residual SE:      {np.sqrt(ols_bic.mse_resid):.5f}")
print(f"AIC:              {ols_bic.aic:.2f}")
print(f"BIC:              {ols_bic.bic:.2f}")


# ============================================================
# E. Test-set model performance
# ============================================================

# ------------------------------------------------------------
# 1. Define a function for test-set predictions
# ------------------------------------------------------------

def evaluate_model(model, predictors, X_test, y_test_log):
    """
    Evaluate an OLS model on the untouched test set.

    Predictions are made on the log-price scale and then
    transformed back to dollars for interpretation.
    """

    # Build the test design matrix using exactly the predictors
    # retained by the corresponding training model.
    X_test_model = X_test.loc[:, predictors].copy()

    # Add the intercept expected by statsmodels.
    X_test_model = sm.add_constant(
        X_test_model,
        has_constant="add"
    )

    # Predict log(SalePrice).
    predicted_log_price = model.predict(X_test_model)

    # Convert both actual and predicted values back to dollars.
    actual_price = np.exp(y_test_log)
    predicted_price = np.exp(predicted_log_price)

    # Root mean squared error penalizes large prediction errors.
    rmse = np.sqrt(
        np.mean((actual_price - predicted_price) ** 2)
    )

    # Mean absolute error gives the average dollar error.
    mae = np.mean(
        np.abs(actual_price - predicted_price)
    )

    # Mean absolute percentage error expresses error relative
    # to the actual selling price.
    mape = np.mean(
        np.abs(
            (actual_price - predicted_price)
            / actual_price
        )
    ) * 100

    return rmse, mae, mape


# ------------------------------------------------------------
# 2. Evaluate all three models
# ------------------------------------------------------------

lasso_rmse, lasso_mae, lasso_mape = evaluate_model(
    ols_1se,
    ols_predictors,
    X_test,
    y_test
)

aic_rmse, aic_mae, aic_mape = evaluate_model(
    ols_aic,
    aic_predictors,
    X_test,
    y_test
)

bic_rmse, bic_mae, bic_mape = evaluate_model(
    ols_bic,
    bic_predictors,
    X_test,
    y_test
)


# ------------------------------------------------------------
# 3. Report out-of-sample performance
# ------------------------------------------------------------

print("\nTEST-SET PERFORMANCE")

print("\nLASSO 1-SE + OLS")
print(f"Predictors: {len(ols_predictors)}")
print(f"RMSE:       ${lasso_rmse:,.0f}")
print(f"MAE:        ${lasso_mae:,.0f}")
print(f"MAPE:       {lasso_mape:.2f}%")

print("\nAIC model")
print(f"Predictors: {len(aic_predictors)}")
print(f"RMSE:       ${aic_rmse:,.0f}")
print(f"MAE:        ${aic_mae:,.0f}")
print(f"MAPE:       {aic_mape:.2f}%")

print("\nBIC model")
print(f"Predictors: {len(bic_predictors)}")
print(f"RMSE:       ${bic_rmse:,.0f}")
print(f"MAE:        ${bic_mae:,.0f}")
print(f"MAPE:       {bic_mape:.2f}%")

# ============================================================
# F. Paired bootstrap comparison of test performance
# ============================================================

# ------------------------------------------------------------
# 1. Generate dollar-scale predictions for each model
# ------------------------------------------------------------

def predict_prices(model, predictors, X_test):
    """
    Generate SalePrice predictions in dollars using the exact
    predictors retained by a fitted statsmodels OLS model.
    """

    X_model = X_test.loc[:, predictors].copy()

    X_model = sm.add_constant(
        X_model,
        has_constant="add"
    )

    predicted_log_price = model.predict(X_model)

    return np.exp(predicted_log_price)


actual_price = np.exp(y_test.to_numpy())

pred_lasso = predict_prices(
    ols_1se,
    ols_predictors,
    X_test
)

pred_aic = predict_prices(
    ols_aic,
    aic_predictors,
    X_test
)

pred_bic = predict_prices(
    ols_bic,
    bic_predictors,
    X_test
)


# ------------------------------------------------------------
# 2. Define metric calculations
# ------------------------------------------------------------

def calculate_metrics(actual, predicted):
    """
    Calculate RMSE, MAE, and MAPE on the dollar scale.
    """

    errors = actual - predicted

    rmse = np.sqrt(np.mean(errors ** 2))
    mae = np.mean(np.abs(errors))
    mape = np.mean(np.abs(errors / actual)) * 100

    return rmse, mae, mape


# ------------------------------------------------------------
# 3. Run paired bootstrap resampling
# ------------------------------------------------------------

# Each bootstrap sample resamples house indices rather than
# resampling each model separately. This preserves the paired
# comparison because every model is evaluated on the same houses.
n_bootstrap = 10000

rng = np.random.default_rng(42)

# Store AIC - LASSO and BIC - LASSO differences.
aic_minus_lasso = np.empty((n_bootstrap, 3))
bic_minus_lasso = np.empty((n_bootstrap, 3))
# EDIT 2026-10-31: third pair (BIC - AIC). Computed from the same resampled
# houses inside the same loop, so the two existing pairs are unchanged.
bic_minus_aic = np.empty((n_bootstrap, 3))

n_test = len(actual_price)

for i in range(n_bootstrap):

    # Sample 546 test houses with replacement.
    sample_index = rng.integers(
        0,
        n_test,
        size=n_test
    )

    actual_sample = actual_price[sample_index]

    lasso_metrics = calculate_metrics(
        actual_sample,
        pred_lasso[sample_index]
    )

    aic_metrics = calculate_metrics(
        actual_sample,
        pred_aic[sample_index]
    )

    bic_metrics = calculate_metrics(
        actual_sample,
        pred_bic[sample_index]
    )

    aic_minus_lasso[i] = (
        np.array(aic_metrics)
        - np.array(lasso_metrics)
    )

    bic_minus_lasso[i] = (
        np.array(bic_metrics)
        - np.array(lasso_metrics)
    )

    # EDIT 2026-10-31: BIC - AIC for the same resampled houses.
    bic_minus_aic[i] = (
        np.array(bic_metrics)
        - np.array(aic_metrics)
    )


# ------------------------------------------------------------
# 4. Calculate 95% bootstrap confidence intervals
# ------------------------------------------------------------

def bootstrap_interval(values):
    """
    Return the central 95% bootstrap percentile interval.
    """

    lower = np.percentile(values, 2.5)
    upper = np.percentile(values, 97.5)

    return lower, upper


metric_names = ["RMSE", "MAE", "MAPE"]


# ------------------------------------------------------------
# 5. Report paired performance differences
# ------------------------------------------------------------

print("\nPAIRED BOOTSTRAP MODEL COMPARISON")
print(f"Bootstrap samples: {n_bootstrap:,}")

print("\nAIC minus LASSO")
for j, metric in enumerate(metric_names):

    lower, upper = bootstrap_interval(
        aic_minus_lasso[:, j]
    )

    observed = [
        aic_rmse - lasso_rmse,
        aic_mae - lasso_mae,
        aic_mape - lasso_mape
    ][j]

    if metric in {"RMSE", "MAE"}:
        print(
            f"{metric}: "
            f"${observed:,.0f} "
            f"(95% CI: ${lower:,.0f} to ${upper:,.0f})"
        )
    else:
        print(
            f"{metric}: "
            f"{observed:.3f} percentage points "
            f"(95% CI: {lower:.3f} to {upper:.3f})"
        )


print("\nBIC minus LASSO")
for j, metric in enumerate(metric_names):

    lower, upper = bootstrap_interval(
        bic_minus_lasso[:, j]
    )

    observed = [
        bic_rmse - lasso_rmse,
        bic_mae - lasso_mae,
        bic_mape - lasso_mape
    ][j]

    if metric in {"RMSE", "MAE"}:
        print(
            f"{metric}: "
            f"${observed:,.0f} "
            f"(95% CI: ${lower:,.0f} to ${upper:,.0f})"
        )
    else:
        print(
            f"{metric}: "
            f"{observed:.3f} percentage points "
            f"(95% CI: {lower:.3f} to {upper:.3f})"
        )

# ------------------------------------------------------------
# 6. All three pairs, saved to a file  (EDIT 2026-10-31)
# ------------------------------------------------------------

# Writes every pairwise comparison (including the new BIC - AIC pair) with
# its observed difference and 95% bootstrap interval to
# bootstrap_comparison.txt in the project folder.
bootstrap_pairs = [
    ("AIC minus LASSO", aic_minus_lasso,
     [aic_rmse - lasso_rmse, aic_mae - lasso_mae, aic_mape - lasso_mape]),
    ("BIC minus LASSO", bic_minus_lasso,
     [bic_rmse - lasso_rmse, bic_mae - lasso_mae, bic_mape - lasso_mape]),
    ("BIC minus AIC", bic_minus_aic,
     [bic_rmse - aic_rmse, bic_mae - aic_mae, bic_mape - aic_mape]),
]

bootstrap_lines = [
    "PAIRED BOOTSTRAP MODEL COMPARISON (all three pairs)",
    f"Bootstrap samples: {n_bootstrap:,}   Seed: 42   Test houses: {n_test}",
    "Positive difference = first model has the larger error.",
    "",
]

for pair_name, diffs, observed_values in bootstrap_pairs:
    bootstrap_lines.append(pair_name)
    for j, metric in enumerate(metric_names):
        lower, upper = bootstrap_interval(diffs[:, j])
        observed = observed_values[j]
        crosses_zero = "yes" if lower <= 0 <= upper else "NO"
        if metric in {"RMSE", "MAE"}:
            bootstrap_lines.append(
                f"  {metric}: ${observed:,.2f}  "
                f"(95% CI: ${lower:,.2f} to ${upper:,.2f})  "
                f"crosses zero: {crosses_zero}"
            )
        else:
            bootstrap_lines.append(
                f"  {metric}: {observed:.4f} percentage points  "
                f"(95% CI: {lower:.4f} to {upper:.4f})  "
                f"crosses zero: {crosses_zero}"
            )
    bootstrap_lines.append("")

Path("bootstrap_comparison.txt").write_text("\n".join(bootstrap_lines))
print("\n".join(bootstrap_lines))
print("Saved: bootstrap_comparison.txt")

# ============================================================
# G. Final model selection
# ============================================================

# ------------------------------------------------------------
# 1. Designate the BIC model as the final model
# ------------------------------------------------------------

# The BIC model retains substantially fewer predictors while the
# paired bootstrap shows no statistically detectable degradation
# in test-set RMSE, MAE, or MAPE relative to the larger model.
final_model = ols_bic
final_predictors = bic_predictors

print("\nFINAL MODEL")
print("Selection criterion: BIC")
print(f"Predictors retained: {len(final_predictors)}")

print("\nFinal predictors")
for predictor in final_predictors:
    print(predictor)

# ============================================================
# H. Final model visualization
# ============================================================

# ------------------------------------------------------------
# 1. Predicted vs actual — test set
# ------------------------------------------------------------

# Recalculate the final BIC model's test-set metrics directly
# from the predictions that will be used in the plot.
plot_rmse, plot_mae, plot_mape = calculate_metrics(
    actual_price,
    pred_bic
)

# Verify that the plotted predictions reproduce the previously
# reported BIC test performance before creating the figure.
expected_rmse = 21134
expected_mape = 7.70

if (
    round(plot_rmse) != expected_rmse
    or round(plot_mape, 2) != expected_mape
):
    raise ValueError(
        "BIC plot metrics do not match the expected results.\n"
        f"Expected RMSE: ${expected_rmse:,.0f}; "
        f"calculated: ${plot_rmse:,.0f}\n"
        f"Expected MAPE: {expected_mape:.2f}%; "
        f"calculated: {plot_mape:.2f}%"
    )


# The observed response is already stored on the log scale.
observed_log_price = y_test.to_numpy()

# pred_bic is stored in dollars, so convert it back to the
# log scale used by the regression model and the R comparison plot.
predicted_log_price = np.log(pred_bic)


# Chart role aliases come from the single shared theme at the top.
field = SRW_FIELD
blue = SRW_PALETTE[0]
plum = SRW_PALETTE[2]
brick = SRW_PALETTE[1]
salmon = SRW_SALMON
plate = SRW_PANEL

# Create a square figure matching the dimensions and general
# appearance of the corresponding R plot.
# Match the 7 x 7 inch canvas used by the R portfolio plots.
fig, ax = plt.subplots(
    figsize=(7, 7),
    facecolor=field  # EDIT 2026-10-29: page-background colour, same as the R chart
)

ax.set_facecolor(plate)


# Plot observed versus predicted log(SalePrice).
# Transparency makes the dense center of the distribution visible.
ax.scatter(
    observed_log_price,
    predicted_log_price,
    s=34,
    alpha=0.45,
    facecolor=blue,
    edgecolor=field,
    linewidth=0.5
)


# Explicit axis limits are required so the Python and R figures
# use exactly the same plotting range.
axis_min = 10.5
axis_max = 13.4

ax.set_xlim(axis_min, axis_max)
ax.set_ylim(axis_min, axis_max)


# Add the y = x reference line.
ax.plot(
    [axis_min, axis_max],
    [axis_min, axis_max],
    linestyle="--",
    linewidth=1.6,
    color=brick
)


# Use identical tick locations on both axes.
axis_ticks = np.arange(10.5, 13.1, 0.5)

ax.set_xticks(axis_ticks)
ax.set_yticks(axis_ticks)


# Match the minimal R grid styling.
ax.set_axisbelow(True)

# EDIT 2026-10-29: the old full salmon grid override was removed. The style
# file's faint horizontal-only grid now applies, matching the R chart.

ax.minorticks_off()


# EDIT 2026-10-29: keep the left and bottom axis lines (style file colour),
# matching the R chart; only the top and right are hidden (style file default).


# Format tick labels.
ax.tick_params(
    axis="both",
    which="both",
    length=0,
    # EDIT 2026-10-29: 8 pt gap between tick labels and axes, so the x and y
    # "10.5" labels no longer collide in the bottom-left corner.
    pad=8,
    labelsize=12,
    # EDIT 2026-10-29: was colors=field (background navy), which made the
    # tick labels invisible on the dark panel. Now the theme tick colour.
    colors=SRW_TICK
)
# Tick labels in the body font (EDIT 2026-10-29: was Montserrat).
plt.setp(
    ax.get_xticklabels(),
    fontfamily=SRW_BODY_FONT,  # EDIT 2026-10-29: body font
    fontweight=400
)

plt.setp(
    ax.get_yticklabels(),
    fontfamily=SRW_BODY_FONT,  # EDIT 2026-10-29: body font
    fontweight=400
)

# Axis labels.
ax.set_xlabel(
    "Observed log(SalePrice)",
    fontsize=13,
    fontfamily=SRW_BODY_FONT,  # EDIT 2026-10-29: body font
    fontweight=400,
    color=SRW_SALMON,  # EDIT 2026-10-29: was field (invisible on dark panel)
    labelpad=10
)

ax.set_ylabel(
    "Predicted log(SalePrice)",
    fontsize=13,
    fontfamily=SRW_BODY_FONT,  # EDIT 2026-10-29: body font
    fontweight=400,
    color=SRW_SALMON,  # EDIT 2026-10-29: was field (invisible on dark panel)
    labelpad=10
)


# Leave space above the plotting panel for the title and subtitle.
fig.subplots_adjust(
    left=0.14,
    right=0.97,
    bottom=0.11,
    top=0.83
)


# EDIT 2026-10-29: title and subtitle centred over the plot, as in the R chart.
fig.text(
    0.555,
    0.965,
    "Predicted vs Actual — Test Set (Python)",
    ha="center",
    va="top",
    fontsize=18,
    fontfamily=SRW_FONT,
    fontweight="bold",  # EDIT 2026-10-29: bold, matching the R chart title
    color=SRW_SAND
)


# Two-line subtitle using the metrics calculated from pred_bic.
fig.text(
    0.555,
    0.915,
    (
        f"Test RMSE = ${plot_rmse:,.0f}  |  "
        f"Test MAPE = {plot_mape:.2f}%\n"
        "Visual spread reflects proportional error"
    ),
    ha="center",
    va="top",
    fontsize=13,
    fontfamily=SRW_BODY_FONT,  # EDIT 2026-10-29: subtitle in body font
    fontweight=400,
    color=SRW_SALMON
)
# Create the output folder if it does not already exist.
Path("images").mkdir(exist_ok=True)

# Save at the same 200-dpi resolution used for the R portfolio plots.
fig.savefig(
    "images/predicted_vs_actual_test_python.png",
    dpi=200,
    facecolor=field  # EDIT 2026-10-29: page-background colour, same as the R chart
)

plt.close(fig)

# Export final BIC test predictions for the R/Python house-by-house comparison.
pd.DataFrame({"pred_dollars": np.asarray(pred_bic)}).to_csv(
    "py_test_predictions.csv", index=False
)