from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from common import KEY_TERMS, MODEL_COLS, X_COLS, add_lags, knn_weights, read_csv, write_csv


EXPECTED_SIGNS = {"W_log_price": -1, "W_pct_15_59": 1, "W_pct_uni": 1}
N_PERMUTATIONS = 1000
SEED = 20260711


def fit(frame: pd.DataFrame):
    result = sm.OLS(
        frame["log_poi_density"].astype(float),
        sm.add_constant(frame[MODEL_COLS].astype(float)),
    ).fit(cov_type="HC1")
    rows = pd.DataFrame(
        [
            {
                "term": term,
                "coef": float(result.params[term]),
                "se": float(result.bse[term]),
                "t": float(result.tvalues[term]),
                "p": float(result.pvalues[term]),
            }
            for term in KEY_TERMS
        ]
    )
    return result, rows


def main() -> None:
    source = read_csv("analytic/street_analysis.csv")
    needed = ["street", "centroid_lng", "centroid_lat", "poi_total", "log_poi_density"] + X_COLS
    complete = source[needed].replace([np.inf, -np.inf], np.nan).dropna()
    sample = complete.loc[complete.poi_total.gt(0)].reset_index(drop=True)
    weights = knn_weights(sample, k=8, projected=False)
    local_values = sample[X_COLS].astype(float).to_numpy()
    true_frame = add_lags(sample, weights, X_COLS)
    true_result, true_terms = fit(true_frame)

    rng = np.random.default_rng(SEED)
    permutation_rows = []
    for iteration in range(1, N_PERMUTATIONS + 1):
        permuted = sample.copy()
        lagged = np.asarray(weights.sparse @ local_values[rng.permutation(len(sample)), :])
        for index, column in enumerate(X_COLS):
            permuted[f"W_{column}"] = lagged[:, index]
        result, terms = fit(permuted)
        row = {
            "iteration": iteration,
            "joint_wald_like": float(np.square(terms.t).sum()),
            "all_expected_signs": all(np.sign(terms.loc[terms.term.eq(term), "coef"].iloc[0]) == sign for term, sign in EXPECTED_SIGNS.items()),
            "all_expected_signs_p_lt_05": all(
                np.sign(terms.loc[terms.term.eq(term), "coef"].iloc[0]) == sign
                and terms.loc[terms.term.eq(term), "p"].iloc[0] < 0.05
                for term, sign in EXPECTED_SIGNS.items()
            ),
            "r2": float(result.rsquared),
        }
        for _, term_row in terms.iterrows():
            term = term_row.term
            row[f"{term}_coef"] = float(term_row.coef)
            row[f"{term}_t"] = float(term_row.t)
            row[f"{term}_p"] = float(term_row.p)
        permutation_rows.append(row)
    permutations = pd.DataFrame(permutation_rows)

    summary_rows = []
    for _, row in true_terms.iterrows():
        term = row.term
        permuted_coefficients = permutations[f"{term}_coef"]
        summary_rows.append(
            {
                "term": term,
                "expected_sign": EXPECTED_SIGNS[term],
                "true_coef": row.coef,
                "true_se": row.se,
                "true_t": row.t,
                "true_p_hc1": row.p,
                "permutation_abs_coef_empirical_p": (1 + int(permuted_coefficients.abs().ge(abs(row.coef)).sum())) / (N_PERMUTATIONS + 1),
                "permutation_expected_sign_rate": float(np.sign(permuted_coefficients).eq(EXPECTED_SIGNS[term]).mean()),
                "permutation_coef_q025": permuted_coefficients.quantile(0.025),
                "permutation_coef_median": permuted_coefficients.median(),
                "permutation_coef_q975": permuted_coefficients.quantile(0.975),
            }
        )
    summary = pd.DataFrame(summary_rows)
    true_joint = float(np.square(true_terms.t).sum())
    run_summary = pd.DataFrame(
        [
            {
                "permutations": N_PERMUTATIONS,
                "seed": SEED,
                "joint_empirical_p": (1 + int(permutations.joint_wald_like.ge(true_joint).sum())) / (N_PERMUTATIONS + 1),
                "all_expected_signs_count": int(permutations.all_expected_signs.sum()),
                "all_expected_signs_p_lt_05_count": int(permutations.all_expected_signs_p_lt_05.sum()),
            }
        ]
    )
    write_csv(permutations, "permutation_distribution.csv")
    write_csv(summary, "permutation_summary.csv")
    write_csv(run_summary, "permutation_run_summary.csv")


if __name__ == "__main__":
    main()
