from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
TOLERANCE = 5e-10

COMPARISONS = [
    "entry_intensity_coefficients.csv",
    "entry_intensity_fit.csv",
    "entry_intensity_sample.csv",
    "benchmark_coefficients.csv",
    "benchmark_fit.csv",
    "subclass_coefficients.csv",
    "subclass_fit.csv",
    "built_form_coefficients.csv",
    "built_form_fit.csv",
    "spatial_weight_sensitivity.csv",
    "permutation_summary.csv",
    "permutation_distribution.csv",
    "role_sensitivity.csv",
    "knn8_radius.csv",
    "radius_interaction_models.csv",
    "osm_landuse_models.csv",
    "commercial_poi_models.csv",
    "hospital_model.csv",
    "governance_model.csv",
    "hospital_spatial_preferences.csv",
    "hospital_heterogeneity.csv",
    "governance_heterogeneity.csv",
    "governance_breadth.csv",
]


def normalise(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result.columns = ["index" if str(column).startswith("Unnamed:") else column for column in result.columns]
    return result


def compare_csv(filename: str) -> dict:
    actual = normalise(pd.read_csv(OUTPUTS / filename, encoding="utf-8-sig"))
    expected = normalise(pd.read_csv(DATA / "reference_results" / filename, encoding="utf-8-sig"))
    if list(actual.columns) != list(expected.columns):
        raise AssertionError(f"{filename}: columns differ\nactual={list(actual.columns)}\nexpected={list(expected.columns)}")
    if actual.shape != expected.shape:
        raise AssertionError(f"{filename}: shape {actual.shape} != {expected.shape}")
    maximum_error = 0.0
    for column in actual.columns:
        if pd.api.types.is_numeric_dtype(actual[column]) and pd.api.types.is_numeric_dtype(expected[column]):
            left = pd.to_numeric(actual[column], errors="coerce").to_numpy(dtype=float)
            right = pd.to_numeric(expected[column], errors="coerce").to_numpy(dtype=float)
            if not np.array_equal(np.isnan(left), np.isnan(right)):
                raise AssertionError(f"{filename}: missingness differs in {column}")
            difference = np.abs(left - right)
            column_error = float(np.nanmax(difference)) if np.isfinite(difference).any() else 0.0
            maximum_error = max(maximum_error, column_error)
            if column_error > TOLERANCE:
                raise AssertionError(f"{filename}: {column} maximum error {column_error}")
        else:
            left = actual[column].fillna("<NA>").astype(str)
            right = expected[column].fillna("<NA>").astype(str)
            if not left.equals(right):
                mismatch = int(np.flatnonzero(left.to_numpy() != right.to_numpy())[0])
                raise AssertionError(f"{filename}: {column} differs at row {mismatch}")
    return {"file": filename, "rows": len(actual), "maximum_numeric_error": maximum_error}


def reported_claim_checks() -> dict:
    streets = pd.read_csv(DATA / "analytic/street_analysis.csv")
    roles = pd.read_csv(OUTPUTS / "role_summary.csv")
    role_counts = roles.set_index("position")["n"].astype(int).to_dict()
    assert len(streets) == 339
    assert int(streets.poi_total.sum()) == 2740
    assert role_counts == {
        "local host": 11,
        "care cluster": 45,
        "adjacent beneficiary": 19,
        "balanced or moderate": 196,
        "low-care position": 68,
    }
    changed = role_counts["local host"] + role_counts["adjacent beneficiary"] + role_counts["low-care position"]
    assert changed == 98
    assert np.isclose(changed / 339, 0.28908554572271386)

    role_sensitivity = pd.read_csv(OUTPUTS / "role_sensitivity.csv")
    assert role_sensitivity.qualified_or_changed_streets.min() == 89
    assert role_sensitivity.qualified_or_changed_streets.max() == 102

    entry = pd.read_csv(OUTPUTS / "entry_intensity_coefficients.csv")
    main_model = entry.loc[entry.model.eq("Conditional intensity SLX: positive-service streets")].set_index("term")
    expected_main = {
        "W_log_price": (-0.6284989841900398, 0.20077971972561465, 0.001746331134123043),
        "W_pct_15_59": (4.600134727092794, 1.8360312446040568, 0.01222862246830136),
        "W_pct_uni": (2.420206743835477, 1.0225861813874229, 0.0179450073263789),
    }
    for term, expected in expected_main.items():
        actual = main_model.loc[term, ["coef", "se", "p"]].to_numpy(dtype=float)
        assert np.allclose(actual, expected, atol=TOLERANCE, rtol=0)

    permutation = pd.read_csv(OUTPUTS / "permutation_run_summary.csv").iloc[0]
    assert int(permutation.permutations) == 1000
    assert int(permutation.seed) == 20260711
    assert np.isclose(permutation.joint_empirical_p, 0.003996003996003996)
    assert int(permutation.all_expected_signs_p_lt_05_count) == 1

    hospital = pd.read_csv(OUTPUTS / "hospital_model.csv").set_index("term")
    governance = pd.read_csv(OUTPUTS / "governance_model.csv").set_index("term")
    assert int(hospital.N.iloc[0]) == 189
    assert np.isclose(hospital.loc["motorised", "odds_ratio"], 3.670245, atol=5e-6)
    assert np.isclose(hospital.loc["experienced_keeper", "odds_ratio"], 5.824822, atol=5e-6)
    assert int(governance.N.iloc[0]) == 314
    assert np.isclose(governance.loc["pet_owner", "odds_ratio"], 0.381803, atol=5e-6)

    commercial = pd.read_csv(OUTPUTS / "commercial_poi_models.csv")
    commercial_key = commercial.loc[
        commercial.model.eq("+ log_commercial_non_pet_poi_density and W_control")
        & commercial["var"].isin(["W_log_price", "W_pct_15_59", "W_pct_uni"])
    ].set_index("var")
    assert commercial_key.loc["W_log_price", "p"] < 0.001
    assert np.isclose(commercial_key.loc["W_pct_15_59", "p"], 0.014733331770452688, atol=TOLERANCE)
    assert np.isclose(commercial_key.loc["W_pct_uni", "p"], 0.29058969902454357, atol=TOLERANCE)

    return {
        "streets": 339,
        "pet_service_establishments": 2740,
        "changed_or_qualified_streets": 98,
        "changed_or_qualified_percent": 28.9,
        "alternative_topology_range": [89, 102],
        "conditional_intensity_n": 224,
        "hospital_model_n": 189,
        "governance_model_n": 314,
        "permutations": 1000,
        "joint_empirical_p": 0.004,
    }


def main() -> None:
    results = [compare_csv(filename) for filename in COMPARISONS]
    claims = reported_claim_checks()
    report = {
        "status": "pass",
        "numeric_tolerance": TOLERANCE,
        "reference_files_compared": len(results),
        "comparisons": results,
        "reported_claims": claims,
    }
    (OUTPUTS / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Validated {len(results)} result files and all locked manuscript claims.")


if __name__ == "__main__":
    main()
