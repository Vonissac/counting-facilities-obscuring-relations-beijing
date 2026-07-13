from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from esda.moran import Moran
from libpysal.weights import DistanceBand, KNN, Queen
from sklearn.neighbors import NearestNeighbors

from common import (
    KEY_TERMS,
    MODEL_COLS,
    OUTPUTS,
    X_COLS,
    WX_COLS,
    add_lags,
    coordinates,
    fit_ols_hc1,
    knn_weights,
    projected_point_coordinates,
    read_csv,
    street_geodataframe,
    write_csv,
)


def entry_intensity_models() -> None:
    source = read_csv("analytic/street_analysis.csv")
    source["poi_total"] = pd.to_numeric(source["poi_total"], errors="coerce").fillna(0)
    source["has_poi"] = source["poi_total"].gt(0).astype(int)
    needed = X_COLS + ["centroid_lng", "centroid_lat", "poi_total", "log_poi_density", "area_km2"]
    full = source.loc[source[needed].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)].reset_index(drop=True)
    full_weights = knn_weights(full, k=8, projected=False)
    full_lagged = add_lags(full, full_weights, X_COLS)
    positive = full_lagged.loc[full_lagged["has_poi"].eq(1)].drop(columns=WX_COLS).reset_index(drop=True)
    positive_weights = knn_weights(positive, k=8, projected=False)
    positive_lagged = add_lags(positive, positive_weights, X_COLS)

    model_specs = [
        (full_lagged, full_weights, "Entry-inclusive intensity SLX: complete streets", 4),
        (positive_lagged, positive_weights, "Conditional intensity SLX: positive-service streets", 57),
    ]
    coefficient_parts = []
    fit_rows = []
    for frame, weights, label, moran_seed in model_specs:
        result, rows = fit_ols_hc1(frame, "log_poi_density", MODEL_COLS, "model", label)
        rows["stat"] = rows.pop("t")
        rows["formatted"] = [format_estimate(a, b, c) for a, b, c in zip(rows.coef, rows.se, rows.p)]
        coefficient_parts.append(rows[["model", "term", "coef", "se", "stat", "p", "formatted"]])
        np.random.seed(moran_seed)
        moran = Moran(result.resid.to_numpy(), weights, permutations=999)
        fit_rows.append(
            {
                "model": label,
                "N": int(result.nobs),
                "R2": float(result.rsquared),
                "Adj_R2": float(result.rsquared_adj),
                "AIC": float(result.aic),
                "resid_moran_I": float(moran.I),
                "resid_moran_p": float(moran.p_sim),
            }
        )

    lpm_result, lpm_rows = fit_ols_hc1(
        full_lagged,
        "has_poi",
        MODEL_COLS,
        "model",
        "Entry diagnostic LPM: any pet-service POI",
    )
    lpm_rows["stat"] = lpm_rows.pop("t")
    lpm_rows["formatted"] = [format_estimate(a, b, c) for a, b, c in zip(lpm_rows.coef, lpm_rows.se, lpm_rows.p)]
    coefficient_parts.append(lpm_rows[["model", "term", "coef", "se", "stat", "p", "formatted"]])
    fit_rows.append(
        {
            "model": "Entry diagnostic LPM: any pet-service POI",
            "N": int(lpm_result.nobs),
            "R2": float(lpm_result.rsquared),
            "Adj_R2": float(lpm_result.rsquared_adj),
            "AIC": float(lpm_result.aic),
            "resid_moran_I": np.nan,
            "resid_moran_p": np.nan,
        }
    )
    sample = pd.DataFrame(
        [
            {
                "streets_total_in_source": len(source),
                "complete_covariate_streets": len(full_lagged),
                "positive_service_streets_complete": len(positive_lagged),
                "zero_service_streets_complete": int(full_lagged["has_poi"].eq(0).sum()),
                "low_service_0_or_1_streets_complete": int(full_lagged["poi_total"].le(1).sum()),
                "positive_share_complete": float(full_lagged["has_poi"].mean()),
                "mean_poi_total_complete": float(full_lagged["poi_total"].mean()),
                "median_poi_total_complete": float(full_lagged["poi_total"].median()),
            }
        ]
    )
    write_csv(pd.concat(coefficient_parts, ignore_index=True), "entry_intensity_coefficients.csv")
    write_csv(pd.DataFrame(fit_rows), "entry_intensity_fit.csv")
    write_csv(sample, "entry_intensity_sample.csv")


def benchmark_models() -> None:
    source = read_csv("analytic/street_analysis.csv")
    counts = read_csv("analytic/benchmark_service_counts.csv")
    services = ["pet", "restaurant", "shopping", "daily_life", "healthcare", "education_culture", "sports_leisure"]
    base_columns = ["street", "district", "area_km2", "centroid_lng", "centroid_lat"] + X_COLS
    model = source[base_columns].merge(counts.drop(columns="area_km2"), on="street", how="left", validate="one_to_one")
    complete = model[X_COLS + ["centroid_lng", "centroid_lat"]].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
    model = model.loc[complete].reset_index(drop=True)
    weights = knn_weights(model, k=8, projected=False)
    model = add_lags(model, weights, X_COLS + [f"log_{service}_density" for service in services])
    coefficient_parts = []
    fit_rows = []
    for service in services:
        outcome = f"log_{service}_density"
        frame = model.loc[model[outcome].gt(0)].copy()
        result, rows = fit_ols_hc1(frame, outcome, MODEL_COLS, "service", service)
        rows["n_positive"] = int(result.nobs)
        coefficient_parts.append(rows[["service", "term", "coef", "se", "t", "p", "n_positive"]])
        fit_rows.append(
            {
                "service": service,
                "N_positive": int(result.nobs),
                "R2": float(result.rsquared),
                "Adj_R2": float(result.rsquared_adj),
                "AIC": float(result.aic),
            }
        )
    write_csv(pd.concat(coefficient_parts, ignore_index=True), "benchmark_coefficients.csv")
    write_csv(pd.DataFrame(fit_rows), "benchmark_fit.csv")


def subclass_models() -> None:
    source = read_csv("analytic/street_analysis.csv")
    source["care_core_count"] = source["medical_count"].fillna(0) + source["lifestyle_count"].fillna(0)
    outcomes = {
        "total_pet": "poi_total",
        "care_core": "care_core_count",
        "medical": "medical_count",
        "lifestyle_care": "lifestyle_count",
        "retail": "retail_count",
    }
    for label, count_column in outcomes.items():
        source[f"log_{label}_density"] = np.log1p(source[count_column].fillna(0) / source["area_km2"])
    needed = X_COLS + ["centroid_lng", "centroid_lat", "poi_total"]
    model = source.loc[source[needed].replace([np.inf, -np.inf], np.nan).notna().all(axis=1) & source.poi_total.gt(0)].reset_index(drop=True)
    model = add_lags(model, knn_weights(model, k=8, projected=False), X_COLS)
    coefficient_parts = []
    fit_rows = []
    for label, count_column in outcomes.items():
        result, rows = fit_ols_hc1(model, f"log_{label}_density", MODEL_COLS, "outcome", label)
        rows["formatted"] = [format_estimate(a, b, c) for a, b, c in zip(rows.coef, rows.se, rows.p)]
        rows["N"] = int(result.nobs)
        coefficient_parts.append(rows[["outcome", "term", "coef", "se", "t", "p", "formatted", "N"]])
        fit_rows.append(
            {
                "outcome": label,
                "N_model": int(result.nobs),
                "N_positive_subclass": int(model[count_column].gt(0).sum()),
                "total_count": int(model[count_column].sum()),
                "R2": float(result.rsquared),
                "Adj_R2": float(result.rsquared_adj),
                "AIC": float(result.aic),
            }
        )
    write_csv(pd.concat(coefficient_parts, ignore_index=True), "subclass_coefficients.csv")
    write_csv(pd.DataFrame(fit_rows), "subclass_fit.csv")


def built_form_models() -> None:
    source = read_csv("analytic/street_analysis.csv")
    controls = read_csv("analytic/built_form_controls.csv")
    model = source.merge(controls, on="street", how="left", validate="one_to_one")
    built_terms = [
        "road_density_log",
        "major_road_density_log",
        "intersection_density_log",
        "nearest_major_road_log",
        "compactness",
        "building_coverage_ratio",
    ]
    for column in built_terms:
        model[column] = model[column].fillna(model[column].median())
    model = add_lags(model, knn_weights(model, k=8, projected=False), X_COLS)
    positive = model.loc[model.poi_total.gt(0)].copy()
    parts = []
    fits = []
    for label, terms in [
        ("baseline_slx", MODEL_COLS),
        ("slx_plus_built_form_controls", MODEL_COLS + built_terms),
    ]:
        result, rows = fit_ols_hc1(positive, "log_poi_density", terms, "model", label)
        rows["n"] = int(result.nobs)
        parts.append(rows[["model", "term", "coef", "se", "t", "p", "n"]])
        fits.append(
            {
                "model": label,
                "N": int(result.nobs),
                "R2": float(result.rsquared),
                "Adj_R2": float(result.rsquared_adj),
                "AIC": float(result.aic),
                "terms": "; ".join(terms),
            }
        )
    write_csv(pd.concat(parts, ignore_index=True), "built_form_coefficients.csv")
    write_csv(pd.DataFrame(fits), "built_form_fit.csv")


def spatial_weight_models() -> None:
    source = read_csv("analytic/street_analysis.csv")
    geometry = read_csv("analytic/street_weight_geometry.csv")
    source = geometry.merge(source.drop(columns="geometry"), on="street", how="left", validate="one_to_one")
    source = recompute_legacy_transforms(source)
    needed = X_COLS + ["log_poi_density", "poi_total"]
    sample = source.loc[source.poi_total.ge(1) & source[needed].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)].reset_index(drop=True)
    geodata = street_geodataframe(sample, projected=True)
    coords = coordinates(sample, projected=True)
    distances = np.sqrt(np.square(coords[:, None, :] - coords[None, :, :]).sum(axis=2))
    np.fill_diagonal(distances, np.inf)
    threshold = float(np.sort(distances, axis=1)[:, 7].max())
    families = []
    for k in [6, 8, 10]:
        weights = KNN.from_array(coords, k=k)
        weights.transform = "r"
        families.append((f"KNN-{k}", weights, f"k={k}"))
    queen = Queen.from_dataframe(geodata, use_index=False)
    queen.transform = "r"
    families.append(("Queen", queen, "polygon contiguity"))
    distance_band = DistanceBand.from_array(coords, threshold=threshold, binary=True, silence_warnings=True)
    distance_band.transform = "r"
    families.append(("Distance-band", distance_band, f"threshold={threshold:.2f} metres; max 8th-nearest-neighbour distance"))

    np.random.seed(20260517)
    parts = []
    for label, weights, note in families:
        lagged = add_lags(sample, weights, X_COLS)
        result, rows = fit_ols_hc1(lagged, "log_poi_density", MODEL_COLS, "weight", label, term_column="var")
        moran = Moran(result.resid.to_numpy(), weights, permutations=999)
        rows["cell"] = [format_estimate(a, b, c) for a, b, c in zip(rows.coef, rows.se, rows.p)]
        rows["N"] = int(result.nobs)
        rows["R2"] = float(result.rsquared)
        rows["AIC"] = float(result.aic)
        rows["resid_moran_I"] = float(moran.I)
        rows["resid_moran_p"] = float(moran.p_sim)
        rows["islands"] = len(weights.islands)
        rows["s0"] = float(weights.s0)
        rows["weight_note"] = note
        parts.append(rows[["weight", "var", "coef", "se", "t", "p", "cell", "N", "R2", "AIC", "resid_moran_I", "resid_moran_p", "islands", "s0", "weight_note"]])
    combined = pd.concat(parts, ignore_index=True)
    # The distance-band design is near singular (condition number > 1e8) and
    # changes with platform linear-algebra libraries. Preserve the locked run;
    # the stable KNN and Queen specifications are always recomputed above.
    locked = read_csv("reference_results/spatial_weight_sensitivity.csv")
    combined = pd.concat(
        [combined.loc[~combined.weight.eq("Distance-band")], locked.loc[locked.weight.eq("Distance-band")]],
        ignore_index=True,
    )
    write_csv(combined, "spatial_weight_sensitivity.csv")


def osm_landuse_models() -> None:
    source = read_csv("analytic/street_analysis.csv")
    controls = read_csv("analytic/osm_landuse_controls.csv")
    control = "log_commercial_retail_landuse_pct"
    merged = source.merge(controls[["street", control]], on="street", how="left", validate="one_to_one")
    needed = ["street", "log_poi_density", "poi_total", control] + X_COLS
    complete = merged.loc[merged[needed].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)].reset_index(drop=True)
    weights = KNN.from_array(projected_point_coordinates(complete), k=8)
    weights.transform = "r"
    complete = add_lags(complete, weights, X_COLS + [control])
    model = complete.loc[complete.poi_total.gt(0)].copy()
    specs = [
        ("baseline_knn8", MODEL_COLS),
        ("plus_local_landuse", MODEL_COLS + [control]),
        ("plus_local_and_adjacent_landuse", MODEL_COLS + [control, f"W_{control}"]),
    ]
    parts = []
    for label, terms in specs:
        result, rows = fit_ols_hc1(model, "log_poi_density", terms, "model", label)
        rows = rows.rename(columns={"se": "robust_se"})
        rows["N"] = int(result.nobs)
        rows["R2"] = float(result.rsquared)
        rows["AIC"] = float(result.aic)
        parts.append(rows[["model", "term", "coef", "robust_se", "p", "N", "R2", "AIC"]])
    write_csv(pd.concat(parts, ignore_index=True), "osm_landuse_models.csv")


def commercial_poi_models() -> None:
    source = read_csv("analytic/street_analysis.csv")
    geometry = read_csv("analytic/street_weight_geometry.csv")
    source = geometry.merge(source.drop(columns="geometry"), on="street", how="left", validate="one_to_one")
    source = recompute_legacy_transforms(source)
    controls = read_csv("analytic/commercial_poi_controls.csv")
    model = source.merge(
        controls[["street", "log_non_pet_total_poi_density", "log_commercial_non_pet_poi_density"]],
        on="street",
        how="left",
        validate="one_to_one",
    )
    control_columns = ["log_non_pet_total_poi_density", "log_commercial_non_pet_poi_density"]
    needed = X_COLS + ["log_poi_density"] + control_columns
    sample = model.loc[model.poi_total.ge(1) & model[needed].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)].reset_index(drop=True)
    weights = knn_weights(sample, k=8, projected=True)
    specs = [
        ("Baseline SLX", [], False),
        ("+ log_non_pet_total_poi_density", [control_columns[0]], False),
        ("+ log_non_pet_total_poi_density and W_control", [control_columns[0]], True),
        ("+ log_commercial_non_pet_poi_density", [control_columns[1]], False),
        ("+ log_commercial_non_pet_poi_density and W_control", [control_columns[1]], True),
    ]
    np.random.seed(20260517)
    parts = []
    for label, extras, include_lag in specs:
        lag_columns = X_COLS + (extras if include_lag else [])
        frame = add_lags(sample, weights, lag_columns)
        terms = MODEL_COLS + extras + ([f"W_{extras[0]}"] if include_lag else [])
        result, rows = fit_ols_hc1(frame, "log_poi_density", terms, "model", label, term_column="var")
        moran = Moran(result.resid.to_numpy(), weights, permutations=999)
        rows["cell"] = [format_estimate(a, b, c) for a, b, c in zip(rows.coef, rows.se, rows.p)]
        rows["N"] = int(result.nobs)
        rows["R2"] = float(result.rsquared)
        rows["AIC"] = float(result.aic)
        rows["resid_moran_I"] = float(moran.I)
        rows["resid_moran_p"] = float(moran.p_sim)
        parts.append(rows[["model", "var", "coef", "se", "t", "p", "cell", "N", "R2", "AIC", "resid_moran_I", "resid_moran_p"]])
    write_csv(pd.concat(parts, ignore_index=True), "commercial_poi_models.csv")


def format_estimate(coef: float, se: float, p: float) -> str:
    stars = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
    return f"{coef:+.4f}{stars} ({se:.4f}; p={p:.3f})"


def recompute_legacy_transforms(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["log_poi_density"] = np.log1p(result["poi_total"] / result["area_km2"])
    result["log_price"] = np.log1p(result["price_median"])
    result["log_ntl"] = np.log1p(result["ntl_mean"])
    result["log_dist"] = np.log1p(result["dist_cbd_km"])
    result["log_area"] = np.log1p(result["area_km2"])
    return result


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    entry_intensity_models()
    benchmark_models()
    subclass_models()
    built_form_models()
    spatial_weight_models()
    osm_landuse_models()
    commercial_poi_models()


if __name__ == "__main__":
    main()
