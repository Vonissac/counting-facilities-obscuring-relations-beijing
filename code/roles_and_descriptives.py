from __future__ import annotations

import numpy as np
import pandas as pd
from libpysal.weights import KNN, Queen
from sklearn.neighbors import NearestNeighbors

from common import MODEL_COLS, X_COLS, add_lags, coordinates, fit_ols_hc1, read_csv, street_geodataframe, write_csv


ROLE_ORDER = [
    "local host",
    "care cluster",
    "adjacent beneficiary",
    "balanced or moderate",
    "low-care position",
]
ROLE_LABELS = {
    "local host / lower-neighbour context": "local host",
    "high-local / high-neighbour cluster": "care cluster",
    "lower-local / higher-neighbour access": "adjacent beneficiary",
    "balanced or moderate mismatch": "balanced or moderate",
    "low-local / low-access": "low-care position",
}


def classify(row: pd.Series) -> str:
    local_high = row["local_service_rank"] >= 0.75
    local_low_or_mid = row["local_service_rank"] <= 0.50
    local_low = row["local_service_rank"] <= 0.25
    neighbour_high = row["adjacent_service_rank"] >= 0.75
    neighbour_low = row["adjacent_service_rank"] <= 0.50
    access_high = row["access_rank"] >= 0.75
    access_low = row["access_rank"] <= 0.25
    if local_high and neighbour_high:
        return "care cluster"
    if local_high and neighbour_low:
        return "local host"
    if local_low_or_mid and (neighbour_high or access_high):
        return "adjacent beneficiary"
    if local_low and neighbour_low and access_low:
        return "low-care position"
    return "balanced or moderate"


def role_summary() -> None:
    roles = read_csv("analytic/street_roles.csv")
    roles["position"] = roles["exposure_profile"].map(ROLE_LABELS)
    summary = (
        roles.groupby("position", observed=True)
        .agg(
            n=("street", "size"),
            local_count_mean=("poi_total", "mean"),
            local_count_median=("poi_total", "median"),
            surrounding_density_mean=("knn8_adjacent_poi_density", "mean"),
            nearest_service_km_median=("nearest_pet_service_km", "median"),
            mismatch_mean=("containment_mismatch", "mean"),
        )
        .reindex(ROLE_ORDER)
        .reset_index()
    )
    summary["percent"] = 100 * summary["n"] / len(roles)
    write_csv(summary, "role_summary.csv")


def role_sensitivity() -> None:
    source = read_csv("analytic/street_analysis.csv")
    role_input = read_csv("analytic/street_roles.csv")[["street", "access_rank"]]
    geodata = street_geodataframe(source, projected=True)
    coords = coordinates(source, projected=True)
    roles = geodata[["street", "poi_density", "geometry"]].merge(role_input, on="street", how="left", validate="one_to_one")
    roles["local_service_rank"] = roles["poi_density"].rank(method="average", pct=True)
    families = {
        "KNN-6": KNN.from_array(coords, k=6),
        "KNN-8": KNN.from_array(coords, k=8),
        "KNN-10": KNN.from_array(coords, k=10),
        "Queen": Queen.from_dataframe(roles, use_index=False),
    }
    rows = []
    for label, weights in families.items():
        weights.transform = "r"
        roles["adjacent_service_rank"] = pd.Series(
            np.asarray(weights.sparse @ roles[["poi_density"]].to_numpy()).ravel(),
            index=roles.index,
        ).rank(method="average", pct=True)
        roles[f"profile_{label}"] = roles.apply(classify, axis=1)
        counts = roles[f"profile_{label}"].value_counts()
        rows.append(
            {
                "weight": label,
                "qualified_or_changed_streets": int(roles[f"profile_{label}"].isin(["local host", "adjacent beneficiary", "low-care position"]).sum()),
                "local_host": int(counts.get("local host", 0)),
                "care_cluster": int(counts.get("care cluster", 0)),
                "adjacent_beneficiary": int(counts.get("adjacent beneficiary", 0)),
                "balanced_or_moderate": int(counts.get("balanced or moderate", 0)),
                "low_care_position": int(counts.get("low-care position", 0)),
            }
        )
    result = pd.DataFrame(rows)
    baseline = roles["profile_KNN-8"]
    for label in families:
        result.loc[result.weight.eq(label), "agreement_with_knn8"] = roles[f"profile_{label}"].eq(baseline).mean()
    write_csv(result, "role_sensitivity.csv")


def radius_diagnostics() -> None:
    source = read_csv("analytic/street_analysis.csv")
    geodata = street_geodataframe(source, projected=True)
    coords = coordinates(source, projected=True)
    nearest = NearestNeighbors(n_neighbors=9, metric="euclidean").fit(coords)
    distances, _ = nearest.kneighbors(coords)
    geodata["knn8_radius_km"] = distances[:, 8] / 1000
    overall = geodata["knn8_radius_km"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).rename("value").reset_index()
    write_csv(overall, "knn8_radius.csv")

    needed = ["log_poi_density", "poi_total", "dist_cbd_km"] + X_COLS
    complete = geodata.loc[geodata[needed].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)].copy()
    complete_coords = np.column_stack([complete.geometry.centroid.x.to_numpy(), complete.geometry.centroid.y.to_numpy()])
    model_nearest = NearestNeighbors(n_neighbors=9, metric="euclidean").fit(complete_coords)
    model_distances, _ = model_nearest.kneighbors(complete_coords)
    complete["knn8_radius_km"] = model_distances[:, 8] / 1000
    weights = KNN.from_array(complete_coords, k=8)
    weights.transform = "r"
    complete = add_lags(complete, weights, X_COLS)
    model = complete.loc[complete.poi_total.gt(0)].copy()
    logged_radius = np.log1p(model["knn8_radius_km"])
    model["radius_z"] = (logged_radius - logged_radius.mean()) / logged_radius.std(ddof=0)
    key_terms = ["W_log_price", "W_pct_15_59", "W_pct_uni"]
    for term in key_terms:
        model[f"{term}_x_radius"] = model[term] * model["radius_z"]
    specs = [
        ("baseline_knn8", MODEL_COLS),
        ("radius_interaction", MODEL_COLS + ["radius_z"] + [f"{term}_x_radius" for term in key_terms]),
    ]
    parts = []
    for label, terms in specs:
        result, rows = fit_ols_hc1(model, "log_poi_density", terms, "model", label)
        rows = rows.rename(columns={"se": "robust_se"})
        rows["N"] = int(result.nobs)
        rows["R2"] = float(result.rsquared)
        rows["AIC"] = float(result.aic)
        parts.append(rows[["model", "term", "coef", "robust_se", "p", "N", "R2", "AIC"]])
    write_csv(pd.concat(parts, ignore_index=True), "radius_interaction_models.csv")


def main() -> None:
    role_summary()
    role_sensitivity()
    radius_diagnostics()


if __name__ == "__main__":
    main()
