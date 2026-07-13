from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import statsmodels.api as sm
from libpysal.weights import KNN
from shapely import wkt


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

X_COLS = [
    "log_price",
    "log_ntl",
    "pct_15_59",
    "pct_uni",
    "household_size",
    "log_dist",
    "log_area",
]
WX_COLS = [f"W_{column}" for column in X_COLS]
MODEL_COLS = X_COLS + WX_COLS
KEY_TERMS = ["W_log_price", "W_pct_15_59", "W_pct_uni"]


def read_csv(relative_path: str) -> pd.DataFrame:
    return pd.read_csv(DATA / relative_path, encoding="utf-8-sig")


def write_csv(frame: pd.DataFrame, filename: str) -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUTS / filename, index=False)


def street_geodataframe(frame: pd.DataFrame, projected: bool = False) -> gpd.GeoDataFrame:
    geometry = frame["geometry"].map(wkt.loads)
    geodata = gpd.GeoDataFrame(frame.copy(), geometry=geometry, crs="EPSG:4326")
    return geodata.to_crs("EPSG:32650") if projected else geodata


def coordinates(frame: pd.DataFrame, projected: bool = False) -> np.ndarray:
    if projected:
        geodata = street_geodataframe(frame, projected=True)
        centroids = geodata.geometry.centroid
        return np.column_stack([centroids.x.to_numpy(), centroids.y.to_numpy()])
    return frame[["centroid_lng", "centroid_lat"]].astype(float).to_numpy()


def projected_point_coordinates(frame: pd.DataFrame) -> np.ndarray:
    points = gpd.GeoDataFrame(
        frame.copy(),
        geometry=gpd.points_from_xy(frame["centroid_lng"], frame["centroid_lat"]),
        crs="EPSG:4326",
    ).to_crs("EPSG:32650")
    return np.column_stack([points.geometry.x.to_numpy(), points.geometry.y.to_numpy()])


def knn_weights(frame: pd.DataFrame, k: int = 8, projected: bool = False) -> KNN:
    weights = KNN.from_array(coordinates(frame, projected=projected), k=k)
    weights.transform = "r"
    return weights


def add_lags(frame: pd.DataFrame, weights, columns: list[str]) -> pd.DataFrame:
    result = frame.copy()
    lagged = np.asarray(weights.sparse @ result[columns].astype(float).to_numpy())
    for index, column in enumerate(columns):
        result[f"W_{column}"] = lagged[:, index]
    return result


def fit_ols_hc1(
    frame: pd.DataFrame,
    outcome: str,
    terms: list[str],
    family_column: str,
    family_value: str,
    term_column: str = "term",
) -> tuple[object, pd.DataFrame]:
    model_frame = frame[[outcome] + terms].replace([np.inf, -np.inf], np.nan).dropna()
    design = sm.add_constant(model_frame[terms].astype(float))
    result = sm.OLS(model_frame[outcome].astype(float), design).fit(cov_type="HC1")
    rows = []
    for term in result.params.index:
        rows.append(
            {
                family_column: family_value,
                term_column: term,
                "coef": float(result.params[term]),
                "se": float(result.bse[term]),
                "t": float(result.tvalues[term]),
                "p": float(result.pvalues[term]),
            }
        )
    return result, pd.DataFrame(rows)
