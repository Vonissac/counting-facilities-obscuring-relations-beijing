from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import fisher_exact, mannwhitneyu

from common import read_csv, write_csv


def fit_logit(frame: pd.DataFrame, outcome: str, predictors: list[str], label: str) -> pd.DataFrame:
    model_frame = frame[[outcome] + predictors].dropna()
    design = sm.add_constant(model_frame[predictors].astype(float))
    result = sm.GLM(
        model_frame[outcome].astype(float),
        design,
        family=sm.families.Binomial(),
    ).fit(cov_type="HC1")
    intervals = result.conf_int()
    return pd.DataFrame(
        [
            {
                "model": label,
                "term": term,
                "coef": result.params[term],
                "robust_se": result.bse[term],
                "p": result.pvalues[term],
                "odds_ratio": np.exp(result.params[term]),
                "or_ci_low": np.exp(intervals.loc[term, 0]),
                "or_ci_high": np.exp(intervals.loc[term, 1]),
                "N": len(model_frame),
                "outcome_positive": int(model_frame[outcome].sum()),
                "outcome_negative": int((1 - model_frame[outcome]).sum()),
            }
            for term in result.params.index
        ]
    )


def multivariable_models(hospital: pd.DataFrame, governance: pd.DataFrame) -> None:
    hospital_predictors = [
        "motorised",
        "experienced_keeper",
        "specialist_or_urgent",
        "insured",
        "age_36_plus",
    ]
    hospital_model = fit_logit(
        hospital,
        "choose_better_farther",
        hospital_predictors,
        "better_or_farther_hospital",
    )
    governance_predictors = [
        "pet_owner",
        "female",
        "age_41_plus",
        "bachelor_plus",
        "income_9001_plus",
        "community_7_plus",
    ]
    governance_model = fit_logit(
        governance,
        "management_enforcement",
        governance_predictors,
        "management_enforcement_priority",
    )
    write_csv(hospital_model, "hospital_model.csv")
    write_csv(governance_model, "governance_model.csv")


def hospital_preferences(hospital: pd.DataFrame) -> None:
    item_order = [
        "parking",
        "public_transport",
        "main_road",
        "residential_context",
        "service_ecology",
        "park_or_green",
        "quiet_neighbourhood",
        "street_visibility",
        "neighbourhood_safety_quality",
    ]
    question_labels = {
        "parking": "医院是否拥有充足、方便的停车位是我选择的重要考量",
        "public_transport": "医院靠近公交站或地铁站对我来说很重要",
        "main_road": "医院临近城市主干道，易于到达，对我很有吸引力",
        "residential_context": "我倾向于选择位于大型住宅区内部或周边的宠物医院",
        "service_ecology": "我希望宠物医院附近有宠物用品店，方便一站式消费",
        "park_or_green": "我认为宠物医院靠近公园或绿地会更好，方便就诊前后遛宠",
        "quiet_neighbourhood": "我更喜欢位于安静街区、远离商业喧嚣的宠物医院",
        "street_visibility": "医院在城市中的可见性（如清晰的沿街标识）会影响我的选择",
        "neighbourhood_safety_quality": "医院所在社区的整体安全感和环境品质是我关心的因素",
    }
    rows = []
    for item in item_order:
        score = pd.to_numeric(hospital[f"{item}_score"], errors="coerce")
        rows.append(
            {
                "item": item,
                "question": question_labels[item],
                "N": int(score.notna().sum()),
                "mean": score.mean(),
                "median": score.median(),
                "agree_or_strongly_agree_n": int(score.ge(4).sum()),
                "agree_or_strongly_agree_pct": 100 * score.ge(4).mean(),
            }
        )
    write_csv(pd.DataFrame(rows).sort_values("agree_or_strongly_agree_pct", ascending=False), "hospital_spatial_preferences.csv")


def bh_adjust(values: pd.Series) -> pd.Series:
    p_values = values.astype(float).to_numpy()
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 1.0
    for rank_index in range(len(p_values) - 1, -1, -1):
        original_index = order[rank_index]
        rank = rank_index + 1
        running = min(running, p_values[original_index] * len(p_values) / rank)
        adjusted[original_index] = min(1.0, running)
    return pd.Series(adjusted, index=values.index)


def binary_comparison(
    frame: pd.DataFrame,
    outcome: str,
    group: str,
    analysis: str,
    outcome_label: str,
    group_label: str,
) -> dict:
    data = frame[[outcome, group]].dropna().astype(bool)
    a = int((data[group] & data[outcome]).sum())
    b = int((data[group] & ~data[outcome]).sum())
    c = int((~data[group] & data[outcome]).sum())
    d = int((~data[group] & ~data[outcome]).sum())
    odds_ratio, p_value = fisher_exact([[a, b], [c, d]], alternative="two-sided")
    group_n, reference_n = a + b, c + d
    group_rate = a / group_n
    reference_rate = c / reference_n
    return {
        "analysis": analysis,
        "outcome": outcome_label,
        "group": group_label,
        "group_positive_n": a,
        "group_n": group_n,
        "group_rate": group_rate,
        "reference_positive_n": c,
        "reference_n": reference_n,
        "reference_rate": reference_rate,
        "risk_difference": group_rate - reference_rate,
        "odds_ratio": float(odds_ratio),
        "fisher_p": float(p_value),
    }


def cliffs_delta(first: pd.Series, second: pd.Series) -> float:
    x = first.dropna().to_numpy()
    y = second.dropna().to_numpy()
    greater = sum((value > y).sum() for value in x)
    lower = sum((value < y).sum() for value in x)
    return float((greater - lower) / (len(x) * len(y)))


def score_comparison(frame: pd.DataFrame, score: str, group: str, label: str) -> dict:
    data = frame[[score, group]].dropna()
    first = data.loc[data[group].astype(bool), score].astype(float)
    second = data.loc[~data[group].astype(bool), score].astype(float)
    statistic, p_value = mannwhitneyu(first, second, alternative="two-sided")
    return {
        "analysis": label,
        "score": score,
        "group_n": len(first),
        "group_mean": first.mean(),
        "group_median": first.median(),
        "reference_n": len(second),
        "reference_mean": second.mean(),
        "reference_median": second.median(),
        "mann_whitney_u": float(statistic),
        "p": float(p_value),
        "cliffs_delta": cliffs_delta(first, second),
    }


def heterogeneity_models(hospital: pd.DataFrame, governance: pd.DataFrame) -> None:
    hospital_rows = []
    predictors = [
        ("motorised", "private car or ride-hailing"),
        ("specialist_or_urgent", "specialist or urgent care experience"),
        ("insured", "pet medical insurance purchased"),
        ("experienced_keeper", "four or more years of pet keeping"),
        ("age_36_plus", "age 36 or older"),
    ]
    for predictor, label in predictors:
        hospital_rows.append(binary_comparison(hospital, "choose_better_farther", predictor, "decisive hospital choice", "choose better/farther rather than nearer hospital", label))
        hospital_rows.append(binary_comparison(hospital, "willing_farther_specialist", predictor, "specialist-care willingness", "agree to travel farther for better specialist care", label))
    hospital_results = pd.DataFrame(hospital_rows)
    hospital_results["fdr_p"] = bh_adjust(hospital_results.fisher_p)
    write_csv(hospital_results, "hospital_heterogeneity.csv")

    urgent = ["new_dedicated_space", "adapt_existing_space", "time_sharing_rules", "management_enforcement", "publicity_certification"]
    policies = ["designated_commercial_access", "pet_transit_time_or_carriage", "street_water_and_waste_facilities", "registration_fee_for_facilities", "community_pet_activity_corner", "community_conflict_mediation"]
    governance["urgent_measure_count"] = governance[[f"urgent_{item}" for item in urgent]].sum(axis=1)
    governance["positive_policy_evaluation_count"] = governance[[f"positive_{item}" for item in policies]].sum(axis=1)
    governance_rows = []
    for item in urgent:
        governance_rows.append(binary_comparison(governance, f"urgent_{item}", "pet_owner", "urgent governance measure", item, "pet owner versus non-owner"))
    for item in policies:
        governance_rows.append(binary_comparison(governance, f"positive_{item}", "pet_owner", "positive policy-implementation evaluation", item, "pet owner versus non-owner"))
    governance_results = pd.DataFrame(governance_rows)
    governance_results["fdr_p"] = bh_adjust(governance_results.fisher_p)
    write_csv(governance_results, "governance_heterogeneity.csv")

    breadth_rows = []
    for group, label in [
        ("pet_owner", "pet owner versus non-owner"),
        ("income_9001_plus", "monthly income above CNY 9,000 versus lower"),
        ("community_7_plus", "seven or more years in community versus shorter"),
    ]:
        breadth_rows.append(score_comparison(governance, "urgent_measure_count", group, label))
        breadth_rows.append(score_comparison(governance, "positive_policy_evaluation_count", group, label))
    breadth = pd.DataFrame(breadth_rows)
    breadth["fdr_p"] = bh_adjust(breadth.p)
    write_csv(breadth, "governance_breadth.csv")


def main() -> None:
    hospital = read_csv("analytic/survey_hospital.csv")
    governance = read_csv("analytic/survey_governance.csv")
    multivariable_models(hospital, governance)
    hospital_preferences(hospital)
    heterogeneity_models(hospital, governance)


if __name__ == "__main__":
    main()
