"""Reproduce the NLSY97 career-entry analysis from the supplied notebook.
Run from the repository root: python src/analysis.py
Inputs: data/nlsy97_career_data.csv and data/nlsy97_career_data.cdb.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

RANDOM_STATE = 42
CONTROL_COLS = ["female", "race", "entry_age", "asvab_pct", "mother_education", "father_education", "start_year"]


def load_data(data_dir):
    """Read the original CSV and parse the NLSY codebook."""
    data_dir = Path(data_dir)
    raw = pd.read_csv(data_dir / "nlsy97_career_data.csv")
    codebook = (data_dir / "nlsy97_career_data.cdb").read_text(encoding="latin-1")
    pattern = r"^([A-Z]\d{5}\.\d{2})\s+\[([^\]]+)\]\s+Survey Year:\s*(\d{4})"

    matches = re.findall(pattern, codebook, re.MULTILINE)

    metadata = pd.DataFrame(matches, columns=["reference", "variable", "year"])

    metadata["reference"] = metadata["reference"].str.replace(".", "", regex=False)

    metadata["year"] = metadata["year"].astype(int)
    metadata["category"] = metadata["variable"].str.split(".").str[0]
    metadata.loc[len(metadata)] = ["R9829600", "ASVAB_MATH_VERBAL_SCORE_PCT", "XRND", "ASVAB_MATH_VERBAL_SCORE_PCT"]
    return raw, metadata


def clean_data(raw, metadata):
    """Construct the same first-job, earnings and complete-case sample."""
    # Replace missing-value codes with NaN
    df = raw.replace([-1, -2, -3, -4, -5], np.nan)

    print("Original sample:", len(raw))
    print("Unique individuals:", df["R0000100"].nunique())
    print("Valid ASVAB scores:", df["R9829600"].notna().sum())

    # Construct job records including start month

    parts = []

    for year in range(1997, 2011):

        m = metadata[metadata["year"] == year]
        lookup = dict(zip(m["variable"], m["reference"]))

        def get(*names):
            for name in names:
                if name in lookup:
                    return df[lookup[name]]
            return pd.Series(np.nan, index=df.index)

        for j in range(1, 20):

            k = f"{j:02d}"

            if f"YEMP_UID.{k}" not in lookup:
                continue

            parts.append(pd.DataFrame({"id": df["R0000100"], "survey_year": year, "job_id": get(f"YEMP_UID.{k}"), "start_year": get(f"YEMP_STARTDATE.{k}~Y", f"YEMP_STARTDATE.{k}_Y"), "start_month": get( f"YEMP_STARTDATE.{k}~M", f"YEMP_STARTDATE.{k}_M"), "employees": get(f"YEMP-100700.{k}"), "hours": get(f"CV_HRS_PER_WEEK.{k}")}))

    job_records = pd.concat(parts, ignore_index=True)

    job_records = job_records.dropna(subset=["job_id", "start_year", "start_month"])

    # Add birth information

    birth = df[["R0000100", "R0536401", "R0536402"]].rename(columns={"R0000100": "id", "R0536401": "birth_month", "R0536402": "birth_year"})

    job_records = job_records.merge(birth, on="id")

    job_records["age_months"] = (12 * (job_records["start_year"] - job_records["birth_year"]) + job_records["start_month"] - job_records["birth_month"])

    # Restrict to adult full-time job records

    adult_jobs = job_records[job_records["start_month"].between(1, 12) & job_records["start_year"].between(1997, 2010) & (job_records["age_months"] >= 216) & (job_records["start_year"]
           <= job_records["survey_year"] + 1) & job_records["hours"].between(35, 168)].copy()

    # Remove repeated records of the same job

    adult_jobs = adult_jobs.sort_values(["id", "job_id", "survey_year"]).drop_duplicates(["id", "job_id"])

    adult_jobs["start_date"] = (adult_jobs["start_year"] * 12 + adult_jobs["start_month"])

    # Identify the earliest observed eligible job

    first_jobs = adult_jobs[adult_jobs["start_date"].eq(adult_jobs.groupby("id")["start_date"].transform("min"))].copy()

    # Exclude ambiguous first jobs

    first_jobs = first_jobs[~first_jobs["id"].duplicated(keep=False)]

    print("Individuals:", len(first_jobs))
    counts = {"first_jobs": len(first_jobs)}

    # Restrict entry cohorts

    first_jobs = first_jobs[first_jobs["start_year"].between(1999, 2005) & (first_jobs["survey_year"] <= first_jobs["start_year"] + 1)].copy()

    counts["eligible_entry_cohorts"] = len(first_jobs)
    print("Eligible entry cohorts:", len(first_jobs))

    # Keep observations with valid establishment size

    first_jobs = first_jobs[first_jobs["employees"].between(1, 99994)].copy()

    first_jobs["large"] = (first_jobs["employees"] >= 500).astype(int)

    print("Sample with valid size:", len(first_jobs))
    print(first_jobs["large"].value_counts())
    counts["valid_establishment_size"] = len(first_jobs)

    # Link annual earnings five years after entry

    income_vars = metadata[metadata["variable"] == "YINC-1700"]

    income_parts = []

    for _, row in income_vars.iterrows():

        income_parts.append(pd.DataFrame({"id": df["R0000100"], "income_year": int(row["year"]) - 1, "annual_earnings": df[row["reference"]]}))

    income_data = pd.concat(income_parts, ignore_index=True)

    first_jobs["income_year"] = (first_jobs["start_year"] + 5).astype(int)

    analysis = first_jobs.merge(income_data, on=["id", "income_year"], how="left")

    print("Before income restriction:", len(analysis))

    analysis = analysis[analysis["annual_earnings"].ge(0)].copy()

    print("After income restriction:", len(analysis))
    print(analysis["large"].value_counts())


    counts["valid_earnings"] = len(analysis)

    # Add individual background characteristics

    controls = {"KEY!SEX": "gender", "KEY!RACE_ETHNICITY": "race", "CV_HGC_BIO_MOM": "mother_education", "CV_HGC_BIO_DAD": "father_education"}

    background = pd.DataFrame({"id": df["R0000100"], "asvab": df["R9829600"]})

    for variable, name in controls.items():

        ref = metadata.loc[metadata["variable"] == variable, "reference"].iloc[0]

        background[name] = df[ref]

    analysis = analysis.merge(background, on="id")

    analysis["entry_age"] = (analysis["age_months"] / 12)

    print("Sample size:", len(analysis))


    # Clean background variables

    for col in ["mother_education", "father_education"]: analysis[col] = analysis[col].where(analysis[col].between(0, 20))

    analysis["asvab_pct"] = analysis["asvab"] / 1000

    analysis["female"] = (analysis["gender"] == 2).astype(int)
    # Convert nominal earnings to 2010 dollars
    # Source: BLS annual average CPI-U

    cpi = {2004: 188.9, 2005: 195.3, 2006: 201.6, 2007: 207.342, 2008: 215.303, 2009: 214.537, 2010: 218.056}

    analysis["cpi"] = analysis["income_year"].map(cpi)

    analysis["real_earnings"] = (analysis["annual_earnings"] * cpi[2010] / analysis["cpi"])


    # Check missing values in analysis variables

    control_cols = CONTROL_COLS

    print("Missing values:")
    print(analysis[control_cols].isna().sum())

    # Complete-case preliminary sample

    final = analysis.dropna(subset=control_cols + ["real_earnings"]).copy()

    print("\nBefore dropping missing controls:", len(analysis))
    print("Final preliminary sample:", len(final))
    print("Excluded:", len(analysis) - len(final))

    print("\nTreatment and control:")
    print(final["large"].value_counts())
    counts["complete_cases"] = len(final)
    return final, counts


def balance_table(data, group, cols):
    """Means by group, the difference, and the standardised difference (difference / pooled SD).

    group: a 0/1 column. For RD pass the rows inside your bandwidth, grouped by side of the cutoff;
    for DiD, the pre-period rows grouped by treated state; for IV, grouped by the instrument.
    A standardised difference above about 0.1 in absolute value is worth a sentence in the proposal.
    """
    g1, g0 = data[data[group] == 1], data[data[group] == 0]
    rows = []
    for c in cols:
        sd = np.sqrt((g1[c].var() + g0[c].var()) / 2)
        rows.append({"variable": c, "treated": g1[c].mean(), "comparison": g0[c].mean(),
                     "difference": g1[c].mean() - g0[c].mean(),
                     "std. difference": (g1[c].mean() - g0[c].mean()) / sd if sd > 0 else np.nan})
    out = pd.DataFrame(rows).set_index("variable")
    out.loc["N"] = [len(g1), len(g0), np.nan, np.nan]
    return out.round(3)


def preliminary_overlap(final):
    """Fit the notebook's in-sample logistic diagnostic (not used in DML)."""
    # Preliminary propensity score overlap check



    X = pd.get_dummies(final[CONTROL_COLS], columns=["race", "start_year"], drop_first=True)

    D = final["large"]

    model = LogisticRegression(max_iter=5000)
    model.fit(X, D)

    final["propensity_score"] = model.predict_proba(X)[:, 1]
    return final["propensity_score"]


def ols_result(fit, term="large"):
    return {"estimate": float(fit.params[term]), "se": float(fit.bse[term]),
            "ci_low": float(fit.conf_int().loc[term, 0]),
            "ci_high": float(fit.conf_int().loc[term, 1]),
            "p_value": float(fit.pvalues[term]), "n": int(fit.nobs)}


def naive_estimate(final):
    """Unadjusted OLS with HC1 standard errors."""
    naive = smf.ols("real_earnings ~ large", data=final).fit(cov_type="HC1")
    return ols_result(naive)


def fit_dml(df, controls):
    """Fit the same five-fold IRM; retain DoubleML library defaults."""
    from doubleml import DoubleMLData, DoubleMLIRM
    dml_data = DoubleMLData(df, y_col="real_earnings", d_cols="large", x_cols=controls)
    ml_g = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=RANDOM_STATE)
    ml_m = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    dml = DoubleMLIRM(dml_data, ml_g=ml_g, ml_m=ml_m, n_folds=5, score="ATE")
    dml.fit()
    return dml


def dml_result(dml, df):
    lo, hi = dml.confint(level=0.95).iloc[0].tolist()
    return {"estimate": float(dml.coef[0]), "se": float(dml.se[0]),
            "ci_low": float(lo), "ci_high": float(hi),
            "p_value": float(dml.pval[0]), "n": len(df),
            "n_treated": int(df["large"].sum()),
            "n_comparison": int((df["large"] == 0).sum())}


def estimate_dml(final):
    """Encode race exactly as in the notebook and estimate the baseline ATE."""
    df = final[["real_earnings", "large"] + CONTROL_COLS].copy()
    df = pd.get_dummies(df, columns=["race"], dtype=int)
    controls = [col for col in df.columns if col not in ["real_earnings", "large"]]
    dml = fit_dml(df, controls)
    df["dml_propensity"] = dml.predictions["ml_m"][:, 0, 0]
    return df, controls, dml


def robustness_check(df, controls, baseline):
    """Trim using baseline cross-fitted scores, then refit the original IRM."""
    df_trim = df.loc[(df["dml_propensity"] >= 0.05) & (df["dml_propensity"] <= 0.95)].copy()
    dml_trim = fit_dml(df_trim, controls)
    result = dml_result(dml_trim, df_trim)
    result["difference_from_baseline"] = result["estimate"] - baseline["estimate"]
    return result


def robustness_value(t_stat, dof, q=1.0):
    """Cinelli and Hazlett's RV_q: the partial R-squared a confounder needs with BOTH treatment and outcome to
    move the estimate by 100*q percent (q = 1 brings it to zero)."""
    f = q * abs(t_stat) / np.sqrt(dof)
    return 0.5 * (np.sqrt(f**4 + 4 * f**2) - f**2)


def partial_r2(t_stat, dof):
    """A regressor's partial R-squared, recovered from its t-statistic."""
    return t_stat**2 / (t_stat**2 + dof)


def sensitivity_analysis(df, controls):
    """Original OLS-based sensitivity analysis, not a DML sensitivity estimate."""
    ols_controls = [c for c in controls if c != "race_1"]
    x_formula = " + ".join(ols_controls)

    out_fit = smf.ols(
        "real_earnings ~ large + " + x_formula,
        data=df
    ).fit()

    trt_fit = smf.ols(
        "large ~ " + x_formula,
        data=df
    ).fit()

    rv = robustness_value(
        out_fit.tvalues["large"],
        out_fit.df_resid
    )

    # Benchmark observed controls

    benchmark = pd.DataFrame({
        "Control": ols_controls,
        "Partial R2 (outcome)": [
            partial_r2(out_fit.tvalues[c], out_fit.df_resid)
            for c in ols_controls
        ],
        "Partial R2 (treatment)": [
            partial_r2(trt_fit.tvalues[c], trt_fit.df_resid)
            for c in ols_controls
        ]
    })
    return {"ols": ols_result(out_fit), "robustness_value": float(rv),
            "benchmark": benchmark.to_dict(orient="records")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    args = parser.parse_args(argv)
    raw, metadata = load_data(args.data_dir)
    final, counts = clean_data(raw, metadata)
    table = balance_table(final, "large", ["real_earnings", "entry_age", "asvab_pct", "female", "mother_education", "father_education"])
    preliminary_overlap(final)
    naive = naive_estimate(final)
    df, controls, dml = estimate_dml(final)
    baseline = dml_result(dml, df)
    ps = df["dml_propensity"]
    trimmed = robustness_check(df, controls, baseline)
    sensitivity = sensitivity_analysis(df, controls)
    results = {
        "question": "Does starting a career at a large establishment increase annual earnings five years later?",
        "design": "DML-IRM", "estimand": "ATE", "unit": "2010 USD in annual earnings per worker",
        **baseline,
        "n_control": baseline["n_comparison"],
        "baseline": float(final.loc[final["large"] == 0, "real_earnings"].mean()),
        "threshold": 3000,  # Provisional decision threshold in 2010 USD
        "trimmed_estimate": trimmed["estimate"],
        "trimmed_se": trimmed["se"],
        "trimmed_ci_low": trimmed["ci_low"],
        "trimmed_ci_high": trimmed["ci_high"],
        "trimmed_n": trimmed["n"],
        "robustness_value": sensitivity["robustness_value"],
        "sample_counts": counts,
        "naive": naive,
        "trimmed": trimmed,
        "overlap": {"share_below_0.05": float((ps < 0.05).mean()),
                    "share_above_0.95": float((ps > 0.95).mean()),
                    "by_treatment": df.groupby("large")["dml_propensity"].describe().to_dict(orient="index")},
        "sensitivity": sensitivity,
        "balance_table": json.loads(table.reset_index().to_json(orient="records")),
        "random_state": RANDOM_STATE,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    print(json.dumps(results, indent=2, allow_nan=False))
    return results


if __name__ == "__main__":
    main()
