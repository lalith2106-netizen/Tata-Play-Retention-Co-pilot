
import pandas as pd


def build_recharge_features(df, recharges, cutoff_date):

    df = df.copy()
    recharges = recharges.copy()

    cutoff_date = pd.Timestamp(cutoff_date)
    start_date = cutoff_date - pd.DateOffset(months=6) + pd.Timedelta(days=1)

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"], errors="coerce"
    )

    recharges["status"] = (
        recharges["status"].astype(str).str.strip().str.lower()
    )

    recharges = recharges[
        (recharges["recharge_date"] >= start_date) &
        (recharges["recharge_date"] <= cutoff_date)
    ].copy()

    successful = recharges[recharges["status"] == "success"]
    failed = recharges[recharges["status"] == "failed"]

    success_counts = successful.groupby("subscriber_id").size()
    failed_counts = failed.groupby("subscriber_id").size()

    last_success = successful.groupby("subscriber_id")[
        "recharge_date"
    ].max()

    df["n_success_6m"] = (
        df["subscriber_id"].map(success_counts).fillna(0)
    )

    df["n_failed_6m"] = (
        df["subscriber_id"].map(failed_counts).fillna(0)
    )

    df["recency_days"] = (
        cutoff_date - df["subscriber_id"].map(last_success)
    ).dt.days

    return df
