# src/forecasting/forecast.py

import pandas as pd
import numpy as np
import joblib


# =====================================================
# LOAD MODEL
# =====================================================

bundle = joblib.load("models/model_bundle.pkl")

model = bundle["model"]
features = bundle["features"]


# =====================================================
# HELPERS
# =====================================================

def clean_numeric(history, cols):
    """
    Force numeric columns.
    """

    for col in cols:
        history[col] = pd.to_numeric(
            history[col],
            errors="coerce"
        )

    return history


def is_weekend(dt):
    """
    Saturday / Sunday
    """
    return int(dt.weekday() >= 5)


def is_festival(dt):
    """
    Simple placeholder logic.
    Extend later with India festival calendar.
    """

    # Example:
    # New Year / Diwali season placeholders
    festival_dates = {
        "01-01",
        "11-01",
        "11-02",
        "11-03",
        "12-25"
    }

    return int(
        dt.strftime("%m-%d") in festival_dates
    )


def create_next_features(
    history,
    next_date
):
    """
    Build next-day feature row.
    """

    latest = history.iloc[-1]

    next_row = latest.copy()

    # -----------------------------------------
    # DATE
    # -----------------------------------------
    next_row["date"] = next_date

    # -----------------------------------------
    # CALENDAR FEATURES
    # -----------------------------------------
    next_row["weekday"] = next_date.weekday()

    next_row["is_weekend"] = is_weekend(
        next_date
    )

    next_row["is_festival"] = is_festival(
        next_date
    )

    # -----------------------------------------
    # PRICE
    # Carry forward current price
    # -----------------------------------------
    next_row["price"] = latest["price"]

    # -----------------------------------------
    # LAGS
    # -----------------------------------------
    next_row["lag_1"] = latest["demand"]

    if len(history) >= 7:
        next_row["lag_7"] = (
            history.iloc[-7]["demand"]
        )
    else:
        next_row["lag_7"] = latest["demand"]

    next_row["rolling_mean_7"] = (
        history["demand"]
        .tail(7)
        .mean()
    )

    return next_row


def post_process_prediction(
    pred,
    next_date
):
    """
    Optional business uplift.
    """

    # weekend boost
    if next_date.weekday() >= 5:
        pred *= 1.08

    # festival spike
    if is_festival(next_date):
        pred *= 1.25

    return max(0, int(round(pred)))


# =====================================================
# MAIN FORECAST ENGINE
# =====================================================

def multi_day_forecast(
    df_product,
    days=90
):
    """
    Recursive forecasting engine.

    Uses:
    - model prediction
    - weekend uplift
    - festival uplift
    - rolling features
    - robust dtype cleaning
    """

    # -----------------------------------------
    # COPY
    # -----------------------------------------
    history = df_product.copy()

    # -----------------------------------------
    # DATE CLEAN
    # -----------------------------------------
    history["date"] = pd.to_datetime(
        history["date"],
        errors="coerce",
        dayfirst=True
    )

    history = history.dropna(
        subset=["date"]
    )

    # -----------------------------------------
    # NUMERIC CLEAN
    # -----------------------------------------
    numeric_cols = [
        "price",
        "demand",
        "weekday",
        "is_weekend",
        "is_festival",
        "lag_1",
        "lag_7",
        "rolling_mean_7"
    ]

    history = clean_numeric(
        history,
        numeric_cols
    )

    history = history.dropna()

    history = history.reset_index(
        drop=True
    )

    if history.empty:
        return [0] * days

    predictions = []

    # =================================================
    # RECURSIVE LOOP
    # =================================================
    for _ in range(days):

        latest = history.iloc[-1]

        # next date
        next_date = (
            latest["date"] +
            pd.Timedelta(days=1)
        )

        # build next row features
        next_row = create_next_features(
            history,
            next_date
        )

        # model input
        X = pd.DataFrame(
            [next_row[features]]
        )

        # enforce numeric
        X = X.apply(
            pd.to_numeric,
            errors="coerce"
        ).fillna(0)

        # prediction
        raw_pred = model.predict(X)[0]

        # post process
        pred = post_process_prediction(
            raw_pred,
            next_date
        )

        predictions.append(pred)

        # write demand into row
        next_row["demand"] = pred

        # append
        history = pd.concat(
            [
                history,
                pd.DataFrame([next_row])
            ],
            ignore_index=True
        )

    return predictions


# =====================================================
# OPTIONAL CONFIDENCE INTERVALS
# =====================================================

def forecast_with_bounds(
    df_product,
    days=90,
    error_pct=0.15
):
    """
    Returns:
    forecast, lower, upper
    """

    forecast = multi_day_forecast(
        df_product,
        days
    )

    lower = [
        max(0, int(x * (1 - error_pct)))
        for x in forecast
    ]

    upper = [
        int(x * (1 + error_pct))
        for x in forecast
    ]

    return forecast, lower, upper
