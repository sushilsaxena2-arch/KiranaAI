# app/pages/1_Demand_Forecast.py

import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "../../"
        )
    )
)

import streamlit as st
import pandas as pd

from src.data.loader import load_all
from src.inventory.decisions import compute_decisions
from src.models.elasticity import load_elasticity_model


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Kirana AI",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 Kirana AI – Demand & Inventory Intelligence")


# =====================================================
# CACHE
# =====================================================

@st.cache_data
def get_results():
    df, stock_df, suppliers_df = load_all()

    return compute_decisions(
        df,
        stock_df,
        suppliers_df
    )


@st.cache_resource
def get_elasticity_models():
    return load_elasticity_model()


results = get_results()

elasticity_models = get_elasticity_models()


# =====================================================
# PRODUCT SELECTOR
# =====================================================

products = sorted(
    results["product"].unique()
)

selected_product = st.selectbox(
    "Select Product",
    products
)

row = results[
    results["product"] == selected_product
].iloc[0]


# =====================================================
# FORECAST CHART
# =====================================================

st.subheader(
    f"📈 90-Day Forecast: {selected_product}"
)

forecast = row["forecast_90_days"]

chart_df = pd.DataFrame({
    "Forecast": forecast
})

st.line_chart(chart_df)


# =====================================================
# KPI SECTION
# =====================================================

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Current Stock",
    int(row["current_stock"])
)

col2.metric(
    "Safety Stock",
    int(row["safety_stock"])
)

col3.metric(
    "Lead Time Demand",
    int(row["lead_time_demand"])
)

col4.metric(
    "90-Day Demand",
    int(row["monthly_demand"])
)

col5, col6, col7 = st.columns(3)

col5.metric(
    "Reorder Qty",
    int(row["reorder_qty"])
)

col6.metric(
    "Bulk Order Qty",
    int(row["bulk_order_qty"])
)

col7.metric(
    "Recommended Price",
    round(
        row["recommended_price"],
        2
    )
)


# =====================================================
# PROFIT IMPACT
# =====================================================

st.markdown("---")

st.subheader("💰 Pricing Impact")

col1, col2 = st.columns(2)

col1.metric(
    "Current Profit",
    int(row["current_profit"])
)

col2.metric(
    "Recommended Profit",
    int(row["new_profit"])
)


# =====================================================
# SCENARIO SIMULATOR
# =====================================================

st.markdown("---")

st.subheader("🎛️ Scenario Simulator")

st.write(
    "Adjust price and simulate "
    "demand/profit using elasticity."
)

# -----------------------------------------------------
# BASE VALUES
# -----------------------------------------------------

base_price = float(row["price"])

recommended_price = round(
    float(row["recommended_price"]),
    2
)

future_cost = float(
    row["future_cost"]
)

# -----------------------------------------------------
# DEFAULT SLIDER POSITION
# (recommended price)
# -----------------------------------------------------

default_slider = int(
    round(
        recommended_price /
        base_price *
        100
    )
)

# -----------------------------------------------------
# PRICE SLIDER
# -----------------------------------------------------

price_mult = st.slider(
    "Adjust Price (%)",
    min_value=80,
    max_value=130,
    value=default_slider,
    step=1
)

# -----------------------------------------------------
# SIMULATED PRICE
# -----------------------------------------------------

sim_price = round(
    base_price *
    price_mult / 100,
    2
)

# =====================================================
# EXACT MATCH LOGIC
# =====================================================

# IMPORTANT:
# if simulator price equals recommended price,
# reuse backend-calculated values exactly.
#
# This ensures:
# simulated demand == strategic_adjusted_demand
# simulated profit == new_profit

if abs(sim_price - recommended_price) < 0.01:

    sim_demand = int(
        row["strategic_adjusted_demand"]
    )

    sim_profit = float(
        row["new_profit"]
    )

# =====================================================
# DYNAMIC SIMULATION
# =====================================================

else:

    elasticity_model = elasticity_models.get(
        selected_product
    )

    # ---------------------------------------------
    # USE ELASTICITY MODEL
    # ---------------------------------------------
    if elasticity_model:

        sim_demand = max(
            0,
            int(
                elasticity_model.predict(
                    [[sim_price]]
                )[0]
            )
        )

    # ---------------------------------------------
    # FALLBACK
    # ---------------------------------------------
    else:

        sim_demand = int(
            row["monthly_demand"]
        )

    # ---------------------------------------------
    # PROFIT
    # ---------------------------------------------
    sim_profit = (
        (sim_price - future_cost)
        * sim_demand
    )


# =====================================================
# SIMULATOR METRICS
# =====================================================

col1, col2, col3 = st.columns(3)

col1.metric(
    "Simulated Price",
    round(sim_price, 2)
)

col2.metric(
    "Simulated Demand",
    sim_demand
)

col3.metric(
    "Simulated Profit",
    int(sim_profit)
)

# -----------------------------------------------------
# HELPER NOTE
# -----------------------------------------------------

if abs(sim_price - recommended_price) < 0.01:

    st.success(
        "Simulator aligned with "
        "recommended scenario."
    )


# =====================================================
# PROFIT COMPARISON
# =====================================================

st.markdown("---")

st.subheader("📊 Profit Comparison")

profit_df = pd.DataFrame({

    "Scenario": [
        "Current",
        "Recommended",
        "Simulated"
    ],

    "Profit": [
        row["current_profit"],
        row["new_profit"],
        sim_profit
    ]
})

st.bar_chart(
    profit_df.set_index(
        "Scenario"
    )
)


# =====================================================
# SUPPLIER ALLOCATION
# =====================================================

st.markdown("---")

st.subheader("🚚 Supplier Allocation")

allocs = row["supplier_allocations"]

if allocs:

    alloc_df = pd.DataFrame(
        allocs
    )

    st.dataframe(
        alloc_df,
        use_container_width=True
    )

else:

    st.warning(
        "No supplier plan available."
    )


# =====================================================
# FULL TABLE
# =====================================================

st.markdown("---")

st.subheader("📋 All Products Overview")

display_df = results.drop(

    columns=[
        "forecast_90_days",
        "supplier_allocations"
    ],

    errors="ignore"
)

st.dataframe(
    display_df,
    use_container_width=True
)
