# src/inventory/decisions.py

import pandas as pd
import numpy as np

from src.forecasting.forecast import multi_day_forecast
from src.supplier.strategy import choose_supplier
from src.models.elasticity import load_elasticity_model


# =====================================================
# HELPERS
# =====================================================

def calc_safety_stock(demand_std, lead_time_days, z=1.65):
    """
    Standard inventory formula:

    Safety Stock = Z * sigma * sqrt(LT)

    z=1.65 ~ 95% service level
    """
    #print("Decisions - calc safety stock - demand_std, lead_time_days, z\n", demand_std, lead_time_days, z)
    return int(max(0, z * demand_std * np.sqrt(lead_time_days)))


def get_historical_cost(product, suppliers_df):
    """
    If no procurement ledger exists,
    approximate historical cost as cheapest supplier cost.
    Replace later with actual purchase history.
    """
    rows = suppliers_df[suppliers_df["product"] == product]

    if rows.empty:
        return 0.0

    return float(rows["cost_price"].mean())


def apply_elasticity(
    base_price,
    new_price,
    base_demand,
    elasticity=-1.5
):
    """
    Demand response to price change.

    Demand_new = BaseDemand * (P_new / P_old)^elasticity
    """

    if base_price <= 0:
        return int(base_demand)

    ratio = new_price / base_price

    demand = base_demand * (ratio ** elasticity)

    return int(max(0, round(demand)))


# =====================================================
# MAIN ENGINE
# =====================================================

def compute_decisions(df, stock_df, suppliers_df):
    """
    Dual-layer decision engine.

    ----------------------------------------
    OPERATIONAL LAYER (Lead Time Horizon)
    ----------------------------------------
    - stockout prevention
    - reorder qty
    - urgent pricing
    - supplier allocation

    ----------------------------------------
    STRATEGIC LAYER (90 Day Horizon)
    ----------------------------------------
    - bulk procurement
    - 90-day pricing impact
    - profit projection
    """

    df = df.copy()

    elasticity_models = load_elasticity_model()

    # -------------------------------------------------
    # FEATURE CREATION
    # -------------------------------------------------
    df["lag_1"] = df.groupby("product")["demand"].shift(1)
    df["lag_7"] = df.groupby("product")["demand"].shift(7)

    df["rolling_mean_7"] = (
        df.groupby("product")["demand"]
        .shift(1)
        .rolling(7)
        .mean()
    )

    df = df.dropna().reset_index(drop=True)

    # -------------------------------------------------
    # DEMAND VOLATILITY
    # -------------------------------------------------
    demand_std = (
        df.groupby("product")["demand"]
        .std()
        .reset_index()
        .rename(columns={"demand": "demand_std"})
    )

    # -------------------------------------------------
    # LATEST SNAPSHOT
    # -------------------------------------------------
    latest_rows = df.groupby("product").tail(1).copy()

    latest_rows = latest_rows.merge(
        stock_df,
        on="product",
        how="left"
    )

    latest_rows = latest_rows.merge(
        demand_std,
        on="product",
        how="left"
    )

    results = []

    # =================================================
    # LOOP PER PRODUCT
    # =================================================
    for _, row in latest_rows.iterrows():

        product = row["product"]

        current_stock = int(row["current_stock"])
        current_price = float(row["price"])
        latest_demand = int(row["demand"])
        sigma = float(row["demand_std"])

        # ---------------------------------------------
        # USE ONLY RECENT HISTORY
        # ---------------------------------------------
        df_product = (
            df[df["product"] == product]
            .tail(14)
            .copy()
        )

        # ---------------------------------------------
        # 90 DAY FORECAST
        # ---------------------------------------------
        forecast_90 = multi_day_forecast(
            df_product,
            90
        )

        monthly_demand = int(sum(forecast_90))

        # ---------------------------------------------
        # DEFAULT LEAD TIME
        # (can be improved dynamically)
        # ---------------------------------------------
        lead_time_days = 7

        lead_time_demand = int(
            sum(forecast_90[:lead_time_days])
        )

        # =============================================
        # OPERATIONAL LAYER
        # =============================================

        # ---------------------------------------------
        # SAFETY STOCK
        # ---------------------------------------------
        safety_stock = calc_safety_stock(
            sigma,
            lead_time_days
        )
        #print("Decisions - safety_stock\n", safety_stock)

        # ---------------------------------------------
        # REORDER QTY
        # ---------------------------------------------
        reorder_qty = max(
            0,
            lead_time_demand +
            safety_stock -
            current_stock
        )

        # ---------------------------------------------
        # URGENCY
        # ---------------------------------------------
        urgent = current_stock < safety_stock

        # ---------------------------------------------
        # SUPPLIER ALLOCATION
        # Uses lead-time horizon
        # ---------------------------------------------
        supplier_plan = choose_supplier(
            product=product,
            required_qty=reorder_qty,
            planning_days=lead_time_days,
            urgent=urgent,
            suppliers_df=suppliers_df
        )
        #print("decisions - supplier_plan\n", supplier_plan)
        
        if supplier_plan:
            allocations = supplier_plan["allocations"]
            fulfilled_qty = supplier_plan["fulfilled_qty"]
            unfulfilled_qty = supplier_plan["unfulfilled_qty"]
            fully_met = supplier_plan["fully_met"]
        else:
            allocations = []
            fulfilled_qty = 0
            unfulfilled_qty = reorder_qty
            fully_met = False

        # ---------------------------------------------
        # FUTURE PROCUREMENT COST - if no allocation, why future cost is calculated?
        # ---------------------------------------------
        if allocations:
            total_qty = sum(
                a["allocated_qty"]
                for a in allocations
            )

            future_cost = sum(
                a["allocated_qty"] *
                a["cost_price"]
                for a in allocations
            ) / max(1, total_qty)

        else:
            future_cost = get_historical_cost(
                product,
                suppliers_df
            )

        # ---------------------------------------------
        # OPERATIONAL PRICE DECISION
        # Based on short-term pressure
        # ---------------------------------------------
        pressure = (
            lead_time_demand /
            max(1, current_stock)
        )

        if pressure > 1.20:
            recommended_price = round(
                current_price * 1.10, 2
            )

        elif pressure < 0.80:
            recommended_price = round(
                current_price * 0.95, 2
            )

        else:
            recommended_price = current_price

        # ---------------------------------------------
        # SHORT TERM ADJUSTED DEMAND
        # (Lead-time horizon only)
        # ---------------------------------------------
        lead_time_adjusted_demand = apply_elasticity(
            current_price,
            recommended_price,
            lead_time_demand
        )

        # =============================================
        # STRATEGIC LAYER (90 DAY)
        # =============================================

        # ---------------------------------------------
        # BULK PROCUREMENT
        # ---------------------------------------------
        bulk_order_qty = max(
            0,
            monthly_demand -
            current_stock
        )

        # ---------------------------------------------
        # If learned elasticity model exists,
        # use it for 90-day scenario demand - recommended price is for lead_time_demand!!!
        # ---------------------------------------------
        elasticity_model = elasticity_models.get(
            product
        )

        strategic_adjusted_demand = apply_elasticity(
            current_price,
            recommended_price,
            monthly_demand
        )

        # ---------------------------------------------
        # HISTORICAL COST
        # ---------------------------------------------
        historical_cost = get_historical_cost(
            product,
            suppliers_df
        )

        # ---------------------------------------------
        # CURRENT PROFIT (Historical basis)
        # ---------------------------------------------
        current_revenue = (
            current_price *
            monthly_demand
        )

        #watch out - monthly demand is for future, historical_cost is simply avg cost of all suppliers
        #it is not really profit, but only some indication, to get realistic number, we must maintain a procurement register
        current_profit = (
            (current_price - historical_cost) *
            monthly_demand
        )

        # ---------------------------------------------
        # FUTURE PROFIT (Proposed basis)
        # ---------------------------------------------
        new_revenue = (
            recommended_price *
            strategic_adjusted_demand
        )

        new_profit = (
            (recommended_price - future_cost) *
            strategic_adjusted_demand
        )

        # ---------------------------------------------
        # STORE
        # ---------------------------------------------
        results.append({

            "product": product,

            # current state
            "current_stock": current_stock,
            "price": current_price,

            # operational
            "lead_time_days": lead_time_days,
            "lead_time_demand": lead_time_demand,
            "lead_time_adjusted_demand":
                lead_time_adjusted_demand,
            "safety_stock": safety_stock,
            "reorder_qty": reorder_qty,
            "urgent": urgent,

            # supplier
            "fulfilled_qty": fulfilled_qty,
            "unfulfilled_qty": unfulfilled_qty,
            "fully_met": fully_met,
            "supplier_count": len(allocations),
            "supplier_allocations": allocations,

            # costs
            "historical_cost": round(
                historical_cost, 2
            ),
            "future_cost": round(
                future_cost, 2
            ),

            # pricing
            "recommended_price":
                recommended_price,

            # strategic
            "monthly_demand": monthly_demand,
            "strategic_adjusted_demand":
                strategic_adjusted_demand,
            "bulk_order_qty":
                bulk_order_qty,

            # revenue/profit
            "current_revenue":
                round(current_revenue, 2),

            "new_revenue":
                round(new_revenue, 2),

            "current_profit":
                round(current_profit, 2),

            "new_profit":
                round(new_profit, 2),

            # forecast
            "forecast_90_days":
                forecast_90
        })

        #print("product details 1\n", product, current_stock, current_price) # biscuits 40 10.18
        #print("product details 2\n", lead_time_days, lead_time_demand, lead_time_adjusted_demand) # 7 186 161
        #print("product details 3\n", safety_stock, reorder_qty, urgent) #  19 165 False
        #print("product details 4\n", fulfilled_qty, fully_met, len(allocations), allocations) # 165 True 2 [{'supplier': 'SupplierA', 'allocated_qty': 155, 'lead_time_days': 1, 'cost_price': 9.85}, {'supplier': 'SupplierD', 'allocated_qty': 10, 'lead_time_days': 2, 'cost_price': 10.92}]
        #print("product details 5\n", round(historical_cost, 2), round(future_cost, 2), recommended_price) #  10.38 9.91 11.2
        #print("product details 6\n", monthly_demand, strategic_adjusted_demand, bulk_order_qty) #  2423 2100 2383
        #print("product details 7\n", round(current_revenue, 2), round(new_revenue, 2), round(current_profit, 2), round(new_profit, 2)) # 24666.14 23520.0 -496.72 2698.82

    return pd.DataFrame(results)
