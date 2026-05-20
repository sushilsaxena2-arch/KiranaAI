import pandas as pd
import math

def choose_supplier(product, required_qty, planning_days, urgent, suppliers_df):
    """
    Multi-supplier allocation considering:
    - capacity over 90 days
    - planning horizon
    - lead time
    - urgency
    - cost

    Parameters
    ----------
    product : str
    required_qty : int
    planning_days : int
    urgent : bool
    suppliers_df : dataframe

    Expected supplier columns:
    product, supplier, capacity, lead_time_days, cost_price
    """

    #Get all suppliers for this product
    suppliers = suppliers_df[suppliers_df["product"] == product].copy()

    if suppliers.empty:
        return []

    # remove suppliers that cannot arrive in planning window
    suppliers = suppliers[suppliers["lead_time_days"] <= planning_days]

    if suppliers.empty:
        return []

    # convert 90-day capacity into planning-window capacity (capacity in suppliers.csv must be for 90days)
    suppliers["effective_capacity"] = (
        suppliers["capacity"] * planning_days / 90
    ).astype(int)

    suppliers = suppliers[suppliers["effective_capacity"] > 0]

    if suppliers.empty:
        return []

    # ranking logic
    if urgent:
        # fastest first, then cheapest
        suppliers = suppliers.sort_values(
            ["lead_time_days", "cost_price"]
        )
    else:
        # cheapest first, then faster
        suppliers = suppliers.sort_values(
            ["cost_price", "lead_time_days"]
        )

    allocations = []
    remaining = required_qty

    for _, row in suppliers.iterrows():
        if remaining <= 0:
            break

        alloc_qty = min(remaining, row["effective_capacity"])

        allocations.append({
            "supplier": row["supplier"],
            "allocated_qty": int(alloc_qty),
            "lead_time_days": int(row["lead_time_days"]),
            "cost_price": float(row["cost_price"])
        })

        remaining -= alloc_qty

    return {
        "allocations": allocations,
        "fulfilled_qty": required_qty - remaining,
        "unfulfilled_qty": max(0, remaining),
        "fully_met": remaining <= 0
    }
