"""
walmart_eval.py
Placeholder that would contain business-aligned evaluation metrics (service level, stockouts,
inventory turns, fill rate) — here we compute a set of simple metrics.
"""

import numpy as np

def compute_service_metrics(fulfilled_ts, demand_ts):
    """
    fulfilled_ts, demand_ts: arrays of shape (days, n_products, n_warehouses)
    """
    fulfilled = np.array(fulfilled_ts)
    demand = np.array(demand_ts)
    fill_rate = fulfilled.sum() / (demand.sum() + 1e-8)
    stockouts = np.sum(demand - fulfilled)
    return {
        "fill_rate": float(fill_rate),
        "stockouts": int(stockouts)
    }
