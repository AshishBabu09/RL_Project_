"""
synthetic_generator.py
Generates synthetic demand time-series for N products and M warehouses.

Produces seasonality + trend + AR(1)-like autocorrelation + Gaussian noise.
Exports a function generate_demand_series(n_products, n_warehouses, days, seed)
which returns demand[days, n_products, n_warehouses].
"""

import numpy as np
import pandas as pd

def generate_demand_series(n_products=2, n_warehouses=3, days=365*12, seed=42,
                           base_demands=None, seasonal_strength=0.3, noise_std=5.0):
    """
    Returns numpy array shape (days, n_products, n_warehouses) of integer daily demand.
    """
    rng = np.random.default_rng(seed)
    if base_demands is None:
        base_demands = [50 + 10*i for i in range(n_products)]
    # monthly seasonality (period 365)
    t = np.arange(days)
    demand = np.zeros((days, n_products, n_warehouses), dtype=float)
    for p in range(n_products):
        base = base_demands[p]
        # seasonal component
        seasonal = seasonal_strength * base * (1 + 0.5*np.sin(2*np.pi*t/365 + p))
        # trend (small)
        trend = 0.0002 * t * base
        # AR(1) component per warehouse
        for w in range(n_warehouses):
            ar = 0.0
            phi = 0.6 + 0.05*w  # slightly different autocorrelation per warehouse
            for day in range(days):
                shock = rng.normal(0, noise_std)
                ar = phi*ar + shock
                raw = base + seasonal[day] + trend[day] + ar
                # occasional demand shocks
                if rng.random() < 0.002:
                    raw += base * rng.uniform(1.0, 3.0)
                demand[day, p, w] = max(0.0, raw)
    # add small gaussian
    demand += rng.normal(0, 1.0, size=demand.shape)
    demand = np.round(np.clip(demand, 0, None)).astype(int)
    return demand

if __name__ == "__main__":
    # quick demo generator
    ds = generate_demand_series(n_products=2, n_warehouses=3, days=365*12, seed=0)
    print("Generated demand shape:", ds.shape)
