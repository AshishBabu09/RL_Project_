"""
profit_analysis.py

Run a deterministic rollout with the policy and compute profit & service metrics.

Provides evaluate_policy(agent, env, num_days) -> prints and plots results.
"""

import numpy as np
from .visualize_results import plot_profit_components
import os

def evaluate_policy(agent, env, num_days=365*2):
    """
    Evaluate the trained agent over num_days.
    Returns profit components and generates visualizations.
    """
    obs = env.reset()
    revenues = []
    production_costs = []
    holding_costs = []
    transport_costs = []
    stockout_penalties = []
    fulfilled = []
    
    for day in range(num_days):
        action = agent.select_action(obs, noise=0.0)
        next_obs, reward, done, info = env.step(action)
        obs = next_obs
        
        revenues.append(info['revenue'])
        production_costs.append(info['production_cost'])
        holding_costs.append(info['holding_cost'])
        transport_costs.append(info['transport_cost'])
        stockout_penalties.append(info['stockout_penalty'])
        fulfilled.append(info['fulfilled_total'])
    
    profit = np.array(revenues) - (np.array(production_costs) + np.array(holding_costs) + 
                                   np.array(transport_costs) + np.array(stockout_penalties))
    
    ts = {
        "revenue": revenues,
        "production_cost": production_costs,
        "holding_cost": holding_costs,
        "transport_cost": transport_costs,
        "stockout_penalty": stockout_penalties,
        "profit": profit
    }
    
    # Generate visualization
    os.makedirs("results", exist_ok=True)
    save_path = os.path.join("results", "eval_components.png")
    plot_profit_components(ts, labels=["revenue","production_cost","holding_cost","transport_cost","stockout_penalty","profit"], 
                          save_path=save_path)
    
    # Print summary statistics
    print("\n" + "="*70)
    print("EVALUATION RESULTS (730 Days)")
    print("="*70)
    print(f"Total Revenue:              ${np.sum(revenues):>15,.2f}")
    print(f"Total Production Cost:      ${np.sum(production_costs):>15,.2f}")
    print(f"Total Holding Cost:         ${np.sum(holding_costs):>15,.2f}")
    print(f"Total Transport Cost:       ${np.sum(transport_costs):>15,.2f}")
    print(f"Total Stockout Penalty:     ${np.sum(stockout_penalties):>15,.2f}")
    print("-"*70)
    total_costs = np.sum(production_costs) + np.sum(holding_costs) + np.sum(transport_costs) + np.sum(stockout_penalties)
    print(f"Total Costs:                ${total_costs:>15,.2f}")
    print(f"Total Profit:               ${np.sum(profit):>15,.2f}")
    print(f"Average Daily Profit:       ${np.mean(profit):>15,.2f}")
    print(f"Average Daily Service Rate: {np.mean(fulfilled):>15,.2f}")
    print("="*70 + "\n")
    
    return ts
