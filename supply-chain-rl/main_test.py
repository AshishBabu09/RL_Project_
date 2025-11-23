"""
main_test.py
Load a saved model and run evaluation episodes to generate profit analysis and plots.

Usage:
python main_test.py --config config/hyperparams.yaml --model models/td3_latest.pt
"""

import argparse
import yaml
import numpy as np
import torch
from data.synthetic_generator import generate_demand_series
from environment.supply_chain_env import SupplyChainEnv
from rl.td3_agent import TD3Agent
from evaluation.profit_analysis import evaluate_policy

def load_cfg(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def main(config_path, model_path):
    cfg = load_cfg(config_path)
    env_cfg = cfg['env']
    days = env_cfg.get('timestep_per_year', 365) * 2  # evaluate on 2 years
    demand = generate_demand_series(n_products=env_cfg['n_products'],
                                    n_warehouses=env_cfg['n_warehouses'],
                                    days=days, seed=env_cfg.get('seed', 999))
    env = SupplyChainEnv(demand_array=demand,
                         n_products=env_cfg['n_products'],
                         n_warehouses=env_cfg['n_warehouses'],
                         demand_history=env_cfg['demand_history'],
                         max_factory_capacity=env_cfg['max_factory_capacity'],
                         max_warehouse_capacity=env_cfg['max_warehouse_capacity'],
                         price_per_product=cfg['rewards']['price_per_product'],
                         production_cost_per_unit=cfg['rewards']['production_cost_per_unit'],
                         holding_cost_per_unit=cfg['rewards']['holding_cost_per_unit'],
                         transport_cost_per_unit_per_km=cfg['rewards']['transport_cost_per_unit_per_km'],
                         stockout_penalty_per_unit=cfg['rewards']['stockout_penalty_per_unit'],
                         seed=env_cfg.get('seed', 42))
    # load agent
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    agent = TD3Agent(obs_dim, act_dim)
    agent.load(model_path)
    evaluate_policy(agent, env, num_days=days)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config/hyperparams.yaml')
    parser.add_argument('--model', required=True)
    args = parser.parse_args()
    main(args.config, args.model)
