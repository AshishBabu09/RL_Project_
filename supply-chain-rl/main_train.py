"""
main_train.py
Entrypoint to train the TD3 agent on the supply chain environment.

Usage:
python main_train.py --config config/hyperparams.yaml
"""

import argparse
import yaml
import os
import numpy as np
from data.synthetic_generator import generate_demand_series
from environment.supply_chain_env import SupplyChainEnv
from rl.trainer import Trainer

def load_cfg(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def main(config_path):
    cfg = load_cfg(config_path)
    env_cfg = cfg['env']
    days = env_cfg.get('timestep_per_year', 365) * 12  # 12 years of daily data
    demand = generate_demand_series(n_products=env_cfg['n_products'],
                                    n_warehouses=env_cfg['n_warehouses'],
                                    days=days, seed=env_cfg.get('seed', 42))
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
    trainer = Trainer(env, cfg)
    results = trainer.run()
    print("Training finished. Saved model:", results['final_model'])
    print("Rewards per logged episode (year):", results['rewards'])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config/hyperparams.yaml')
    args = parser.parse_args()
    main(args.config)
