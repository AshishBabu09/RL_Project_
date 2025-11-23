"""
visualize_results.py
Plot training rewards and evaluation results with clear, focused visualizations.
"""

import matplotlib.pyplot as plt
import os
import numpy as np
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = '#f8f9fa'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.linewidth'] = 1.5

def plot_training_rewards(rewards, save_path=None):
    """
    rewards: list of per-episode (per-year) cumulative rewards
    Creates a clean training visualization with 2 subplots
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Training Progress', fontsize=14, fontweight='bold', y=0.98)
    
    # Plot 1: Raw rewards
    ax1 = axes[0]
    ax1.plot(rewards, linewidth=2.5, color='#2E86AB', marker='o', markersize=4, label='Episode Reward')
    ax1.set_xlabel('Episode (Year)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Cumulative Reward', fontsize=12, fontweight='bold')
    ax1.set_title('Raw Training Rewards', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(fontsize=10)
    
    # Plot 2: Moving average
    ax2 = axes[1]
    window = min(5, len(rewards) // 4)
    moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
    ax2.plot(rewards, linewidth=1.5, color='#A23B72', alpha=0.5, label='Raw Rewards', linestyle='--')
    ax2.plot(range(window-1, len(rewards)), moving_avg, linewidth=3, color='#F18F01', label=f'{window}-Episode Moving Avg')
    ax2.fill_between(range(window-1, len(rewards)), moving_avg, alpha=0.2, color='#F18F01')
    ax2.set_xlabel('Episode (Year)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Cumulative Reward', fontsize=12, fontweight='bold')
    ax2.set_title('Smoothed Training Progress', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(fontsize=10)
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.show()


def plot_profit_components(time_series, labels, save_path=None):
    """
    time_series: dict of arrays for revenue, costs, profit etc
    labels: order of plotting
    Only one figure with 3 subplots (Line + Line + Bar chart)
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Evaluation Results - Key Performance Metrics (730 Days)', fontsize=14, fontweight='bold', y=0.98)

    # Subplot 1: Revenue vs Total Costs (Line Chart)
    ax1 = axes[0]
    total_costs = (np.array(time_series['production_cost']) +
                   np.array(time_series['holding_cost']) +
                   np.array(time_series['transport_cost']) +
                   np.array(time_series['stockout_penalty']))
    days = np.arange(len(time_series['revenue']))
    ax1.plot(days, time_series['revenue'], linewidth=2.5, color='#06A77D', label='Revenue', marker='o', markersize=3, alpha=0.8)
    ax1.plot(days, total_costs, linewidth=2.5, color='#D62828', label='Total Costs', marker='s', markersize=3, alpha=0.8)
    ax1.fill_between(days, time_series['revenue'], total_costs, where=(np.array(time_series['revenue']) >= total_costs),
                      alpha=0.2, color='#06A77D', label='Profit Zone')
    ax1.set_xlabel('Day', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Amount ($)', fontsize=11, fontweight='bold')
    ax1.set_title('Revenue vs Total Costs', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10, loc='upper left')
    ax1.grid(True, alpha=0.3, linestyle='--')

    # Subplot 2: Daily Profit Trend (Line Chart)
    ax2 = axes[1]
    profit = np.array(time_series['profit'])
    ax2.plot(days, profit, linewidth=2.5, color='#1F77B4', label='Daily Profit', marker='o', markersize=3, alpha=0.8)
    ax2.axhline(y=np.mean(profit), color='#FF7F0E', linestyle='--', linewidth=2.5, label=f'Mean: ${np.mean(profit):.2f}', alpha=0.8)
    ax2.fill_between(days, profit, np.mean(profit), where=(profit >= np.mean(profit)),
                      alpha=0.2, color='#1F77B4', label='Above Average')
    ax2.fill_between(days, profit, np.mean(profit), where=(profit < np.mean(profit)),
                      alpha=0.2, color='#D62828', label='Below Average')
    ax2.set_xlabel('Day', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Daily Profit ($)', fontsize=11, fontweight='bold')
    ax2.set_title('Daily Profit Analysis', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10, loc='upper left')
    ax2.grid(True, alpha=0.3, linestyle='--')

    # Subplot 3: Cost Breakdown (Bar Chart)
    ax3 = axes[2]
    cost_labels = ['Production\nCost', 'Holding\nCost', 'Transport\nCost', 'Stockout\nPenalty']
    cost_values = [
        np.sum(time_series['production_cost']),
        np.sum(time_series['holding_cost']),
        np.sum(time_series['transport_cost']),
        np.sum(time_series['stockout_penalty'])
    ]
    colors = ['#E74C3C', '#F39C12', '#3498DB', '#9B59B6']
    bars = ax3.bar(cost_labels, cost_values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    for bar, value in zip(bars, cost_values):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'${value:.2f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax3.set_ylabel('Total Cost ($)', fontsize=11, fontweight='bold')
    ax3.set_title('Cost Distribution Breakdown', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y', linestyle='--')

    # Add summary statistics
    total_revenue = np.sum(time_series['revenue'])
    total_costs_sum = np.sum(total_costs)
    total_profit = np.sum(profit)
    fig.text(0.5, 0.02,
             f'Total Revenue: ${total_revenue:.2f} | Total Costs: ${total_costs_sum:.2f} | Total Profit: ${total_profit:.2f}',
             ha='center', fontsize=11, fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='#E8F4F8', alpha=0.8))

    plt.tight_layout(rect=[0, 0.05, 1, 0.96])
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.show()
