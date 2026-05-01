"""
Part D: Hyperparameter Experiments
Tests different hyperparameter configurations and compares results
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from part_c import train_dqn, evaluate_agent


def run_experiments(output_dir='outputs/part_d'):
    """
    Run hyperparameter experiments with different configurations
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Define configurations to test
    configs = [
        {
            'name': 'Config 1: Baseline (Default)',
            'params': {
                'num_episodes': 800,
                'learning_rate': 5e-4,
                'batch_size': 64,
                'epsilon_decay': 0.995,
                'target_update_freq': 10,
            }
        },
        {
            'name': 'Config 2: Low Learning Rate',
            'params': {
                'num_episodes': 800,
                'learning_rate': 1e-4,
                'batch_size': 64,
                'epsilon_decay': 0.995,
                'target_update_freq': 10,
            }
        },
        {
            'name': 'Config 3: High Learning Rate',
            'params': {
                'num_episodes': 800,
                'learning_rate': 1e-3,
                'batch_size': 64,
                'epsilon_decay': 0.995,
                'target_update_freq': 10,
            }
        },
        {
            'name': 'Config 4: Large Batch Size',
            'params': {
                'num_episodes': 800,
                'learning_rate': 5e-4,
                'batch_size': 128,
                'epsilon_decay': 0.995,
                'target_update_freq': 10,
            }
        },
        {
            'name': 'Config 5: Fast Epsilon Decay',
            'params': {
                'num_episodes': 800,
                'learning_rate': 5e-4,
                'batch_size': 64,
                'epsilon_decay': 0.99,
                'target_update_freq': 10,
            }
        },
        {
            'name': 'Config 6: Frequent Target Updates',
            'params': {
                'num_episodes': 800,
                'learning_rate': 5e-4,
                'batch_size': 64,
                'epsilon_decay': 0.995,
                'target_update_freq': 5,
            }
        },
    ]
    
    print("\n" + "="*70)
    print("Part D: Hyperparameter Experiments")
    print("="*70 + "\n")
    
    results = {}
    
    for config in configs:
        print(f"Testing: {config['name']}")
        
        try:
            agent, metrics = train_dqn(**config['params'])
            test_stats = evaluate_agent(agent, num_episodes=100)
            
            results[config['name']] = {
                'metrics': metrics,
                'test_stats': test_stats,
                'params': config['params']
            }
            
        except Exception as e:
            print(f"Error in {config['name']}: {e}")
            continue
    
    # Generate comparison plots
    plot_comparison_results(results, output_dir)
    
    # Generate comparison table
    generate_comparison_table(results, output_dir)
    
    print(f"\n{'='*70}")
    print("Experiments completed! Results saved to:", output_dir)
    print(f"{'='*70}\n")
    
    return results


def plot_comparison_results(results, output_dir):
    """
    Generate comparison plots for different configurations
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Hyperparameter Comparison - LunarLander-v3', fontsize=16, fontweight='bold')
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    
    # Plot 1: Training Reward Curves
    ax = axes[0, 0]
    for (name, result), color in zip(results.items(), colors):
        rewards = result['metrics']['episode_rewards']
        episodes = range(len(rewards))
        ax.plot(episodes, rewards, alpha=0.3, color=color, label=name)
        # Moving average
        if len(rewards) >= 20:
            ma = np.convolve(rewards, np.ones(20)/20, mode='valid')
            ax.plot(range(19, len(rewards)), ma, color=color, linewidth=2, alpha=0.8)
    
    ax.axhline(200, color='green', linestyle='--', alpha=0.7, label='Solved (200)')
    ax.set_xlabel('Episode', fontsize=11)
    ax.set_ylabel('Reward', fontsize=11)
    ax.set_title('Training Reward Curves (with MA-20)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Final Test Performance
    ax = axes[0, 1]
    config_names = list(results.keys())
    test_rewards = [results[name]['test_stats']['mean_reward'] for name in config_names]
    test_stds = [results[name]['test_stats']['std_reward'] for name in config_names]
    
    x_pos = np.arange(len(config_names))
    ax.bar(x_pos, test_rewards, yerr=test_stds, capsize=5, alpha=0.7, color=colors)
    ax.axhline(200, color='green', linestyle='--', alpha=0.7, linewidth=2, label='Target (200)')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([name.split(':')[0] for name in config_names], rotation=45, ha='right')
    ax.set_ylabel('Mean Test Reward', fontsize=11)
    ax.set_title('Final Test Performance', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Plot 3: Success Rates
    ax = axes[1, 0]
    success_rates = [results[name]['test_stats']['success_rate'] * 100 for name in config_names]
    ax.bar(x_pos, success_rates, alpha=0.7, color=colors)
    ax.axhline(100, color='green', linestyle='--', alpha=0.7, linewidth=2, label='Perfect (100%)')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([name.split(':')[0] for name in config_names], rotation=45, ha='right')
    ax.set_ylabel('Success Rate (%)', fontsize=11)
    ax.set_ylim([0, 110])
    ax.set_title('Test Success Rate (reward > 200)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: Training Loss
    ax = axes[1, 1]
    for (name, result), color in zip(results.items(), colors):
        losses = result['metrics']['avg_losses']
        valid_losses = [l for l in losses if not np.isnan(l)]
        if valid_losses:
            episodes = range(len(losses))
            ax.plot(episodes, losses, alpha=0.3, color=color, label=name)
    
    ax.set_xlabel('Episode', fontsize=11)
    ax.set_ylabel('Loss', fontsize=11)
    ax.set_title('Training Loss Over Time', fontsize=12, fontweight='bold')
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'hyperparameter_comparison.png'), dpi=150, bbox_inches='tight')
    print(f"Comparison plot saved to {output_dir}/hyperparameter_comparison.png")
    plt.close()


def generate_comparison_table(results, output_dir):
    """
    Generate a comparison table as text and CSV
    """
    config_names = list(results.keys())
    
    # Print table to console
    print("\n" + "="*120)
    print("HYPERPARAMETER COMPARISON TABLE")
    print("="*120)
    print(f"{'Config':<30} {'Test Reward':<20} {'Success Rate':<15} {'Solved During Training':<25} {'Eval Solved':<15}")
    print("-"*120)
    
    for name in config_names:
        result = results[name]
        test_reward = result['test_stats']['mean_reward']
        success_rate = result['test_stats']['success_rate'] * 100
        
        solved_at = result['metrics']['solved_at']
        training_solved = f"Episode {solved_at}" if solved_at is not None else "No"
        eval_solved = "Yes" if test_reward >= 200 else "No"
        print(f"{name:<30} {test_reward:>8.2f} ± {result['test_stats']['std_reward']:>5.2f}    "
            f"{success_rate:>6.1f}%          {training_solved:>20} {eval_solved:>15}")
    
    print("="*120 + "\n")
    
    # Save to text file
    with open(os.path.join(output_dir, 'comparison_results.txt'), 'w') as f:
        f.write("="*120 + "\n")
        f.write("HYPERPARAMETER COMPARISON TABLE\n")
        f.write("="*120 + "\n")
        f.write(f"{'Config':<30} {'Test Reward':<20} {'Success Rate':<15} {'Solved During Training':<25} {'Eval Solved':<15}\n")
        f.write("-"*120 + "\n")
        
        for name in config_names:
            result = results[name]
            test_reward = result['test_stats']['mean_reward']
            success_rate = result['test_stats']['success_rate'] * 100
            solved_at = result['metrics']['solved_at']
            training_solved = f"Episode {solved_at}" if solved_at is not None else "No"
            eval_solved = "Yes" if test_reward >= 200 else "No"
            f.write(f"{name:<30} {test_reward:>8.2f} ± {result['test_stats']['std_reward']:>5.2f}    "
                f"{success_rate:>6.1f}%          {training_solved:>20} {eval_solved:>15}")
        
        f.write("="*120 + "\n")
    
    print(f"Comparison table saved to {output_dir}/comparison_results.txt")
