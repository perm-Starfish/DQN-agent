"""
Part A: Environment Setup and Random Baseline
Implements random policy baseline for LunarLander-v3
"""

import gymnasium as gym
import numpy as np
import os
import utils


def run_random_baseline(num_episodes=100, output_dir='outputs/part_a'):
    """
    Run random policy baseline and collect statistics
    
    Args:
        num_episodes: number of episodes to run
        output_dir: directory to save results
    
    Returns:
        stats: dict containing baseline statistics
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f'{output_dir}/videos', exist_ok=True)
    
    env = gym.make('LunarLander-v3')
    
    episode_rewards = []
    episode_lengths = []
    
    print("="*70)
    print(f"Running Random Policy Baseline - {num_episodes} episodes")
    print("="*70)
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            # Random action
            action = env.action_space.sample()
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            episode_length += 1
            done = terminated or truncated
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        if (episode + 1) % 20 == 0:
            print(f"  Episode {episode+1:3d}: reward = {episode_reward:7.2f}, length = {episode_length}")
    
    env.close()
    
    # Calculate statistics
    stats = {
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths,
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'min_reward': np.min(episode_rewards),
        'max_reward': np.max(episode_rewards),
        'mean_length': np.mean(episode_lengths),
        'success_rate': sum(1 for r in episode_rewards if r > 200) / num_episodes
    }
    
    # Print statistics
    utils.print_stats(stats)
    
    # Save plots
    plot_path = utils.plot_baseline(stats, os.path.join(output_dir, 'baseline_stats.png'))
    print(f"Baseline plot saved to {plot_path}\n")
    
    return stats


def record_random_episodes(num_episodes=5, output_dir='outputs/part_a/videos'):
    """
    Record random policy episodes as GIFs
    """
    os.makedirs(output_dir, exist_ok=True)
    
    policy_fn = lambda s: gym.make('LunarLander-v3').action_space.sample()
    utils.record_episodes(num_episodes, output_dir, policy_fn)
    
    print(f"Random policy episodes recorded to {output_dir}\n")
