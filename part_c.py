"""
Part C: Training, Evaluation, and Analysis
Main training loop and performance evaluation
"""

import gymnasium as gym
import numpy as np
import torch
import matplotlib.pyplot as plt
import os
from part_b import DQNAgent
import utils


def train_dqn(num_episodes=800, 
              learning_rate=5e-4,
              gamma=0.99,
              epsilon_start=1.0,
              epsilon_end=0.01,
              epsilon_decay=0.995,
              batch_size=64,
              buffer_size=10000,
              target_update_freq=10,
              save_freq=100,
              checkpoint_dir='outputs/models'):
    """
    Train DQN agent on LunarLander-v3
    
    Returns:
        agent: trained DQNAgent
        metrics: dict containing training metrics
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    env = gym.make('LunarLander-v3')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # Initialize agent
    agent = DQNAgent(state_dim, action_dim, 
                     lr=learning_rate, 
                     gamma=gamma,
                     buffer_size=buffer_size)
    
    # Training variables
    epsilon = epsilon_start
    rewards_history = []
    avg_losses = []
    epsilons = []
    mean_q_values = []
    solved_at = None
    
    print("="*70)
    print(f"Training DQN Agent")
    print(f"Episodes: {num_episodes}, LR: {learning_rate}, Batch: {batch_size}")
    print("="*70)
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        episode_loss = []
        episode_q_values = []
        done = False
        
        while not done:
            # Select action using epsilon-greedy
            action = agent.select_action(state, epsilon)
            
            # Take action in environment
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Store experience in replay buffer
            agent.replay_buffer.add(state, action, reward, next_state, done)
            
            # Train agent if buffer has enough samples
            loss = agent.train_step(batch_size)
            episode_loss.append(loss)
            
            # Record Q-values for analysis
            with torch.no_grad():
                q_vals = agent.q_network(torch.FloatTensor(state).unsqueeze(0))
                episode_q_values.append(q_vals.max().item())
            
            episode_reward += reward
            state = next_state
        
        # Update target network periodically
        if (episode + 1) % target_update_freq == 0:
            agent.update_target_network()
        
        # Decay epsilon
        epsilon = max(epsilon_end, epsilon * epsilon_decay)
        
        # Track and log statistics
        rewards_history.append(episode_reward)
        avg_losses.append(np.nanmean(episode_loss) if episode_loss else float('nan'))
        epsilons.append(epsilon)
        mean_q_values.append(np.mean(episode_q_values) if episode_q_values else float('nan'))
        
        # Check if solved (average reward > 200 over 100 episodes)
        if len(rewards_history) >= 100:
            last_100_avg = np.mean(rewards_history[-100:])
            if last_100_avg > 200 and solved_at is None:
                solved_at = episode
                print(f"✓ Environment solved at episode {episode}!")
        
        # Save checkpoint periodically
        if (episode + 1) % save_freq == 0:
            agent.save(os.path.join(checkpoint_dir, f'agent_ep{episode+1}.pt'))
        
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(rewards_history[-50:])
            print(f"Episode {episode+1:4d}, Reward: {episode_reward:7.2f}, "
                  f"Avg50: {avg_reward:7.2f}, Loss: {avg_losses[-1]:7.4f}, Eps: {epsilon:.3f}")
    
    env.close()
    
    # Save final model
    agent.save(os.path.join(checkpoint_dir, 'agent_final.pt'))
    
    metrics = {
        'episode_rewards': rewards_history,
        'avg_losses': avg_losses,
        'epsilons': epsilons,
        'mean_q_values': mean_q_values,
        'solved_at': solved_at,
        'agent': agent
    }
    
    return agent, metrics


def evaluate_agent(agent, num_episodes=100):
    """
    Evaluate trained agent (no exploration, epsilon=0)
    
    Returns:
        dict with evaluation metrics
    """
    env = gym.make('LunarLander-v3')
    test_rewards = []
    success_count = 0
    
    print("\n" + "="*70)
    print(f"Evaluating Agent (no exploration) - {num_episodes} episodes")
    print("="*70)
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            # Use greedy policy (epsilon=0)
            action = agent.select_action(state, epsilon=0.0)
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            done = terminated or truncated
        
        test_rewards.append(episode_reward)
        if episode_reward > 200:
            success_count += 1
        
        if (episode + 1) % 20 == 0:
            print(f"  Eval episode {episode+1:3d}: reward = {episode_reward:7.2f}")
    
    env.close()
    
    test_results = {
        'mean_reward': np.mean(test_rewards),
        'std_reward': np.std(test_rewards),
        'min_reward': np.min(test_rewards),
        'max_reward': np.max(test_rewards),
        'success_rate': success_count / num_episodes,
        'rewards': test_rewards
    }
    
    print(f"\nTest Results:")
    print(f"  Mean Reward:   {test_results['mean_reward']:7.2f} ± {test_results['std_reward']:.2f}")
    print(f"  Min / Max:     {test_results['min_reward']:7.2f} / {test_results['max_reward']:.2f}")
    print(f"  Success Rate:  {test_results['success_rate']*100:6.1f}%")
    print("="*70 + "\n")
    
    return test_results


def analyze_training(metrics, output_dir='outputs/part_c'):
    """
    Generate training analysis plots
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Call utils function to plot training curves
    utils.plot_training_curves(metrics, output_dir)
    print(f"Training curves saved to {output_dir}/training_curves.png")
    
    return output_dir


def record_test_episodes(agent, num_episodes=5, output_dir='outputs/part_c/test_videos'):
    """
    Record test episodes as GIFs
    """
    os.makedirs(output_dir, exist_ok=True)
    
    policy_fn = lambda s: agent.select_action(s, epsilon=0.0)
    utils.record_episodes(num_episodes, output_dir, policy_fn)
    
    print(f"Test episodes recorded to {output_dir}")
