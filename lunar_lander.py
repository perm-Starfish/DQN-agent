"""
Orchestrates Part A, B, C, D
"""

import sys
import argparse
from part_a import run_random_baseline, record_random_episodes
from part_c import train_dqn, evaluate_agent, analyze_training, record_test_episodes
from part_d import run_experiments


def main(args):
    """Main execution function"""
    
    # Part A: Random Baseline
    if args.part in ['a', 'all']:
        print("\n[Part A] Running Random Policy Baseline...")
        baseline_stats = run_random_baseline(num_episodes=100)
        record_random_episodes(num_episodes=5)
        print("Part A completed!\n")
    
    # Part B + C: DQN Training & Evaluation
    if args.part in ['bc', 'all']:
        print("\n[Part B+C] Training DQN Agent & Evaluation...")
        
        # Train
        agent, metrics = train_dqn(
            num_episodes=args.episodes,
            learning_rate=args.lr,
            batch_size=args.batch,
            epsilon_decay=args.epsilon_decay,
            target_update_freq=args.target_update_freq
        )
        
        # Evaluate
        test_results = evaluate_agent(agent, num_episodes=100)
        
        # Analyze
        analyze_training(metrics)
        
        # Record test videos
        record_test_episodes(agent, num_episodes=5)
        
        print("Part B+C completed!\n")
    
    # Part D: Hyperparameter Experiments
    if args.part in ['d', 'all']:
        print("\n[Part D] Running Hyperparameter Experiments...")
        experiment_results = run_experiments()
        print("Part D completed!\n")
    
    print("\n" + "="*70)
    print("All selected tasks completed!")
    print(f"Results saved to: outputs/")
    print("="*70 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Lunar Lander DQN Assignment')
    
    # Which parts to run
    parser.add_argument('--part', type=str, default='all',
                       choices=['a', 'bc', 'd', 'all'],
                       help='Which parts to run: a (baseline), bc (training), d (experiments), all')
    
    # Training hyperparameters
    parser.add_argument('--episodes', type=int, default=800,
                       help='Number of training episodes')
    parser.add_argument('--lr', type=float, default=5e-4,
                       help='Learning rate')
    parser.add_argument('--batch', type=int, default=64,
                       help='Batch size')
    parser.add_argument('--epsilon-decay', type=float, default=0.995,
                       help='Epsilon decay rate')
    parser.add_argument('--target-update-freq', type=int, default=10,
                       help='Target network update frequency')
    
    args = parser.parse_args()
    main(args)