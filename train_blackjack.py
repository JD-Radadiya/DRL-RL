"""
Blackjack DQN Training Script

Train a DQN agent to play Blackjack using the custom environment.
This script handles training, evaluation, and checkpointing.
"""

import numpy as np
import os
import matplotlib.pyplot as plt
from typing import List
import torch

from dqn_agent import DQNAgent
from blackjack_env import BlackjackEnv


# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Training configuration parameters."""
    
    # Multi-player configuration
    NUM_PLAYERS = 3             # Number of players (1 for single-player, 2+ for multi-player)
    NUM_DECKS = 6               # Number of decks (6 for card counting to be effective)
    ROUNDS_PER_GAME = 5         # Rounds per game
    
    # Dealer configuration
    DEALER_CHECKPOINT = './checkpoints/best_model.pt'  # Path to dealer checkpoint (if exists)
    USE_DEALER_AI = False       # Use AI dealer (if False, uses fixed strategy)
    
    # Training parameters
    NUM_EPISODES = 200000       # Increased for card counting (was 100000)
    EVAL_EVERY = 10000          # Evaluate every N episodes
    EVAL_EPISODES = 2000        # Number of episodes for evaluation (increased for accuracy)
    LOG_EVERY = 100             # Log progress every N episodes
    
    # Enhanced logging
    ENABLE_DETAILED_LOGGING = False  # Enable detailed per-round/game logging
    
    # DQN Agent parameters
    REPLAY_MEMORY_SIZE = 50000
    REPLAY_MEMORY_INIT_SIZE = 1000
    UPDATE_TARGET_EVERY = 1000
    DISCOUNT_FACTOR = 0.99
    EPSILON_START = 1.0
    EPSILON_END = 0.05
    EPSILON_DECAY_STEPS = 100000  # Longer exploration for card counting (was 50000)
    BATCH_SIZE = 32
    LEARNING_RATE = 0.0001
    
    # Network architecture
    # State size with card counting:
    #   Single-player: 11 features (7 base + 4 counting)
    #   Multi-player (N): 11 + 2*(N-1) features
    MLP_LAYERS = [1024, 512, 256, 128]  # Larger network for card counting features (was [128, 128, 64])
    
    # Training frequency
    TRAIN_EVERY = 1
    
    # Checkpointing
    CHECKPOINT_DIR = './checkpoints'
    SAVE_EVERY = 10000
    
    # Plotting
    PLOT_DIR = './plots'


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def create_agent(env: BlackjackEnv, config: Config) -> DQNAgent:
    """
    Create and initialize DQN agent.
    
    Args:
        env: Blackjack environment
        config: Configuration object
    
    Returns:
        Initialized DQN agent
    """
    # Get state shape from environment
    sample_state = env.reset()
    state_shape = sample_state['obs'].shape
    
    print(f"\n{'='*60}")
    print("Agent Configuration")
    print(f"{'='*60}")
    print(f"Number of players: {config.NUM_PLAYERS}")
    print(f"Number of decks: {config.NUM_DECKS}")
    print(f"Rounds per game: {config.ROUNDS_PER_GAME}")
    print(f"State shape: {state_shape}")
    print(f"Number of actions: 4 (hit, stand, split, double)")
    print(f"Network architecture: {config.MLP_LAYERS}")
    print(f"Replay memory size: {config.REPLAY_MEMORY_SIZE}")
    print(f"Batch size: {config.BATCH_SIZE}")
    print(f"Learning rate: {config.LEARNING_RATE}")
    print(f"Epsilon decay: {config.EPSILON_START} → {config.EPSILON_END} over {config.EPSILON_DECAY_STEPS} steps")
    if config.NUM_PLAYERS > 1:
        print(f"Multi-player mode: All {config.NUM_PLAYERS} players share same DQN model")
    print(f"{'='*60}\n")
    
    # Create agent
    agent = DQNAgent(
        replay_memory_size=config.REPLAY_MEMORY_SIZE,
        replay_memory_init_size=config.REPLAY_MEMORY_INIT_SIZE,
        update_target_estimator_every=config.UPDATE_TARGET_EVERY,
        discount_factor=config.DISCOUNT_FACTOR,
        epsilon_start=config.EPSILON_START,
        epsilon_end=config.EPSILON_END,
        epsilon_decay_steps=config.EPSILON_DECAY_STEPS,
        batch_size=config.BATCH_SIZE,
        num_actions=4,  # hit, stand, split, double
        state_shape=state_shape,
        train_every=config.TRAIN_EVERY,
        mlp_layers=config.MLP_LAYERS,
        learning_rate=config.LEARNING_RATE,
        device=None,  # Auto-detect
        save_path=config.CHECKPOINT_DIR,
        save_every=config.SAVE_EVERY
    )
    
    return agent


def evaluate_agent(agent: DQNAgent, env: BlackjackEnv, num_episodes: int) -> dict:
    """
    Evaluate agent performance.
    
    Args:
        agent: Trained DQN agent
        env: Blackjack environment
        num_episodes: Number of episodes to evaluate
    
    Returns:
        Dictionary with evaluation metrics
    """
    eval_rewards = []
    action_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    result_counts = {}
    
    for _ in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            # Use eval_step for pure exploitation (no exploration)
            action, info = agent.eval_step(state)
            action_counts[action] += 1
            
            next_state, reward, done, step_info = env.step(action)
            state = next_state
            episode_reward += reward
            
            # Track results
            if done:
                result = step_info.get('result', 'unknown')
                result_counts[result] = result_counts.get(result, 0) + 1
        
        eval_rewards.append(episode_reward)
    
    # Calculate metrics
    total_actions = sum(action_counts.values())
    
    metrics = {
        'avg_reward': np.mean(eval_rewards),
        'std_reward': np.std(eval_rewards),
        'win_rate': np.mean([r > 0 for r in eval_rewards]),
        'lose_rate': np.mean([r < 0 for r in eval_rewards]),
        'draw_rate': np.mean([r == 0 for r in eval_rewards]),
        'action_distribution': {
            'hit': action_counts[0] / total_actions,
            'stand': action_counts[1] / total_actions,
            'split': action_counts[2] / total_actions,
            'double': action_counts[3] / total_actions
        },
        'result_counts': result_counts
    }
    
    return metrics


def print_evaluation(episode: int, metrics: dict):
    """
    Print evaluation results.
    
    Args:
        episode: Current episode number
        metrics: Evaluation metrics dictionary
    """
    print(f"\n{'='*60}")
    print(f"EVALUATION at Episode {episode}")
    print(f"{'='*60}")
    print(f"Average Reward: {metrics['avg_reward']:+.3f} ± {metrics['std_reward']:.3f}")
    print(f"Win Rate:  {metrics['win_rate']:.1%}")
    print(f"Lose Rate: {metrics['lose_rate']:.1%}")
    print(f"Draw Rate: {metrics['draw_rate']:.1%}")
    print(f"\nAction Distribution:")
    print(f"  Hit:    {metrics['action_distribution']['hit']:.1%}")
    print(f"  Stand:  {metrics['action_distribution']['stand']:.1%}")
    print(f"  Split:  {metrics['action_distribution']['split']:.1%}")
    print(f"  Double: {metrics['action_distribution']['double']:.1%}")
    print(f"\nTop Results:")
    sorted_results = sorted(metrics['result_counts'].items(), key=lambda x: x[1], reverse=True)
    for result, count in sorted_results[:5]:
        print(f"  {result}: {count}")
    print(f"{'='*60}\n")


def plot_training_progress(
    episode_rewards: List[float],
    eval_episodes: List[int],
    eval_rewards: List[float],
    eval_win_rates: List[float],
    save_path: str
):
    """
    Plot training progress.
    
    Args:
        episode_rewards: Reward for each training episode
        eval_episodes: Episode numbers where evaluation occurred
        eval_rewards: Average reward at each evaluation
        eval_win_rates: Win rate at each evaluation
        save_path: Path to save plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Training rewards (smoothed)
    window = 1000
    if len(episode_rewards) > window:
        smoothed = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
        axes[0, 0].plot(smoothed, alpha=0.8)
        axes[0, 0].set_title(f'Training Rewards (smoothed, window={window})')
    else:
        axes[0, 0].plot(episode_rewards, alpha=0.6)
        axes[0, 0].set_title('Training Rewards')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Evaluation rewards
    axes[0, 1].plot(eval_episodes, eval_rewards, marker='o', linewidth=2)
    axes[0, 1].set_title('Evaluation Average Reward')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Average Reward')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].axhline(y=0, color='r', linestyle='--', alpha=0.5)
    
    # Plot 3: Win rate
    axes[1, 0].plot(eval_episodes, eval_win_rates, marker='o', color='green', linewidth=2)
    axes[1, 0].set_title('Evaluation Win Rate')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Win Rate')
    axes[1, 0].set_ylim([0, 1])
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Recent performance histogram
    if len(episode_rewards) > 1000:
        recent_rewards = episode_rewards[-10000:]
        axes[1, 1].hist(recent_rewards, bins=50, alpha=0.7, edgecolor='black')
        axes[1, 1].set_title('Recent Reward Distribution (last 10k episodes)')
        axes[1, 1].set_xlabel('Reward')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].axvline(x=0, color='r', linestyle='--', alpha=0.5)
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Plot saved to {save_path}")


# ============================================================================
# MAIN TRAINING LOOP
# ============================================================================

def train():
    """Main training function."""
    
    config = Config()
    
    # Create directories
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.PLOT_DIR, exist_ok=True)
    
    # Initialize environment and agent
    env = BlackjackEnv(
        num_decks=config.NUM_DECKS,
        num_players=config.NUM_PLAYERS,
        rounds_per_game=config.ROUNDS_PER_GAME
    )
    agent = create_agent(env, config)
    
    # Initialize logger if detailed logging enabled
    game_logger = None
    if config.ENABLE_DETAILED_LOGGING:
        from game_logger import GameLogger
        game_logger = GameLogger(num_players=config.NUM_PLAYERS)
    
    # Training metrics
    episode_rewards = []
    eval_episodes = []
    eval_rewards = []
    eval_win_rates = []
    best_avg_reward = -float('inf')
    
    print(f"\n{'='*60}")
    print("STARTING TRAINING")
    print(f"{'='*60}\n")
    
    # Training loop
    for episode in range(1, config.NUM_EPISODES + 1):
        # Reset environment
        state = env.reset()
        episode_reward = 0
        done = False
        steps = 0
        
        # Play one episode
        while not done:
            # Agent selects action (epsilon-greedy)
            action = agent.step(state)
            
            # Environment executes action
            next_state, reward, done, info = env.step(action)
            
            # Store transition and train
            agent.feed((state, action, reward, next_state, done))
            
            # Update state
            state = next_state
            episode_reward += reward
            steps += 1
        
        episode_rewards.append(episode_reward)
        
        # ====================================================================
        # LOGGING
        # ====================================================================
        if episode % config.LOG_EVERY == 0:
            avg_reward_100 = np.mean(episode_rewards[-100:])
            current_epsilon = agent.epsilons[min(agent.total_t, agent.epsilon_decay_steps - 1)]
            
            print(f"Ep {episode:6d} | "
                  f"R: {episode_reward:+.2f} | "
                  f"Avg(100): {avg_reward_100:+.2f} | "
                  f"ε: {current_epsilon:.3f} | "
                  f"Steps: {steps:3d} | "
                  f"Total Steps: {agent.total_t:7d}")
        
        # ====================================================================
        # EVALUATION
        # ====================================================================
        if episode % config.EVAL_EVERY == 0:
            metrics = evaluate_agent(agent, env, config.EVAL_EPISODES)
            print_evaluation(episode, metrics)
            
            # Store evaluation metrics
            eval_episodes.append(episode)
            eval_rewards.append(metrics['avg_reward'])
            eval_win_rates.append(metrics['win_rate'])
            
            # Save best model
            if metrics['avg_reward'] > best_avg_reward:
                best_avg_reward = metrics['avg_reward']
                agent.save_checkpoint(config.CHECKPOINT_DIR, 'best_model.pt')
                print(f"💾 New best model saved! (Avg reward: {metrics['avg_reward']:+.3f})\n")
            
            # Plot progress
            plot_path = os.path.join(config.PLOT_DIR, 'training_progress.png')
            plot_training_progress(
                episode_rewards,
                eval_episodes,
                eval_rewards,
                eval_win_rates,
                plot_path
            )
    
    # ========================================================================
    # TRAINING COMPLETE
    # ========================================================================
    print(f"\n{'='*60}")
    print("TRAINING COMPLETE!")
    print(f"{'='*60}")
    print(f"Best average reward: {best_avg_reward:+.3f}")
    print(f"Final average reward (last 1000): {np.mean(episode_rewards[-1000:]):+.3f}")
    print(f"Total training steps: {agent.total_t}")
    print(f"Checkpoints saved to: {config.CHECKPOINT_DIR}")
    print(f"Plots saved to: {config.PLOT_DIR}")
    print(f"{'='*60}\n")
    
    # Final evaluation
    print("Running final evaluation...")
    final_metrics = evaluate_agent(agent, env, 10000)
    print_evaluation(config.NUM_EPISODES, final_metrics)
    
    # Save final plot
    final_plot_path = os.path.join(config.PLOT_DIR, 'final_training_progress.png')
    plot_training_progress(
        episode_rewards,
        eval_episodes,
        eval_rewards,
        eval_win_rates,
        final_plot_path
    )


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    train()
