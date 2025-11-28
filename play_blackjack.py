"""
Play Blackjack with Trained DQN Agent - Multi-Player Support

This script loads a trained DQN agent and plays Blackjack games,
displaying the agent's decisions and Q-values.

Supports both single-player and multi-player modes.
"""

import torch
import numpy as np
from typing import Optional, Dict, List

from dqn_agent import DQNAgent
from blackjack_env import BlackjackEnv


# ============================================================================
# MULTI-PLAYER GAMEPLAY FUNCTIONS
# ============================================================================

def play_multiplayer_game(
    agent: DQNAgent,
    env: BlackjackEnv,
    verbose: bool = True
) -> Dict:
    """
    Play one multi-player game of Blackjack with the agent.
    
    Args:
        agent: Trained DQN agent
        env: Blackjack environment (multi-player)
        verbose: Whether to print detailed information
    
    Returns:
        Dictionary with game results
    """
    state = env.reset()
    done = False
    step_count = 0
    player_rewards = [0.0] * env.num_players
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"NEW MULTI-PLAYER GAME - {env.num_players} Players")
        print(f"{'='*70}")
        env.render()
    
    while not done:
        current_player = env.current_player
        
        # Get action and Q-values from agent
        action, info = agent.eval_step(state)
        action_name = ['hit', 'stand', 'split', 'double'][action]
        
        if verbose:
            print(f"\n--- Step {step_count + 1} | Player {current_player + 1}'s Turn ---")
            print(f"Q-values:")
            for act_name, q_val in info['values'].items():
                marker = " ←" if act_name == action_name else ""
                print(f"  {act_name:8s}: {q_val:+.3f}{marker}")
            print(f"\nPlayer {current_player + 1} chose: {action_name.upper()}")
        
        # Execute action
        next_state, reward, done, step_info = env.step(action)
        step_count += 1
        
        # Track reward for this player
        if 'player_id' in step_info:
            pid = step_info['player_id']
            if done and 'all_rewards' in step_info:
                # Final rewards for all players
                player_rewards = step_info['all_rewards']
            
        if verbose and not done:
            env.render()
        
        state = next_state
    
    if verbose:
        env.render()
        print(f"\n{'='*70}")
        print("GAME RESULTS:")
        print(f"{'='*70}")
        
        if 'all_rewards' in step_info:
            max_reward = max(player_rewards)
            for pid in range(env.num_players):
                reward = player_rewards[pid]
                status = "🏆 WINNER" if reward == max_reward and reward > 0 else "❌ LOST" if reward < 0 else "➖ DRAW"
                phand = step_info.get('player_hand', env.player_hands[pid] if pid < len(env.player_hands) else [])
                pvalue = env._calculate_hand_value(env.player_hands[pid]) if pid < len(env.player_hands) else 0
                print(f"Player {pid + 1}: {phand} (value: {pvalue:2d}) | Reward: {reward:+.2f} | {status}")
        
        print(f"\nDealer: {step_info.get('dealer_hand', [])} (value: {step_info.get('dealer_value', 0)})")
        print(f"{'='*70}\n")
    
    return {
        'player_rewards': player_rewards,
        'steps': step_count,
        'dealer_value': step_info.get('dealer_value', 0),
        'info': step_info
    }


def play_single_game(agent: DQNAgent, env: BlackjackEnv, verbose: bool = True) -> float:
    """
    Play one single-player game of Blackjack with the agent.
    
    Args:
        agent: Trained DQN agent
        env: Blackjack environment
        verbose: Whether to print detailed information
    
    Returns:
        Total reward for the game
    """
    if env.num_players > 1:
        # Multi-player mode
        result = play_multiplayer_game(agent, env, verbose)
        # Return reward for player 0 (or sum of all for compatibility)
        return result['player_rewards'][0] if result['player_rewards'] else 0.0
    
    # Single-player mode (original logic)
    state = env.reset()
    total_reward = 0
    done = False
    step_count = 0
    
    if verbose:
        print(f"\n{'='*60}")
        print("NEW GAME")
        print(f"{'='*60}")
        env.render()
    
    while not done:
        # Get action and Q-values from agent
        action, info = agent.eval_step(state)
        action_name = ['hit', 'stand', 'split', 'double'][action]
        
        if verbose:
            print(f"\nStep {step_count + 1}")
            print(f"Q-values:")
            for act_name, q_val in info['values'].items():
                marker = " ←" if act_name == action_name else ""
                print(f"  {act_name:8s}: {q_val:+.3f}{marker}")
            print(f"\nAgent chose: {action_name.upper()}")
        
        # Execute action
        next_state, reward, done, step_info = env.step(action)
        total_reward += reward
        step_count += 1
        
        if verbose and not done:
            env.render()
        
        state = next_state
    
    if verbose:
        env.render()
        print(f"\n{'='*60}")
        print(f"Game Result: {step_info.get('result', 'unknown')}")
        print(f"Total Reward: {total_reward:+.2f}")
        print(f"{'='*60}\n")
    
    return total_reward


def play_multiple_games(
    agent: DQNAgent,
    env: BlackjackEnv,
    num_games: int = 100,
    verbose: bool = False
) -> dict:
    """
    Play multiple games and collect statistics.
    
    Args:
        agent: Trained DQN agent
        env: Blackjack environment
        num_games: Number of games to play
        verbose: Whether to print each game
    
    Returns:
        Dictionary with statistics
    """
    is_multiplayer = env.num_players > 1
    
    if is_multiplayer:
        # Multi-player statistics
        all_player_rewards = [[] for _ in range(env.num_players)]
        action_counts = [{0: 0, 1: 0, 2: 0, 3: 0} for _ in range(env.num_players)]
    else:
        # Single-player statistics
        rewards = []
        action_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    
    print(f"\nPlaying {num_games} games with {env.num_players} player(s)...")
    
    for game_num in range(num_games):
        if not verbose and (game_num + 1) % 100 == 0:
            print(f"  Progress: {game_num + 1}/{num_games} games")
        
        state = env.reset()
        done = False
        game_rewards = [0.0] * env.num_players if is_multiplayer else 0
        
        while not done:
            action, _ = agent.eval_step(state)
            
            # Track action
            if is_multiplayer:
                current_pid = env.current_player
                action_counts[current_pid][action] += 1
            else:
                action_counts[action] += 1
            
            next_state, reward, done, step_info = env.step(action)
            state = next_state
            
            if is_multiplayer and done and 'all_rewards' in step_info:
                game_rewards = step_info['all_rewards']
        
        # Store rewards
        if is_multiplayer:
            for pid in range(env.num_players):
                all_player_rewards[pid].append(game_rewards[pid])
        else:
            if done:
                game_rewards = reward if not is_multiplayer else game_rewards[0]
                rewards.append(game_rewards)
    
    # Calculate statistics
    if is_multiplayer:
        stats = {
            'num_games': num_games,
            'num_players': env.num_players,
            'players': []
        }
        
        for pid in range(env.num_players):
            player_rewards = all_player_rewards[pid]
            total_actions = sum(action_counts[pid].values())
            
            player_stats = {
                'player_id': pid,
                'avg_reward': np.mean(player_rewards),
                'std_reward': np.std(player_rewards),
                'win_rate': np.mean([r > 0 for r in player_rewards]),
                'lose_rate': np.mean([r < 0 for r in player_rewards]),
                'draw_rate': np.mean([r == 0 for r in player_rewards]),
                'min_reward': np.min(player_rewards),
                'max_reward': np.max(player_rewards),
                'action_distribution': {
                    'hit': action_counts[pid][0] / total_actions if total_actions > 0 else 0,
                    'stand': action_counts[pid][1] / total_actions if total_actions > 0 else 0,
                    'split': action_counts[pid][2] / total_actions if total_actions > 0 else 0,
                    'double': action_counts[pid][3] / total_actions if total_actions > 0 else 0
                }
            }
            stats['players'].append(player_stats)
    else:
        # Single-player statistics
        total_actions = sum(action_counts.values())
        
        stats = {
            'num_games': num_games,
            'num_players': 1,
            'avg_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'win_rate': np.mean([r > 0 for r in rewards]),
            'lose_rate': np.mean([r < 0 for r in rewards]),
            'draw_rate': np.mean([r == 0 for r in rewards]),
            'min_reward': np.min(rewards),
            'max_reward': np.max(rewards),
            'action_distribution': {
                'hit': action_counts[0] / total_actions if total_actions > 0 else 0,
                'stand': action_counts[1] / total_actions if total_actions > 0 else 0,
                'split': action_counts[2] / total_actions if total_actions > 0 else 0,
                'double': action_counts[3] / total_actions if total_actions > 0 else 0
            }
        }
    
    return stats


def print_statistics(stats: dict):
    """
    Print game statistics with enhanced multi-player support.
    
    Args:
        stats: Statistics dictionary
    """
    print(f"\n{'='*70}")
    print(f"STATISTICS ({stats['num_games']} games, {stats['num_players']} player(s))")
    print(f"{'='*70}")
    
    if 'players' in stats:
        # Multi-player statistics
        for pstats in stats['players']:
            pid = pstats['player_id']
            print(f"\n--- Player {pid + 1} ---")
            print(f"Average Reward:  {pstats['avg_reward']:+.3f} ± {pstats['std_reward']:.3f}")
            print(f"Min/Max Reward:  {pstats['min_reward']:+.2f} / {pstats['max_reward']:+.2f}")
            print(f"\nOutcome Rates:")
            print(f"  Win:  {pstats['win_rate']:.1%}")
            print(f"  Lose: {pstats['lose_rate']:.1%}")
            print(f"  Draw: {pstats['draw_rate']:.1%}")
            print(f"\nAction Distribution:")
            print(f"  Hit:    {pstats['action_distribution']['hit']:.1%}")
            print(f"  Stand:  {pstats['action_distribution']['stand']:.1%}")
            print(f"  Split:  {pstats['action_distribution']['split']:.1%}")
            print(f"  Double: {pstats['action_distribution']['double']:.1%}")
    else:
        # Single-player statistics
        print(f"Average Reward:  {stats['avg_reward']:+.3f} ± {stats['std_reward']:.3f}")
        print(f"Min/Max Reward:  {stats['min_reward']:+.2f} / {stats['max_reward']:+.2f}")
        print(f"\nOutcome Rates:")
        print(f"  Win:  {stats['win_rate']:.1%}")
        print(f"  Lose: {stats['lose_rate']:.1%}")
        print(f"  Draw: {stats['draw_rate']:.1%}")
        print(f"\nAction Distribution:")
        print(f"  Hit:    {stats['action_distribution']['hit']:.1%}")
        print(f"  Stand:  {stats['action_distribution']['stand']:.1%}")
        print(f"  Split:  {stats['action_distribution']['split']:.1%}")
        print(f"  Double: {stats['action_distribution']['double']:.1%}")
    
    print(f"{'='*70}\n")


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    """Main function for playing Blackjack with trained agent."""
    
    # Configuration
    NUM_PLAYERS = 1  # Must match the checkpoint's training configuration!
                     # Current checkpoint trained with 1 player (7 features)
                     # For 3 players, retrain with: Config.NUM_PLAYERS = 3 in train_blackjack.py
    NUM_DECKS = 2
    DEMO_GAMES = 3
    EVAL_GAMES = 1000
    
    # Load trained agent
    checkpoint_path = './checkpoints/best_model.pt'
    
    try:
        print(f"Loading trained agent from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        agent = DQNAgent.from_checkpoint(checkpoint)
        print("✓ Agent loaded successfully!\n")
    except FileNotFoundError:
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        print("Please train the agent first by running: python train_blackjack.py")
        return
    
    # Create environment
    env = BlackjackEnv(num_players=NUM_PLAYERS, num_decks=NUM_DECKS)
    
    # ========================================================================
    # INTERACTIVE DEMO
    # ========================================================================
    mode_str = f"{NUM_PLAYERS}-Player" if NUM_PLAYERS > 1 else "Single-Player"
    print("\n" + "="*70)
    print(f"DEMO: Playing {DEMO_GAMES} games in {mode_str} mode with detailed output")
    print("="*70)
    
    demo_results = []
    for i in range(DEMO_GAMES):
        result = play_multiplayer_game(agent, env, verbose=True) if NUM_PLAYERS > 1 else {'player_rewards': [play_single_game(agent, env, verbose=True)]}
        demo_results.append(result)
        
        if i < DEMO_GAMES - 1:
            input("\nPress Enter to continue to next game...")
    
    # Demo summary
    if NUM_PLAYERS > 1:
        print(f"\nDemo Summary ({NUM_PLAYERS} players):")
        for pid in range(NUM_PLAYERS):
            player_demo_rewards = [r['player_rewards'][pid] for r in demo_results]
            wins = sum(1 for r in player_demo_rewards if r > 0)
            losses = sum(1 for r in player_demo_rewards if r < 0)
            draws = sum(1 for r in player_demo_rewards if r == 0)
            print(f"  Player {pid + 1}: {wins} wins, {losses} losses, {draws} draws")
    else:
        demo_rewards = [r['player_rewards'][0] for r in demo_results]
        wins = sum(1 for r in demo_rewards if r > 0)
        losses = sum(1 for r in demo_rewards if r < 0)
        draws = sum(1 for r in demo_rewards if r == 0)
        print(f"\nDemo results: {wins} wins, {losses} losses, {draws} draws")
    
    # ========================================================================
    # BATCH EVALUATION
    # ========================================================================
    print("\n" + "="*70)
    print(f"BATCH EVALUATION - {EVAL_GAMES} games")
    print("="*70)
    
    # Play games and collect statistics
    stats = play_multiple_games(agent, env, num_games=EVAL_GAMES, verbose=False)
    print_statistics(stats)
    
    # ========================================================================
    # COMPARISON WITH BASIC STRATEGY
    # ========================================================================
    print("="*70)
    print("INTERPRETATION")
    print("="*70)
    print("\nBasic Blackjack strategy typically achieves:")
    print("  - Win rate: ~42-44%")
    print("  - House edge: ~0.5%")
    print("  - Average reward: slightly negative (around -0.01 to -0.02)")
    
    if 'players' in stats:
        print(f"\nYour agent's performance ({NUM_PLAYERS} players):")
        for pstats in stats['players']:
            pid = pstats['player_id']
            print(f"  Player {pid + 1}:")
            print(f"    - Win rate: {pstats['win_rate']:.1%}")
            print(f"    - Average reward: {pstats['avg_reward']:+.3f}")
            
            if pstats['avg_reward'] > -0.02:
                print(f"    ✓ Competitive or better than basic strategy!")
            else:
                print(f"    ⚠ May need more training to match basic strategy.")
    else:
        print(f"\nYour agent's performance:")
        print(f"  - Win rate: {stats['win_rate']:.1%}")
        print(f"  - Average reward: {stats['avg_reward']:+.3f}")
        
        if stats['avg_reward'] > -0.02:
            print("\n✓ Your agent is competitive or better than basic strategy!")
        else:
            print("\n⚠ Your agent may need more training to match basic strategy.")
    
    print("="*70 + "\n")


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()
