"""
Enhanced Logging System for Multi-Player Blackjack

Provides detailed logging of rounds, games, and overall statistics.
"""

import os
from typing import List, Dict, Optional
from datetime import datetime
import json


class GameLogger:
    """
    Logger for tracking multi-player blackjack games.
    
    Tracks:
    - Per-round rewards for each player
    - Per-game aggregated rewards
    - Overall statistics across all games
    """
    
    def __init__(self, log_dir: str = './logs', num_players: int = 1):
        """
        Initialize the game logger.
        
        Args:
            log_dir: Directory to save logs
            num_players: Number of players in the game
        """
        self.log_dir = log_dir
        self.num_players = num_players
        os.makedirs(log_dir, exist_ok=True)
        
        # Create log files
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(log_dir, f'game_log_{timestamp}.txt')
        self.stats_file = os.path.join(log_dir, f'stats_{timestamp}.json')
        
        # Statistics tracking
        self.game_count = 0
        self.round_count = 0
        self.player_stats = {
            pid: {
                'total_reward': 0.0,
                'wins': 0,
                'losses': 0,
                'draws': 0,
                'total_rounds': 0,
                'action_counts': {'hit': 0, 'stand': 0, 'split': 0, 'double': 0}
            }
            for pid in range(num_players)
        }
        
        # Write header
        with open(self.log_file, 'w') as f:
            f.write("="*80 + "\n")
            f.write(f"Multi-Player Blackjack Game Log - {num_players} Players\n")
            f.write(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*80 + "\n\n")
    
    def log_round(self, game_num: int, round_num: int, player_id: int, 
                  reward: float, info: Dict):
        """
        Log a single round for a player.
        
        Args:
            game_num: Game number
            round_num: Round number within game
            player_id: Player ID  
            reward: Reward received
            info: Additional information dictionary
        """
        result = info.get('result', 'unknown')
        player_hand = info.get('player_hand', [])
        player_value = info.get('player_value', 0)
        
        # Update statistics
        self.player_stats[player_id]['total_reward'] += reward
        self.player_stats[player_id]['total_rounds'] += 1
        
        if reward > 0:
            self.player_stats[player_id]['wins'] += 1
        elif reward < 0:
            self.player_stats[player_id]['losses'] += 1
        else:
            self.player_stats[player_id]['draws'] += 1
        
        # Log to file
        with open(self.log_file, 'a') as f:
            f.write(f"Game {game_num} | Round {round_num} | Player {player_id + 1}: ")
            f.write(f"Hand={player_hand} (val={player_value}) | ")
            f.write(f"Reward={reward:+.2f} | Result={result}\n")
    
    def log_game(self, game_num: int, all_rewards: List[List[float]], 
                 dealer_value: Optional[int] = None):
        """
        Log summary of a completed game.
        
        Args:
            game_num: Game number
            all_rewards: List of rewards per player per round [[p0_r1, p0_r2], [p1_r1, p1_r2], ...]
            dealer_value: Final dealer hand value
        """
        self.game_count += 1
        
        # Calculate total rewards per player
        total_rewards = [sum(player_rewards) for player_rewards in all_rewards]
        
        # Find winners
        max_reward = max(total_rewards)
        winners = [pid for pid, r in enumerate(total_rewards) if r == max_reward]
        
        with open(self.log_file, 'a') as f:
            f.write("-" * 80 + "\n")
            f.write(f"GAME {game_num} SUMMARY:\n")
            f.write(f"  Dealer final value: {dealer_value}\n")
            for pid in range(self.num_players):
                total = total_rewards[pid]
                winner_mark = " 🏆" if pid in winners and total > 0 else ""
                f.write(f"  Player {pid + 1}: Total Reward = {total:+.2f}{winner_mark}\n")
            f.write("-" * 80 + "\n\n")
    
    def log_action(self, player_id: int, action_name: str):
        """
        Log an action taken by a player.
        
        Args:
            player_id: Player ID
            action_name: Name of action ('hit', 'stand', 'split', 'double')
        """
        if action_name in self.player_stats[player_id]['action_counts']:
            self.player_stats[player_id]['action_counts'][action_name] += 1
    
    def log_statistics(self):
        """Log overall statistics for all players."""
        with open(self.log_file, 'a') as f:
            f.write("\n" + "="*80 + "\n")
            f.write("OVERALL STATISTICS\n")
            f.write("="*80 + "\n")
            f.write(f"Total Games: {self.game_count}\n")
            f.write(f"Total Rounds: {self.round_count}\n\n")
            
            for pid in range(self.num_players):
                stats = self.player_stats[pid]
                total_rounds = stats['total_rounds']
                
                f.write(f"Player {pid + 1}:\n")
                f.write(f"  Total Reward: {stats['total_reward']:+.2f}\n")
                if total_rounds > 0:
                    f.write(f"  Average Reward: {stats['total_reward'] / total_rounds:+.3f}\n")
                    f.write(f"  Win Rate: {stats['wins'] / total_rounds:.1%}\n")
                    f.write(f"  Loss Rate: {stats['losses'] / total_rounds:.1%}\n")
                    f.write(f"  Draw Rate: {stats['draws'] / total_rounds:.1%}\n")
                
                # Action distribution
                total_actions = sum(stats['action_counts'].values())
                if total_actions > 0:
                    f.write(f"  Action Distribution:\n")
                    for action, count in stats['action_counts'].items():
                        f.write(f"    {action.capitalize():8s}: {count/total_actions:.1%}\n")
                f.write("\n")
            
            f.write("="*80 + "\n")
        
        # Save to JSON
        stats_data = {
            'games': self.game_count,
            'rounds': self.round_count,
            'timestamp': datetime.now().isoformat(),
            'players': self.player_stats
        }
        
        with open(self.stats_file, 'w') as f:
            json.dump(stats_data, f, indent=2)
        
        print(f"📊 Statistics saved to: {self.stats_file}")
    
    def print_summary(self):
        """Print a summary to console."""
        print("\n" + "="*60)
        print(f"GAME STATISTICS - {self.game_count} games")
        print("="*60)
        
        for pid in range(self.num_players):
            stats = self.player_stats[pid]
            total_rounds = stats['total_rounds']
            
            if total_rounds > 0:
                avg_reward = stats['total_reward'] / total_rounds
                win_rate = stats['wins'] / total_rounds
                
                print(f"Player {pid + 1}:")
                print(f"  Avg Reward: {avg_reward:+.3f} | Win Rate: {win_rate:.1%}")
        
        print("="*60)


# ============================================================================
# TEST THE LOGGER
# ============================================================================
if __name__ == "__main__":
    """Test the game logger."""
    print("Testing GameLogger")
    print("="*60)
    
    # Create logger for 3 players
    logger = GameLogger(num_players=3)
    
    # Simulate a game with 2 rounds
    print("\nSimulating game with 3 players, 2 rounds...")
    
    # Round 1
    logger.log_round(1, 1, 0, 1.0, {'result': 'win', 'player_hand': ['K', 'Q'], 'player_value': 20})
    logger.log_round(1, 1, 1, -1.0, {'result': 'lose', 'player_hand': ['5', '10'], 'player_value': 15})
    logger.log_round(1, 1, 2, 0.0, {'result': 'draw', 'player_hand': ['9', '8'], 'player_value': 17})
    
    # Round 2
    logger.log_round(1, 2, 0, -1.0, {'result': 'bust', 'player_hand': ['K', '5', '9'], 'player_value': 24})
    logger.log_round(1, 2, 1, 2.0, {'result': 'win_doubled', 'player_hand': ['A', '10'], 'player_value': 21})
    logger.log_round(1, 2, 2, 1.0, {'result': 'win', 'player_hand': ['J', 'J'], 'player_value': 20})
    
    # Log game summary
    all_rewards = [
        [1.0, -1.0],  # Player 1: total = 0.0
        [-1.0, 2.0],  # Player 2: total = 1.0
        [0.0, 1.0],   # Player 3: total = 1.0
    ]
    logger.log_game(1, all_rewards, dealer_value=18)
    
    # Log actions
    for _ in range(10):
        logger.log_action(0, 'hit')
    for _ in range(8):
        logger.log_action(0, 'stand')
    logger.log_action(1, 'double')
    
    # Print statistics
    logger.log_statistics()
    logger.print_summary()
    
    print(f"\n✓ Logger test complete! Check logs in: {logger.log_dir}")
