"""
Dealer Agent for Blackjack Multi-Player Environment

This module provides a dealer that can use a trained DQN model or fall back
to the traditional fixed strategy (hit on <=16, stand on >=17).
"""

import torch
import numpy as np
from typing import Dict, Optional, Tuple
import os


class DealerAgent:
    """
    Dealer agent that can play using a trained DQN model or fixed rules.
    
    The dealer plays after all players have completed their turns.
    If a trained checkpoint is available, it uses the DQN model.
    Otherwise, it falls back to the standard dealer strategy.
    """
    
    def __init__(self, checkpoint_path: Optional[str] = None, use_fixed_strategy: bool = False):
        """
        Initialize the dealer agent.
        
        Args:
            checkpoint_path: Path to trained DQN checkpoint (default: './checkpoints/best_model.pt')
            use_fixed_strategy: Force use of fixed strategy even if checkpoint exists
        """
        self.checkpoint_path = checkpoint_path or './checkpoints/best_model.pt'
        self.use_fixed_strategy = use_fixed_strategy
        self.model_loaded = False
        self.agent = None
        
        # Try to load trained model
        if not use_fixed_strategy and os.path.exists(self.checkpoint_path):
            try:
                from dqn_agent import DQNAgent
                checkpoint = torch.load(self.checkpoint_path, weights_only=False)
                self.agent = DQNAgent.from_checkpoint(checkpoint)
                self.model_loaded = True
                print(f"✓ Dealer loaded trained model from: {self.checkpoint_path}")
            except Exception as e:
                print(f"⚠ Warning: Could not load dealer checkpoint: {e}")
                print("  Dealer will use fixed strategy (hit on <=16, stand on >=17)")
                self.use_fixed_strategy = True
        else:
            if not use_fixed_strategy:
                print(f"ℹ Dealer checkpoint not found at: {self.checkpoint_path}")
            print("  Dealer will use fixed strategy (hit on <=16, stand on >=17)")
            self.use_fixed_strategy = True
    
    def play_turn(self, dealer_hand: list, state: Dict) -> str:
        """
        Decide the dealer's action based on current hand.
        
        Args:
            dealer_hand: Dealer's current hand (list of cards)
            state: Current game state dictionary
        
        Returns:
            Action name ('hit' or 'stand')
        """
        from blackjack_env import BlackjackEnv  # Import here to avoid circular dependency
        env_temp = BlackjackEnv()
        hand_value = env_temp._calculate_hand_value(dealer_hand)
        
        if self.use_fixed_strategy or not self.model_loaded:
            # Fixed strategy: hit on 16 or less, stand on 17 or more
            if hand_value < 17:
                return 'hit'
            else:
                return 'stand'
        else:
            # Use DQN model to decide
            # Note: dealer only has HIT and STAND options
            try:
                action, _ = self.agent.eval_step(state)
                action_name = ['hit', 'stand', 'split', 'double'][action]
                
                # Dealer can only hit or stand
                if action_name in ['split', 'double']:
                    action_name = 'stand'  # Default to stand for invalid actions
                
                return action_name
            except Exception as e:
                print(f"⚠ Error using dealer model, falling back to fixed strategy: {e}")
                if hand_value < 17:
                    return 'hit'
                else:
                    return 'stand'
    
    def get_action_probabilities(self, dealer_hand: list, state: Dict) -> Dict[str, float]:
        """
        Get Q-values or probabilities for dealer actions.
        
        Args:
            dealer_hand: Dealer's current hand
            state: Current game state
        
        Returns:
            Dictionary mapping action names to values/probabilities
        """
        if self.use_fixed_strategy or not self.model_loaded:
            from blackjack_env import BlackjackEnv
            env_temp = BlackjackEnv()
            hand_value = env_temp._calculate_hand_value(dealer_hand)
            
            if hand_value < 17:
                return {'hit': 1.0, 'stand': 0.0}
            else:
                return {'hit': 0.0, 'stand': 1.0}
        else:
            try:
                action, info = self.agent.eval_step(state)
                values = info.get('values', {})
                
                # Extract hit and stand values
                hit_val = values.get('hit', 0.0)
                stand_val = values.get('stand', 0.0)
                
                return {'hit': hit_val, 'stand': stand_val}
            except Exception as e:
                print(f"⚠ Error getting Q-values: {e}")
                return {'hit': 0.0, 'stand': 0.0}


# ============================================================================
# TEST THE DEALER AGENT
# ============================================================================
if __name__ == "__main__":
    """Test the dealer agent."""
    print("Testing Dealer Agent")
    print("="*60)
    
    # Test 1: Try to load checkpoint
    print("\nTest 1: Loading dealer with checkpoint...")
    dealer = DealerAgent()
    print(f"Model loaded: {dealer.model_loaded}")
    print(f"Using fixed strategy: {dealer.use_fixed_strategy}")
    
    # Test 2: Force fixed strategy
    print("\nTest 2: Forcing fixed strategy...")
    dealer_fixed = DealerAgent(use_fixed_strategy=True)
    print(f"Model loaded: {dealer_fixed.model_loaded}")
    print(f"Using fixed strategy: {dealer_fixed.use_fixed_strategy}")
    
    # Test 3: Test play_turn
    print("\nTest 3: Testing dealer decisions...")
    test_hands = [
        ['5', '10'],   # 15 - should hit
        ['10', '7'],   # 17 - should stand
        ['K', 'K'],    # 20 - should stand
        ['3', '2'],    # 5 - should hit
    ]
    
    for hand in test_hands:
        from blackjack_env import BlackjackEnv
        env = BlackjackEnv()
        hand_value = env._calculate_hand_value(hand)
        dummy_state = {'obs': np.zeros(7), 'legal_actions': {0: None, 1: None}, 'raw_legal_actions': ['hit', 'stand']}
        
        action = dealer_fixed.play_turn(hand, dummy_state)
        probs = dealer_fixed.get_action_probabilities(hand, dummy_state)
        
        print(f"  Hand: {hand} (value: {hand_value}) → Action: {action.upper()} | Probs: {probs}")
    
    print("\n" + "="*60)
    print("✓ Dealer agent tests complete!")
