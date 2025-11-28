"""
Blackjack Environment for Deep Reinforcement Learning

This environment implements Blackjack game logic compatible with the DQN agent.
It supports 4 actions: hit, stand, split, and double down.
"""

import numpy as np
from typing import Dict, Tuple, List, Optional
import random


class BlackjackEnv:
    """
    Blackjack environment for reinforcement learning.
    
    Actions:
        0: Hit - Take another card
        1: Stand - End turn with current hand
        2: Split - Split pair into two hands
        3: Double - Double bet and take exactly one more card
    
    Rewards:
        Win: +1.0
        Lose: -1.0
        Draw: 0.0
        Split & Win: +1.5
        Split & Lose: -1.75
        Double & Win: +2.0
        Double & Lose: -2.0
    """
    
    # Action constants
    HIT = 0
    STAND = 1
    SPLIT = 2
    DOUBLE = 3
    
    # Card values
    CARD_VALUES = {
        '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, 
        '7': 7, '8': 8, '9': 9, '10': 10,
        'J': 10, 'Q': 10, 'K': 10, 'A': 11
    }
    
    def __init__(self, num_decks: int = 1, num_players: int = 1, rounds_per_game: int = 1):
        """
        Initialize Blackjack environment.
        
        Args:
            num_decks: Number of card decks to use (default: 1)
            num_players: Number of players competing against dealer (default: 1)
            rounds_per_game: Number of rounds per game (default: 1)
        """
        self.num_decks = num_decks
        self.num_players = num_players
        self.rounds_per_game = rounds_per_game
        self.deck = []
        
        # Multi-player support: track all player hands
        self.player_hands = [[] for _ in range(num_players)]
        self.dealer_hand = []
        self.done = False
        
        # Track which player's turn it is
        self.current_player = 0
        self.players_done = [False] * num_players
        
        # Game state tracking (per player)
        self.is_split_hand = [False] * num_players
        self.is_doubled = [False] * num_players
        
        # Round and game tracking
        self.current_round = 0
        self.round_rewards = [[0.0 for _ in range(rounds_per_game)] for _ in range(num_players)]
        
        # Backward compatibility: single player shortcuts
        self.player_hand = self.player_hands[0] if num_players == 1 else None
        
        # Card counting tracking (Hi-Lo system)
        self.cards_dealt = []  # Track all cards dealt this shoe
        self.running_count = 0  # Hi-Lo running count
        self.total_cards = 52 * num_decks  # Total cards in shoe
        
        self._create_deck()
    
    def _create_deck(self):
        """Create and shuffle a deck of cards. Resets card counting."""
        cards = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A']
        self.deck = cards * 4 * self.num_decks
        random.shuffle(self.deck)
        
        # Reset card counting on shuffle
        self.cards_dealt = []
        self.running_count = 0
    
    def _draw_card(self) -> str:
        """
        Draw a card from the deck and update card counting.
        
        Returns:
            Card value as string
        """
        if len(self.deck) < 10:  # Reshuffle if deck is running low
            self._create_deck()
        
        card = self.deck.pop()
        
        # Update card counting (Hi-Lo system)
        self.cards_dealt.append(card)
        self.running_count += self._get_card_value_hilo(card)
        
        return card
    
    # ====================================================================
    # CARD COUNTING METHODS (Hi-Lo System)
    # ====================================================================
    
    def _get_card_value_hilo(self, card: str) -> int:
        """
        Get Hi-Lo count value for a card.
        
        Low cards (2-6): +1 (favorable when removed)
        Neutral (7-9): 0
        High cards (10-A): -1 (unfavorable when removed)
        
        Args:
            card: Card string
        
        Returns:
            Hi-Lo value (-1, 0, or +1)
        """
        if card in ['2', '3', '4', '5', '6']:
            return 1
        elif card in ['7', '8', '9']:
            return 0
        else:  # '10', 'J', 'Q', 'K', 'A'
            return -1
    
    def _get_true_count(self) -> float:
        """
        Calculate true count (running count normalized by decks remaining).
        
        True count provides better accuracy for multi-deck games by
        normalizing the running count by the number of decks remaining.
        
        Returns:
            True count value
        """
        cards_remaining = self.total_cards - len(self.cards_dealt)
        decks_remaining = max(cards_remaining / 52.0, 0.5)  # Avoid division by zero
        return self.running_count / decks_remaining
    
    def _get_deck_penetration(self) -> float:
        """
        Get percentage of deck dealt (0.0 to 1.0).
        
        Higher penetration means more confidence in the count.
        
        Returns:
            Deck penetration as ratio (0.0 = fresh shoe, 1.0 = exhausted)
        """
        if self.total_cards == 0:
            return 0.0
        return len(self.cards_dealt) / self.total_cards
    
    def _get_high_card_ratio(self) -> float:
        """
        Calculate ratio of high cards (10, J, Q, K, A) remaining in deck.
        
        Higher ratio favors the player (more likely to get blackjack,
        dealer more likely to bust on stiff hands).
        
        Returns:
            Ratio of high cards remaining (0.0 to 1.0, typically around 0.38)
        """
        # Count high cards dealt
        high_cards_dealt = sum(1 for card in self.cards_dealt 
                              if card in ['10', 'J', 'Q', 'K', 'A'])
        
        # Total high cards in shoe (5 ranks × 4 suits × num_decks)
        total_high_cards = 20 * self.num_decks
        high_cards_remaining = total_high_cards - high_cards_dealt
        
        cards_remaining = self.total_cards - len(self.cards_dealt)
        if cards_remaining == 0:
            return 0.0
        
        return high_cards_remaining / cards_remaining
    
    # ====================================================================
    # HAND CALCULATION METHODS
    # ====================================================================
    
    def _calculate_hand_value(self, hand: List[str]) -> int:
        """
        Calculate the value of a hand.
        Aces are valued at 11 or 1 to avoid busting.
        
        Args:
            hand: List of card strings
        
        Returns:
            Hand value (best value without busting if possible)
        """
        value = 0
        aces = 0
        
        for card in hand:
            card_value = self.CARD_VALUES[card]
            value += card_value
            if card == 'A':
                aces += 1
        
        # Adjust for aces to avoid busting
        while value > 21 and aces > 0:
            value -= 10  # Convert ace from 11 to 1
            aces -= 1
        
        return value
    
    def _has_usable_ace(self, hand: List[str]) -> bool:
        """
        Check if hand has an ace counted as 11.
        
        Args:
            hand: List of card strings
        
        Returns:
            True if hand has usable ace
        """
        value = 0
        has_ace = False
        
        for card in hand:
            card_value = self.CARD_VALUES[card]
            value += card_value
            if card == 'A':
                has_ace = True
        
        # If we have an ace and value <= 21, the ace is usable
        return has_ace and value <= 21 and any(c == 'A' for c in hand)
    
    def _is_pair(self, hand: List[str]) -> bool:
        """
        Check if hand is a pair (for split eligibility).
        
        Args:
            hand: List of card strings
        
        Returns:
            True if hand has exactly 2 cards of same value
        """
        if len(hand) != 2:
            return False
        return self.CARD_VALUES[hand[0]] == self.CARD_VALUES[hand[1]]
    
    def _can_double(self, player_id: int = 0) -> bool:
        """
        Check if player can double down.
        Can only double on initial two cards.
        
        Args:
            player_id: Which player to check
        
        Returns:
            True if double down is allowed
        """
        hand = self.player_hands[player_id]
        return len(hand) == 2 and not self.is_split_hand[player_id]
    
    def _get_legal_actions(self, player_id: int = 0) -> Dict[int, None]:
        """
        Get currently legal actions for a specific player.
        
        Args:
            player_id: Which player's legal actions to get
        
        Returns:
            Dictionary with legal action IDs as keys
        """
        hand = self.player_hands[player_id]
        legal_actions = {self.HIT: None, self.STAND: None}
        
        # Split only allowed with pairs
        if self._is_pair(hand) and not self.is_split_hand[player_id]:
            legal_actions[self.SPLIT] = None
        
        # Double only allowed on initial two cards
        if self._can_double(player_id):
            legal_actions[self.DOUBLE] = None
        
        return legal_actions
    
    def _get_state(self, player_id: Optional[int] = None) -> Dict:
        """
        Get current state representation with card counting features.
        
        State features:
        Base (7 features):
        - Current player hand value (0-31, normalized)
        - Dealer visible card value (1-11, normalized)
        - Has usable ace (0 or 1)
        - Is pair (0 or 1)
        - Can double (0 or 1)
        - Number of cards in hand (2-5+, normalized)
        - Round number (0-rounds_per_game, normalized)
        
        Card Counting (4 features):
        - True count (running count / decks remaining, normalized)
        - Running count (normalized)
        - Deck penetration (0.0 to 1.0)
        - High card ratio (proportion of high cards remaining)
        
        Multi-player additional features (if num_players > 1):
        - Other players' hand values (normalized, one per other player)
        - Other players' usable ace flags (0 or 1, one per other player)
        
        Args:
            player_id: Which player's perspective (default: current_player)
        
        Returns:
            State dictionary compatible with DQN agent
        """
        if player_id is None:
            player_id = self.current_player
        
        # Get current player's hand
        current_hand = self.player_hands[player_id]
        player_value = self._calculate_hand_value(current_hand)
        dealer_card_value = self.CARD_VALUES[self.dealer_hand[0]] if self.dealer_hand else 0
        has_usable_ace = 1.0 if self._has_usable_ace(current_hand) else 0.0
        is_pair = 1.0 if self._is_pair(current_hand) else 0.0
        can_double = 1.0 if self._can_double(player_id) else 0.0
        num_cards = min(len(current_hand), 5)
        round_progress = self.current_round / max(self.rounds_per_game, 1)
        
        # Card counting features
        true_count = self._get_true_count()
        deck_penetration = self._get_deck_penetration()
        high_card_ratio = self._get_high_card_ratio()
        
        # Base features (7) + Card Counting features (4)
        features = [
            player_value / 31.0,                    # Player hand value
            dealer_card_value / 11.0,                # Dealer visible card
            has_usable_ace,                          # Usable ace flag
            is_pair,                                 # Pair flag
            can_double,                              # Can double flag
            num_cards / 5.0,                         # Number of cards
            round_progress,                          # Round progress
            # Card counting features
            (true_count + 10.0) / 20.0,               # True count (normalized: -10 to +10 → 0 to 1)
            (self.running_count + 50.0) / 100.0,     # Running count (normalized: -50 to +50 → 0 to 1)
            deck_penetration,                         # Deck penetration (already 0 to 1)
            high_card_ratio,                          # High card ratio (already ~0 to 1)
        ]
        
        # Add multi-player features if needed
        if self.num_players > 1:
            for pid in range(self.num_players):
                if pid != player_id:
                    other_hand = self.player_hands[pid]
                    other_value = self._calculate_hand_value(other_hand) if other_hand else 0
                    other_usable_ace = 1.0 if self._has_usable_ace(other_hand) else 0.0
                    
                    features.append(other_value / 31.0)
                    features.append(other_usable_ace)
        
        # Create observation array
        obs = np.array(features, dtype=np.float32)
        
        # Get legal actions
        legal_actions = self._get_legal_actions(player_id)
        
        return {
            'obs': obs,
            'legal_actions': legal_actions,
            'raw_legal_actions': [self._action_to_string(a) for a in legal_actions.keys()]
        }
    
    def _action_to_string(self, action: int) -> str:
        """Convert action ID to string name."""
        action_names = {0: 'hit', 1: 'stand', 2: 'split', 3: 'double'}
        return action_names.get(action, 'unknown')
    
    def _dealer_play(self) -> int:
        """
        Dealer plays according to standard rules:
        - Hit on 16 or less
        - Stand on 17 or more
        
        Returns:
            Final dealer hand value
        """
        while self._calculate_hand_value(self.dealer_hand) < 17:
            self.dealer_hand.append(self._draw_card())
        
        return self._calculate_hand_value(self.dealer_hand)
    
    def reset(self) -> Dict:
        """
        Reset the environment for a new round.
        
        Returns:
            Initial state dictionary for first player
        """
        # Reset all player hands
        self.player_hands = [[] for _ in range(self.num_players)]
        self.dealer_hand = []
        self.done = False
        self.current_player = 0
        self.players_done = [False] * self.num_players
        
        # Reset game state tracking (per player)
        self.is_split_hand = [False] * self.num_players
        self.is_doubled = [False] * self.num_players
        
        # Deal initial cards to all players and dealer
        for player_id in range(self.num_players):
            self.player_hands[player_id].append(self._draw_card())
        self.dealer_hand.append(self._draw_card())  # Dealer's visible card
        
        for player_id in range(self.num_players):
            self.player_hands[player_id].append(self._draw_card())
        self.dealer_hand.append(self._draw_card())  # Dealer's hidden card
        
        # Backward compatibility
        if self.num_players == 1:
            self.player_hand = self.player_hands[0]
        
        return self._get_state()
    
    def step(self, action: int) -> Tuple[Dict, float, bool, Dict]:
        """
        Execute an action for the current player and return the result.
        
        In multi-player mode, players take turns sequentially. When a player
        stands or busts, play advances to the next player. When all players
        are done, the dealer plays and rewards are calculated for all players.
        
        Args:
            action: Action ID (0=hit, 1=stand, 2=split, 3=double)
        
        Returns:
            next_state: State dictionary for next player (or current if continuing)
            reward: Reward value for current player (0 until round ends)
            done: Episode termination flag (True when all players and dealer done)
            info: Additional information dictionary
        """
        if self.done:
            raise ValueError("Episode has ended. Call reset() to start a new episode.")
        
        reward = 0.0
        info = {'player_id': self.current_player}
        player_id = self.current_player
        player_hand = self.player_hands[player_id]
        
        # ====================================================================
        # ACTION: HIT
        # ====================================================================
        if action == self.HIT:
            player_hand.append(self._draw_card())
            player_value = self._calculate_hand_value(player_hand)
            
            # Check if player busts
            if player_value > 21:
                reward = -1.0
                self.players_done[player_id] = True
                info['result'] = 'bust'
            
        # ====================================================================
        # ACTION: STAND
        # ====================================================================
        elif action == self.STAND:
            # Player is done, but don't calculate reward yet
            # (wait for dealer to play)
            self.players_done[player_id] = True
            info['result'] = 'stand'
            
        # ====================================================================
        # ACTION: SPLIT
        # ====================================================================
        elif action == self.SPLIT:
            if not self._is_pair(player_hand):
                raise ValueError("Cannot split - hand is not a pair")
            
            # For simplicity, we'll play one hand after splitting
            # Keep one card and draw a new one
            self.player_hands[player_id] = [player_hand[0]]
            self.player_hands[player_id].append(self._draw_card())
            self.is_split_hand[player_id] = True
            info['result'] = 'split'
            # Continue playing (not done yet)
        
        # ====================================================================
        # ACTION: DOUBLE
        # ====================================================================
        elif action == self.DOUBLE:
            if not self._can_double(player_id):
                raise ValueError("Cannot double - must have exactly 2 cards")
            
            # Double down: take exactly one card then player is done
            player_hand.append(self._draw_card())
            self.is_doubled[player_id] = True
            
            player_value = self._calculate_hand_value(player_hand)
            
            # Check if player busts
            if player_value > 21:
                reward = -2.0
                info['result'] = 'bust_doubled'
            else:
                info['result'] = 'double'
            
            self.players_done[player_id] = True
        
        else:
            raise ValueError(f"Invalid action: {action}")
        
        # ====================================================================
        # HANDLE TURN PROGRESSION
        # ====================================================================
        
        # Check if all players are done
        all_players_done = all(self.players_done)
        
        if all_players_done:
            # All players finished, dealer plays and calculate all rewards
            dealer_value = self._dealer_play()
            
            # Calculate rewards for all players
            all_rewards = []
            for pid in range(self.num_players):
                phand = self.player_hands[pid]
                pvalue = self._calculate_hand_value(phand)
                
                # Skip if already busted (reward already assigned)
                if pvalue > 21:
                    # Reward already assigned in action handling
                    if pid == player_id and action == self.HIT:
                        preward = reward
                    elif pid == player_id and action == self.DOUBLE:
                        preward = reward
                    else:
                        preward = -1.0
                else:
                    # Determine winner
                    if dealer_value > 21:
                        # Dealer busts
                        preward = 2.0 if self.is_doubled[pid] else (1.5 if self.is_split_hand[pid] else 1.0)
                    elif pvalue > dealer_value:
                        # Player wins
                        preward = 2.0 if self.is_doubled[pid] else (1.5 if self.is_split_hand[pid] else 1.0)
                    elif pvalue < dealer_value:
                        # Player loses
                        preward = -2.0 if self.is_doubled[pid] else (-1.75 if self.is_split_hand[pid] else -1.0)
                    else:
                        # Draw
                        preward = 0.0
                
                all_rewards.append(preward)
            
            # Return reward for current player
            reward = all_rewards[player_id]
            self.done = True
            info['all_rewards'] = all_rewards
            info['dealer_value'] = dealer_value
            info['dealer_hand'] = self.dealer_hand
        else:
            # Advance to next player who isn't done yet
            if self.players_done[player_id]:
                # Find next player who isn't done
                next_player = (player_id + 1) % self.num_players
                while self.players_done[next_player] and next_player != player_id:
                    next_player = (next_player + 1) % self.num_players
                self.current_player = next_player
        
        # Get next state
        next_state = self._get_state()
        
        # Add hand values to info for debugging
        info['player_hand'] = player_hand
        info['player_value'] = self._calculate_hand_value(player_hand)
        if self.done:
            info['dealer_hand'] = self.dealer_hand
            info['dealer_value'] = self._calculate_hand_value(self.dealer_hand)
        
        # Backward compatibility for single-player
        if self.num_players == 1:
            self.player_hand = self.player_hands[0]
        
        return next_state, reward, self.done, info
    
    def render(self, mode: str = 'human') -> None:
        """
        Render the current game state.
        
        Args:
            mode: Rendering mode (only 'human' supported)
        """
        print("\n" + "="*60)
        
        # Multi-player rendering
        if self.num_players > 1:
            print(f"Round {self.current_round + 1}/{self.rounds_per_game}")
            print("-" * 60)
            for pid in range(self.num_players):
                phand = self.player_hands[pid]
                pvalue = self._calculate_hand_value(phand) if phand else 0
                status = "DONE" if self.players_done[pid] else ("CURRENT" if pid == self.current_player else "WAITING")
                print(f"Player {pid + 1}: {phand} (value: {pvalue}) [{status}]")
                if self.is_split_hand[pid]:
                    print(f"  (Split hand)")
                if self.is_doubled[pid]:
                    print(f"  (Doubled)")
        else:
            # Single-player rendering (backward compatible)
            player_value = self._calculate_hand_value(self.player_hand) if self.player_hand else 0
            print(f"Player hand: {self.player_hand} (value: {player_value})")
            if self.is_split_hand[0]:
                print("(Split hand)")
            if self.is_doubled[0]:
                print("(Doubled)")
        
        print("-" * 60)
        if self.done:
            dealer_value = self._calculate_hand_value(self.dealer_hand)
            print(f"Dealer hand: {self.dealer_hand} (value: {dealer_value})")
        else:
            if self.dealer_hand:
                print(f"Dealer shows: {self.dealer_hand[0]}")
        print("="*60)


# ============================================================================
# SIMPLE TEST
# ============================================================================
if __name__ == "__main__":
    """Test the environment with random actions."""
    env = BlackjackEnv()
    
    print("Testing Blackjack Environment")
    print("="*60)
    
    num_episodes = 5
    
    for episode in range(num_episodes):
        state = env.reset()
        done = False
        total_reward = 0
        
        print(f"\n{'='*60}")
        print(f"Episode {episode + 1}")
        print(f"{'='*60}")
        
        step_count = 0
        while not done:
            # Render current state
            env.render()
            
            # Get legal actions
            legal_actions = list(state['legal_actions'].keys())
            print(f"Legal actions: {[env._action_to_string(a) for a in legal_actions]}")
            
            # Choose random legal action
            action = random.choice(legal_actions)
            action_name = env._action_to_string(action)
            print(f"Action taken: {action_name}")
            
            # Execute action
            state, reward, done, info = env.step(action)
            total_reward += reward
            step_count += 1
            
            print(f"Reward: {reward:+.2f}")
            
            if done:
                env.render()
                print(f"Result: {info['result']}")
        
        print(f"\nEpisode finished in {step_count} steps")
        print(f"Total reward: {total_reward:+.2f}")
