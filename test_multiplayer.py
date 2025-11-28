#!/usr/bin/env python
"""
Multi-Player Blackjack Environment Test Suite

Tests all multi-player features without requiring matplotlib or rlcard.
"""

from blackjack_env import BlackjackEnv
import numpy as np

def test_single_player_backward_compatibility():
    """Test that single-player mode still works (backward compatibility)."""
    print("\n" + "="*60)
    print("TEST 1: Single-Player Backward Compatibility")
    print("="*60)
    
    env = BlackjackEnv(num_players=1, num_decks=1)
    state = env.reset()
    
    print(f"✓ State shape: {state['obs'].shape} (expected: (7,))")
    assert state['obs'].shape[0] == 7, "Single-player state should have 7 features"
    
    # Play a few actions
    done = False
    steps = 0
    while not done and steps < 10:
        action = list(state['legal_actions'].keys())[0]  # Take first legal action
        state, reward, done, info = env.step(action)
        steps += 1
    
    print(f"✓ Episode completed in {steps} steps, reward: {reward:+.2f}")
    print("✓ PASS: Single-player mode works!")
    return True

def test_multi_player_basic():
    """Test basic multi-player functionality."""
    print("\n" + "="*60)
    print("TEST 2: Multi-Player Basic Functionality (3 players)")
    print("="*60)
    
    env = BlackjackEnv(num_players=3, num_decks=2)
    state = env.reset()
    
    expected_features = 7 + (3-1) * 2  # 7 base + 2 other players * 2 features
    print(f"✓ State shape: {state['obs'].shape} (expected: ({expected_features},))")
    assert state['obs'].shape[0] == expected_features, f"3-player state should have {expected_features} features"
    
    # Verify all players have hands
    assert len(env.player_hands) == 3, "Should have 3 player hands"
    for i, hand in enumerate(env.player_hands):
        assert len(hand) == 2, f"Player {i} should start with 2 cards"
        print(f"  Player {i+1}: {hand}")
    
    print(f"  Dealer shows: {env.dealer_hand[0]}")
    print("✓ PASS: Multi-player initialization works!")
    return True

def test_multi_player_game_flow():
    """Test complete multi-player game flow."""
    print("\n" + "="*60)
    print("TEST 3: Multi-Player Game Flow")
    print("="*60)
    
    env = BlackjackEnv(num_players=2, num_decks=1)
    state = env.reset()
    
    done = False
    steps = 0
    max_steps = 20
    
    print("Playing game...")
    while not done and steps < max_steps:
        # Simple strategy: stand if >= 17, else hit
        player_value = state['obs'][0] * 31  # Denormalize 
        
        if player_value >= 17:
            action = 1  # STAND
        else:
            action = 0  # HIT (if legal)
        
        # Make sure action is legal
        if action not in state['legal_actions']:
            action = list(state['legal_actions'].keys())[0]
        
        next_state, reward, done, info = env.step(action)
        
        if steps % 5 == 0:
            print(f"  Step {steps}: Player {info.get('player_id', 0)+1}, Action={['HIT','STAND','SPLIT','DOUBLE'][action]}")
        
        state = next_state
        steps += 1
    
    print(f"\n✓ Game completed in {steps} steps")
    
    if 'all_rewards' in info:
        print(f"✓ All players' rewards: {[f'{r:+.1f}' for r in info['all_rewards']]}")
        print(f"✓ Dealer final value: {info['dealer_value']}")
        assert len(info['all_rewards']) == 2, "Should have rewards for 2 players"
    
    print("✓ PASS: Multi-player game flow works!")
    return True

def test_state_includes_other_players():
    """Test that state includes information about other players."""
    print("\n" + "="*60)
    print("TEST 4: State Includes Other Players' Cards")
    print("="*60)
    
    env = BlackjackEnv(num_players=3, num_decks=1)
    state = env.reset()
    
    # State should have:
    # [0]: player value
    # [1]: dealer value  
    # [2]: usable ace
    # [3]: is pair
    # [4]: can double
    # [5]: num cards
    # [6]: round progress
    # [7,8]: player 2 (value, usable ace)
    # [9,10]: player 3 (value, usable ace)
    
    print(f"State vector: {state['obs']}")
    print(f"  Features 0-6: Current player info")
    print(f"  Features 7-8: Player 2 info (value={state['obs'][7]*31:.1f}, usable_ace={state['obs'][8]})")
    print(f"  Features 9-10: Player 3 info (value={state['obs'][9]*31:.1f}, usable_ace={state['obs'][10]})")
    
    # Verify other player values are non-zero (they have cards)
    assert state['obs'][7] > 0 or state['obs'][9] > 0, "Other players should have non-zero values"
    
    print("✓ PASS: State correctly includes other players' visible cards!")
    return True

def test_dealer_hand_visibility():
    """Test that all players can see dealer's visible card."""
    print("\n" + "="*60)
    print("TEST 5: Dealer Card Visibility")
    print("="*60)
    
    env = BlackjackEnv(num_players=2, num_decks=1)
    env.reset()
    
    # All players should see the same dealer card
    state_p1 = env._get_state(player_id=0)
    state_p2 = env._get_state(player_id=1)
    
    dealer_card_p1 = state_p1['obs'][1]  # Feature 1 is dealer card
    dealer_card_p2 = state_p2['obs'][1]
    
    print(f"Player 1 sees dealer card: {dealer_card_p1 * 11:.0f}")
    print(f"Player 2 sees dealer card: {dealer_card_p2 * 11:.0f}")
    print(f"Actual dealer visible card: {env.dealer_hand[0]}")
    
    assert dealer_card_p1 == dealer_card_p2, "Both players should see same dealer card"
    
    print("✓ PASS: Dealer card visibility works!")
    return True

def main():
    """Run all tests."""
    print("\n" + "="*80)
    print(" MULTI-PLAYER BLACKJACK ENVIRONMENT - COMPREHENSIVE TEST SUITE")
    print("="*80)
    
    tests = [
        test_single_player_backward_compatibility,
        test_multi_player_basic,
        test_multi_player_game_flow,
        test_state_includes_other_players,
        test_dealer_hand_visibility,
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append((test.__name__, result))
        except Exception as e:
            print(f"✗ FAIL: {test.__name__}")
            print(f"  Error: {e}")
            results.append((test.__name__, False))
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")
    
    print("="*80)
    print(f"Results: {passed}/{total} tests passed")
    print("="*80)
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED! Multi-player implementation is working correctly!")
        return 0
    else:
        print(f"\n⚠ {total - passed} test(s) failed. Please review errors above.")
        return 1

if __name__ == "__main__":
    exit(main())
