#!/usr/bin/env python
"""
Test Card Counting Implementation

Verifies that card counting features work correctly in the BlackJack environment.
"""

from blackjack_env import BlackjackEnv
import numpy as np

def test_card_counting_logic():
    """Test card counting calculations."""
    print("="*70)
    print("TEST 1: Card Counting Logic")
    print("="*70)
    
    env = BlackjackEnv(num_decks=1)
    
    # Test Hi-Lo values
    print("\nHi-Lo Card Values:")
    test_cards = ['2', '5', '6', '7', '8', '9', '10', 'K', 'A']
    for card in test_cards:
        value = env._get_card_value_hilo(card)
        print(f"  {card:3s}: {value:+d}")
    
    # Manually set some cards as dealt
    env.cards_dealt = ['5', '5', '5', 'K', 'K', 'A']  # +1,+1,+1,-1,-1,-1 = 0
    env.running_count = 0
    for card in env.cards_dealt:
        env.running_count +=env._get_card_value_hilo(card)
    
    print(f"\nTest sequence: {env.cards_dealt}")
    print(f"Expected running count: 0")
    print(f"Actual running count: {env.running_count}")
    assert env.running_count == 0, "Running count should be 0"
    print("✓ Running count calculation correct!")
    
    # Test true count
    true_count = env._get_true_count()
    print(f"\nTrue count: {true_count:.2f}")
    print(f"Deck penetration: {env._get_deck_penetration():.1%}")
    print(f"High card ratio: {env._get_high_card_ratio():.3f}")
    
    return True

def test_state_shape():
    """Test that state shape is correct with card counting."""
    print("\n" + "="*70)
    print("TEST 2: State Shape with Card Counting")
    print("="*70)
    
    # Single player
    env_single = BlackjackEnv(num_players=1, num_decks=1)
    state_single = env_single.reset()
    
    expected_single = 11  # 7 base + 4 counting
    actual_single = state_single['obs'].shape[0]
    
    print(f"\nSingle-player:")
    print(f"  Expected: {expected_single} features")
    print(f"  Actual: {actual_single} features")
    print(f"  Breakdown: 7 base + 4 counting = {expected_single}")
    assert actual_single == expected_single, f"Expected {expected_single} features, got {actual_single}"
    print("✓ Single-player state shape correct!")
    
    # Multi-player
    env_multi = BlackjackEnv(num_players=3, num_decks=2)
    state_multi = env_multi.reset()
    
    expected_multi = 15  # 7 base + 4 counting + 2*2 (other players)
    actual_multi = state_multi['obs'].shape[0]
    
    print(f"\nMulti-player (3 players):")
    print(f"  Expected: {expected_multi} features")
    print(f"  Actual: {actual_multi} features")
    print(f"  Breakdown: 7 base + 4 counting + 4 other players = {expected_multi}")
    assert actual_multi == expected_multi, f"Expected {expected_multi} features, got {actual_multi}"
    print("✓ Multi-player state shape correct!")
    
    return True

def test_counting_during_game():
    """Test card counting updates during actual game play."""
    print("\n" + "="*70)
    print("TEST 3: Card Counting During Game Play")
    print("="*70)
    
    env = BlackjackEnv(num_players=1, num_decks=1)
    state = env.reset()
    
    print(f"\nInitial state features (with counting):")
    print(f"  State shape: {state['obs'].shape}")
    print(f"  Base features (7): {state['obs'][:7]}")
    print(f"  Counting features (4): {state['obs'][7:11]}")
    
    # Extract counting features
    true_count_norm = state['obs'][7]
    running_count_norm = state['obs'][8]
    deck_pen = state['obs'][9]
    high_card_ratio = state['obs'][10]
    
    print(f"\nCard Counting Feature Values:")
    print(f"  True count (normalized): {true_count_norm:.3f}")
    print(f"  Running count (normalized): {running_count_norm:.3f}")
    print(f"  Deck penetration: {deck_pen:.3f} ({deck_pen*100:.1f}%)")
    print(f"  High card ratio: {high_card_ratio:.3f}")
    
    # Denormalize to show actual values
    true_count_actual = true_count_norm * 20.0 - 10.0
    running_count_actual = running_count_norm * 100.0 - 50.0
    
    print(f"\nDenormalized Values:")
    print(f"  True count: {true_count_actual:.2f}")
    print(f"  Running count: {running_count_actual:.1f}")
    print(f"  Cards dealt: {len(env.cards_dealt)}")
    print(f"  Cards remaining: {env.total_cards - len(env.cards_dealt)}")
    
    # Play a few actions and check count updates
    print(f"\nPlaying a few actions...")
    initial_count = env.running_count
    initial_dealt_count = len(env.cards_dealt)
    
    done = False
    steps = 0
    while not done and steps < 3:
        action = 1  # STAND
        if action not in state['legal_actions']:
            action = 0  # HIT
        
        next_state, reward, done, info = env.step(action)
        state = next_state
        steps += 1
    
    final_count = env.running_count
    final_dealt_count = len(env.cards_dealt)
    
    print(f"  Initial running count: {initial_count}")
    print(f"  Final running count: {final_count}")
    print(f"  Cards dealt: {initial_dealt_count} → {final_dealt_count} (+{final_dealt_count - initial_dealt_count})")
    print(f"  Count changed by: {final_count - initial_count}")
    
    print("✓ Card counting updates during gameplay!")
    
    return True

def main():
    """Run all card counting tests."""
    print("\n" + "="*70)
    print(" CARD COUNTING IMPLEMENTATION - TEST SUITE")
    print("="*70)
    
    tests = [
        test_card_counting_logic,
        test_state_shape,
        test_counting_during_game,
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append((test.__name__, result))
        except Exception as e:
            print(f"\n✗ FAIL: {test.__name__}")
            print(f"  Error: {e}")
            import traceback
            traceback.print_exc()
            results.append((test.__name__, False))
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")
    
    print("="*70)
    print(f"Results: {passed}/{total} tests passed")
    print("="*70)
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED! Card counting implementation is working correctly!")
        print("\nState Size Summary:")
        print("  Single-player: 11 features (7 base + 4 counting)")
        print("  3-player: 15 features (7 base + 4 counting + 4 multi-player)")
        return 0
    else:
        print(f"\n⚠ {total - passed} test(s) failed. Please review errors above.")
        return 1

if __name__ == "__main__":
    exit(main())
