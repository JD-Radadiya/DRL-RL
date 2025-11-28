# Blackjack Deep Reinforcement Learning 🃏🤖

Train a Deep Q-Network (DQN) agent to play Blackjack using PyTorch and custom game environment.

## Overview

This project implements a complete deep reinforcement learning system for Blackjack:
- **4 Actions**: Hit, Stand, Split, Double Down
- **Custom Rewards**: Scaled rewards for split and double actions
- **Double DQN**: Reduces overestimation bias
- **Experience Replay**: Improves training stability
- **Target Network**: Provides stable Q-value targets

## Project Structure

```
BlackJack-DRL-JDR/
├── dqn_agent.py          # DQN agent implementation (PyTorch)
├── blackjack_env.py      # Blackjack game environment
├── train_blackjack.py    # Training script
├── play_blackjack.py     # Evaluation script
├── checkpoints/          # Saved models (created during training)
└── plots/                # Training progress plots (created during training)
```

## Installation

### Prerequisites

```bash
# Python 3.7 or higher required
python --version
```

### Install Dependencies

```bash
# Install PyTorch (CPU version)
pip install torch torchvision

# Install NumPy
pip install numpy

# Install Matplotlib (for plotting)
pip install matplotlib

# Optional: Install RLCard (if using utilities)
pip install rlcard
```

## Quick Start

### Step 1: Test the Environment

```bash
python blackjack_env.py
```

This runs 5 test games with random actions to verify the environment works correctly.

### Step 2: Train the Agent

```bash
python train_blackjack.py
```

**Training Configuration:**
- **Episodes**: 100,000
- **Evaluation**: Every 5,000 episodes
- **Checkpoints**: Saved every 10,000 training steps
- **Best Model**: Automatically saved when evaluation improves

**Expected Runtime:**
- On CPU: ~2-4 hours
- On GPU: ~30-60 minutes

**What to Expect:**
- Early episodes: Random exploration, poor performance
- Middle training: Improving strategy, reward increases
- Late training: Near-optimal play, performance plateaus

### Step 3: Evaluate the Trained Agent

```bash
python play_blackjack.py
```

This script:
1. Loads the best trained model
2. Plays 5 demo games with detailed output
3. Evaluates on 1,000 games and shows statistics

## Game Rules

### Actions

| Action | ID | Description | When Available |
|--------|----|-----------  |----------------|
| **Hit** | 0 | Take another card | Always |
| **Stand** | 1 | End turn with current hand | Always |
| **Split** | 2 | Split pair into two hands | Only with pairs |
| **Double** | 3 | Double bet, take one card | Only on initial 2 cards |

### Reward Structure

| Outcome | Reward |
|---------|--------|
| Win | +1.0 |
| Lose | -1.0 |
| Draw | 0.0 |
| **Split & Win** | **+1.5** |
| **Split & Lose** | **-1.75** |
| **Double & Win** | **+2.0** |
| **Double & Lose** | **-2.0** |

### State Representation

The agent observes a 6-dimensional state vector:
1. **Player hand value** (0-31, normalized)
2. **Dealer visible card** (1-11, normalized)
3. **Has usable ace** (0 or 1)
4. **Is pair** (0 or 1)
5. **Can double** (0 or 1)
6. **Number of cards** (2-5+, normalized)

## Training Configuration

### Default Hyperparameters

```python
REPLAY_MEMORY_SIZE = 50000      # Experience buffer size
REPLAY_MEMORY_INIT_SIZE = 1000  # Initial experiences before training
UPDATE_TARGET_EVERY = 1000      # Target network update frequency
DISCOUNT_FACTOR = 0.99          # Future reward importance (gamma)
EPSILON_START = 1.0             # Initial exploration rate
EPSILON_END = 0.05              # Final exploration rate
EPSILON_DECAY_STEPS = 50000     # Epsilon decay duration
BATCH_SIZE = 32                 # Training batch size
LEARNING_RATE = 0.0001          # Adam optimizer learning rate
MLP_LAYERS = [128, 128, 64]     # Neural network architecture
```

### Customization

Edit `train_blackjack.py` and modify the `Config` class:

```python
class Config:
    NUM_EPISODES = 200000         # Train for longer
    EPSILON_DECAY_STEPS = 100000  # Slower exploration decay
    MLP_LAYERS = [256, 256, 128]  # Larger network
    LEARNING_RATE = 0.00005       # Lower learning rate
```

## Monitoring Training

### Console Output

```
Episode   1000 | R: +1.00 | Avg(100): +0.15 | ε: 0.950 | Steps:   4 | Total Steps:    4523
Episode   2000 | R: -1.00 | Avg(100): +0.08 | ε: 0.900 | Steps:   3 | Total Steps:    9104
...
```

**Legend:**
- **Ep**: Episode number
- **R**: Current episode reward
- **Avg(100)**: Average reward over last 100 episodes
- **ε**: Current epsilon (exploration rate)
- **Steps**: Steps in current episode
- **Total Steps**: Cumulative environment steps

### Evaluation Output

```
==============================================================
EVALUATION at Episode 5000
==============================================================
Average Reward: +0.025 ± 0.956
Win Rate:  44.2%
Lose Rate: 48.5%
Draw Rate:  7.3%

Action Distribution:
  Hit:    45.2%
  Stand:  51.3%
  Split:   1.8%
  Double:  1.7%
==============================================================
```

### Training Plots

Plots are automatically saved to `./plots/training_progress.png`:
- Training rewards (smoothed)
- Evaluation average reward
- Win rate over time
- Recent reward distribution

## Expected Performance

### Benchmark: Basic Strategy

Optimal Blackjack basic strategy achieves:
- **Win Rate**: ~42-44%
- **House Edge**: ~0.5%
- **Average Reward**: -0.01 to -0.02 per game

### Target Performance

A well-trained agent should achieve:
- **Win Rate**: 40-45%
- **Average Reward**: -0.02 to +0.05
- **Convergence**: After 50,000-100,000 episodes

## Advanced Usage

### Resume Training from Checkpoint

```python
import torch
from dqn_agent import DQNAgent
from blackjack_env import BlackjackEnv

# Load checkpoint
checkpoint = torch.load('./checkpoints/checkpoint_dqn.pt')
agent = DQNAgent.from_checkpoint(checkpoint)
env = BlackjackEnv()

# Continue training
for episode in range(10000):
    state = env.reset()
    # ... training loop
```

### Adjust Number of Decks

```python
env = BlackjackEnv(num_decks=6)  # Use 6 decks (casino standard)
```

### Export Best Model

```bash
# Best model is saved at:
./checkpoints/best_model.pt
```

## Troubleshooting

### Issue: Training is slow

**Solution:**
- Reduce `NUM_EPISODES` for faster testing
- Use GPU if available (automatically detected)
- Reduce network size: `MLP_LAYERS = [64, 64]`

### Issue: Agent not improving

**Possible causes:**
1. **Insufficient exploration**: Increase `EPSILON_DECAY_STEPS`
2. **Learning rate too high/low**: Try 0.00005 or 0.0005
3. **Not enough training**: Increase `NUM_EPISODES`

### Issue: Import error for `rlcard`

**Solution:**
The DQN agent imports `rlcard.utils.utils` but doesn't use it. You can either:

```bash
# Option 1: Install RLCard
pip install rlcard

# Option 2: Comment out the import in dqn_agent.py (line 36)
# from rlcard.utils.utils import remove_illegal
```

## Understanding the Output

### Q-Values

When playing games, Q-values represent the estimated future reward for each action:

```
Q-values:
  hit    : +0.245
  stand  : +0.512 ←  (Agent chooses this)
  split  : -0.123
  double : +0.089
```

Higher Q-value = Better expected outcome

### Action Distribution

- **High Hit %**: Agent is often in situations requiring more cards
- **High Stand %**: Agent frequently stays with current hand
- **Low Split/Double %**: These situations are rare in Blackjack

## Project Components Explained

### `dqn_agent.py`
- Implements Double DQN algorithm
- Experience replay buffer
- Target network management
- Epsilon-greedy exploration

### `blackjack_env.py`
- Complete Blackjack game logic
- 4-action support with legal action masking
- Custom reward structure
- State representation for DQN

### `train_blackjack.py`
- Training loop orchestration
- Periodic evaluation
- Checkpoint management
- Progress visualization

### `play_blackjack.py`
- Load trained models
- Interactive gameplay
- Performance statistics
- Comparison with basic strategy

## Citation

If you use this code, please credit:

```
DQN Agent based on:
- Matthew Judell (2019)
- DATA Lab at Texas A&M University (2019)
- Denny Britz (2016)
```

## License

MIT License - See individual file headers for details.

## Future Improvements

- [ ] Multi-hand split support (currently plays one hand after split)
- [ ] Card counting features in state representation
- [ ] Bankroll management
- [ ] Multiple simultaneous players
- [ ] GUI for interactive play
- [ ] Compare with other RL algorithms (PPO, A3C)

---

**Happy Training! 🎰🤖**
