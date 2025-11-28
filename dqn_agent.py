import os
import random
import numpy as np
import torch
import torch.nn as nn
from collections import namedtuple
from copy import deepcopy
from typing import List, Tuple, Dict, Optional

# Note: rlcard import not needed for our implementation
# from rlcard.utils.utils import remove_illegal

# ============================================================================
# DATA STRUCTURES
# ============================================================================

# Named tuple for storing experience transitions in replay memory
# Each transition contains: state, action taken, reward received, next state,
# whether episode ended, and legal actions available in next state
Transition = namedtuple('Transition', [
    'state',          # Current state observation
    'action',         # Action taken
    'reward',         # Reward received
    'next_state',     # Resulting state
    'done',           # Episode termination flag
    'legal_actions'   # Available actions in next state
])


# ============================================================================
# DQN AGENT CLASS
# ============================================================================

class DQNAgent:
    """
    Deep Q-Network Agent using Double DQN algorithm with experience replay.
    
    This agent learns to play games by:
    1. Storing experiences in a replay buffer
    2. Sampling random batches to break correlation
    3. Using a target network for stable Q-value targets
    4. Employing epsilon-greedy exploration
    
    The Double DQN improvement uses the online network to select actions
    and the target network to evaluate them, reducing overestimation bias.
    """
    
    def __init__(
        self,
        replay_memory_size: int = 20000,
        replay_memory_init_size: int = 100,
        update_target_estimator_every: int = 1000,
        discount_factor: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.1,
        epsilon_decay_steps: int = 20000,
        batch_size: int = 32,
        num_actions: int = 4,
        state_shape: Optional[List[int]] = None,
        train_every: int = 1,
        mlp_layers: Optional[List[int]] = None,
        learning_rate: float = 0.00005,
        device: Optional[torch.device] = None,
        save_path: Optional[str] = None,
        save_every: float = float('inf')
    ):
        """
        Initialize the DQN Agent with hyperparameters.
        
        Args:
            replay_memory_size: Maximum number of transitions to store in replay buffer.
                                Older experiences are discarded when buffer is full.
            
            replay_memory_init_size: Number of random experiences to collect before
                                     training begins. This ensures diverse initial data.
            
            update_target_estimator_every: Frequency (in training steps) to copy weights
                                           from Q-network to target network. Higher values
                                           provide more stable targets but slower adaptation.
            
            discount_factor: Gamma (γ) in Bellman equation. Determines importance of
                            future rewards. Range [0, 1]. Higher values prioritize
                            long-term rewards.
            
            epsilon_start: Initial exploration rate. 1.0 means fully random actions.
            
            epsilon_end: Final exploration rate after decay. Minimum randomness maintained.
            
            epsilon_decay_steps: Number of steps over which epsilon decays linearly
                                from epsilon_start to epsilon_end.
            
            batch_size: Number of transitions sampled from replay buffer for each
                       training update.
            
            num_actions: Total number of possible actions in the environment.
            
            state_shape: Dimensions of the state observation (e.g., [4] for CartPole).
            
            train_every: Train the network every N environment steps. Higher values
                        reduce computational cost but slower learning.
            
            mlp_layers: List defining hidden layer sizes for the Q-network.
                       Example: [128, 128] creates two hidden layers with 128 units each.
            
            learning_rate: Step size for gradient descent optimizer (Adam).
            
            device: PyTorch device (CPU or CUDA). Auto-detected if None.
            
            save_path: Directory path for saving model checkpoints.
            
            save_every: Save checkpoint every N training steps.
        """
        
        # ====================================================================
        # CONFIGURATION FLAGS
        # ====================================================================
        self.use_raw = False  # Flag for raw state representation (not used here)
        
        # ====================================================================
        # HYPERPARAMETERS
        # ====================================================================
        self.replay_memory_init_size = replay_memory_init_size
        self.update_target_estimator_every = update_target_estimator_every
        self.discount_factor = discount_factor
        self.epsilon_decay_steps = epsilon_decay_steps
        self.batch_size = batch_size
        self.num_actions = num_actions
        self.train_every = train_every
        
        # ====================================================================
        # DEVICE CONFIGURATION
        # ====================================================================
        # Automatically use GPU if available, otherwise CPU
        if device is None:
            self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        # ====================================================================
        # TRAINING COUNTERS
        # ====================================================================
        self.total_t = 0   # Total environment steps taken (across all episodes)
        self.train_t = 0   # Total training updates performed
        
        # ====================================================================
        # EPSILON DECAY SCHEDULE
        # ====================================================================
        # Create linear decay schedule from epsilon_start to epsilon_end
        # This balances exploration (high epsilon) early and exploitation (low epsilon) later
        self.epsilons = np.linspace(epsilon_start, epsilon_end, epsilon_decay_steps)
        
        # ====================================================================
        # NEURAL NETWORKS
        # ====================================================================
        # Q-Network: The primary network being trained to estimate Q-values
        self.q_estimator = Estimator(
            num_actions=num_actions,
            learning_rate=learning_rate,
            state_shape=state_shape,
            mlp_layers=mlp_layers,
            device=self.device
        )
        
        # Target Network: A slowly-updated copy of Q-network for stable targets
        # This prevents the "moving target" problem in Q-learning
        self.target_estimator = Estimator(
            num_actions=num_actions,
            learning_rate=learning_rate,
            state_shape=state_shape,
            mlp_layers=mlp_layers,
            device=self.device
        )
        
        # ====================================================================
        # REPLAY MEMORY
        # ====================================================================
        # Experience replay buffer to store and sample past transitions
        self.memory = Memory(replay_memory_size, batch_size)
        
        # ====================================================================
        # CHECKPOINT MANAGEMENT
        # ====================================================================
        self.save_path = save_path
        self.save_every = save_every
    
    # ========================================================================
    # TRAINING METHODS
    # ========================================================================
    
    def feed(self, ts: Tuple) -> None:
        """
        Process a transition and potentially train the agent.
        
        This method implements a two-stage learning process:
        Stage 1 (Initialization): Populate replay memory with random experiences
                                   without training. This ensures diverse initial data.
        Stage 2 (Training): Once memory is sufficiently populated, train every
                           'train_every' steps.
        
        Args:
            ts: Tuple containing (state, action, reward, next_state, done)
                - state: Dict with 'obs' (observation) and 'legal_actions'
                - action: Integer action ID
                - reward: Float reward value
                - next_state: Dict with 'obs' and 'legal_actions'
                - done: Boolean indicating episode termination
        """
        # Unpack the transition tuple
        (state, action, reward, next_state, done) = tuple(ts)
        
        # Store transition in replay memory
        self.feed_memory(
            state=state['obs'],
            action=action,
            reward=reward,
            next_state=next_state['obs'],
            legal_actions=list(next_state['legal_actions'].keys()),
            done=done
        )
        
        # Increment total timestep counter
        self.total_t += 1
        
        # Check if we should train
        # Only train after initialization phase and at specified intervals
        steps_since_init = self.total_t - self.replay_memory_init_size
        if steps_since_init >= 0 and steps_since_init % self.train_every == 0:
            self.train()
    
    def train(self) -> float:
        """
        Perform one training step using Double DQN algorithm.
        
        Double DQN Algorithm:
        1. Sample random batch from replay memory
        2. Use Q-network to SELECT best next actions (argmax)
        3. Use Target-network to EVALUATE those actions (Q-values)
        4. Compute TD targets: r + γ * Q_target(s', argmax_a Q(s', a))
        5. Update Q-network to minimize MSE between Q(s,a) and TD target
        
        This decoupling of selection and evaluation reduces overestimation bias
        compared to standard DQN.
        
        Returns:
            loss: Mean squared error loss for this training batch
        """
        # ====================================================================
        # SAMPLE BATCH FROM REPLAY MEMORY
        # ====================================================================
        (state_batch, action_batch, reward_batch, 
         next_state_batch, done_batch, legal_actions_batch) = self.memory.sample()
        
        # ====================================================================
        # DOUBLE DQN: ACTION SELECTION (using Q-network)
        # ====================================================================
        # Compute Q-values for next states using the online Q-network
        q_values_next = self.q_estimator.predict_nograd(next_state_batch)
        
        # Mask illegal actions by setting their Q-values to -infinity
        # This ensures only legal actions are selected
        legal_actions = []
        for b in range(self.batch_size):
            # Convert batch-relative indices to flat indices
            legal_actions.extend([
                i + b * self.num_actions 
                for i in legal_actions_batch[b]
            ])
        
        # Create masked Q-values array
        masked_q_values = -np.inf * np.ones(
            self.num_actions * self.batch_size, 
            dtype=float
        )
        masked_q_values[legal_actions] = q_values_next.flatten()[legal_actions]
        masked_q_values = masked_q_values.reshape((self.batch_size, self.num_actions))
        
        # Select best actions according to Q-network
        best_actions = np.argmax(masked_q_values, axis=1)
        
        # ====================================================================
        # DOUBLE DQN: ACTION EVALUATION (using Target-network)
        # ====================================================================
        # Evaluate the selected actions using the target network
        q_values_next_target = self.target_estimator.predict_nograd(next_state_batch)
        
        # Compute TD targets using Bellman equation:
        # Q(s,a) = r + γ * Q_target(s', argmax_a Q(s', a))
        # Note: done_batch is inverted because terminal states have no future value
        target_batch = (
            reward_batch + 
            np.invert(done_batch).astype(np.float32) * 
            self.discount_factor * 
            q_values_next_target[np.arange(self.batch_size), best_actions]
        )
        
        # ====================================================================
        # GRADIENT DESCENT UPDATE
        # ====================================================================
        state_batch = np.array(state_batch)
        loss = self.q_estimator.update(state_batch, action_batch, target_batch)
        
        # Print training progress
        print(f'\rINFO - Step {self.total_t}, rl-loss: {loss}', end='')
        
        # ====================================================================
        # UPDATE TARGET NETWORK
        # ====================================================================
        # Periodically copy Q-network weights to target network
        # This provides stable targets for training
        if self.train_t % self.update_target_estimator_every == 0:
            self.target_estimator = deepcopy(self.q_estimator)
            print("\nINFO - Copied model parameters to target network.")
        
        # Increment training counter
        self.train_t += 1
        
        # ====================================================================
        # SAVE CHECKPOINT
        # ====================================================================
        if self.save_path and self.train_t % self.save_every == 0:
            self.save_checkpoint(self.save_path)
            print("\nINFO - Saved model checkpoint.")
        
        return loss
    
    # ========================================================================
    # ACTION SELECTION METHODS
    # ========================================================================
    
    def step(self, state: Dict) -> int:
        """
        Select action during training using epsilon-greedy policy.
        
        Epsilon-greedy balances exploration and exploitation:
        - With probability epsilon: select random action (exploration)
        - With probability 1-epsilon: select best action (exploitation)
        
        The best action gets additional probability mass (1-epsilon) to ensure
        it's selected most often while still exploring other actions.
        
        Args:
            state: Dictionary containing:
                   - 'obs': State observation array
                   - 'legal_actions': Dict of legal action IDs
        
        Returns:
            action: Integer action ID selected by epsilon-greedy policy
        """
        # Get Q-values for all actions (illegal actions masked to -inf)
        q_values = self.predict(state)
        
        # Get current epsilon value based on training progress
        epsilon = self.epsilons[min(self.total_t, self.epsilon_decay_steps - 1)]
        
        # Get list of legal actions
        legal_actions = list(state['legal_actions'].keys())
        
        # Initialize probability distribution
        # Start with uniform exploration probability for all legal actions
        probs = np.ones(len(legal_actions), dtype=float) * epsilon / len(legal_actions)
        
        # Add exploitation probability to best action
        best_action_idx = legal_actions.index(np.argmax(q_values))
        probs[best_action_idx] += (1.0 - epsilon)
        
        # Sample action according to probability distribution
        action_idx = np.random.choice(np.arange(len(probs)), p=probs)
        
        return legal_actions[action_idx]
    
    def eval_step(self, state: Dict) -> Tuple[int, Dict]:
        """
        Select action during evaluation (no exploration).
        
        During evaluation, we want to assess the agent's learned policy
        without exploration noise. This method always selects the action
        with highest Q-value.
        
        Args:
            state: Dictionary containing:
                   - 'obs': State observation array
                   - 'legal_actions': Dict of legal action IDs
                   - 'raw_legal_actions': Human-readable action names
        
        Returns:
            best_action: Integer action ID with highest Q-value
            info: Dictionary containing Q-values for all legal actions
        """
        # Get Q-values for all actions
        q_values = self.predict(state)
        
        # Select action with highest Q-value (pure exploitation)
        best_action = np.argmax(q_values)
        
        # Prepare info dictionary with Q-values for analysis
        info = {}
        info['values'] = {
            state['raw_legal_actions'][i]: float(q_values[list(state['legal_actions'].keys())[i]])
            for i in range(len(state['legal_actions']))
        }
        
        return best_action, info
    
    def predict(self, state: Dict) -> np.ndarray:
        """
        Predict Q-values for all actions, masking illegal actions.
        
        Illegal actions are assigned Q-value of negative infinity to ensure
        they are never selected by argmax or epsilon-greedy policy.
        
        Args:
            state: Dictionary containing:
                   - 'obs': State observation array
                   - 'legal_actions': Dict of legal action IDs
        
        Returns:
            masked_q_values: Array of Q-values with illegal actions set to -inf
        """
        # Get Q-values from network (add batch dimension)
        q_values = self.q_estimator.predict_nograd(
            np.expand_dims(state['obs'], 0)
        )[0]
        
        # Initialize all Q-values to -infinity
        masked_q_values = -np.inf * np.ones(self.num_actions, dtype=float)
        
        # Set Q-values for legal actions
        legal_actions = list(state['legal_actions'].keys())
        masked_q_values[legal_actions] = q_values[legal_actions]
        
        return masked_q_values
    
    # ========================================================================
    # MEMORY MANAGEMENT
    # ========================================================================
    
    def feed_memory(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        legal_actions: List[int],
        done: bool
    ) -> None:
        """
        Store a transition in the replay memory buffer.
        
        Args:
            state: Current state observation
            action: Action taken
            reward: Reward received
            next_state: Resulting state
            legal_actions: Available actions in next state
            done: Whether episode terminated
        """
        self.memory.save(state, action, reward, next_state, legal_actions, done)
    
    # ========================================================================
    # DEVICE MANAGEMENT
    # ========================================================================
    
    def set_device(self, device: torch.device) -> None:
        """
        Change the computing device (CPU/GPU) for all networks.
        
        Args:
            device: PyTorch device to use
        """
        self.device = device
        self.q_estimator.device = device
        self.target_estimator.device = device
    
    # ========================================================================
    # CHECKPOINT MANAGEMENT
    # ========================================================================
    
    def checkpoint_attributes(self) -> Dict:
        """
        Collect all agent attributes needed for saving/restoring.
        
        This creates a complete snapshot of the agent's state including:
        - Network weights and optimizer state
        - Replay memory contents
        - Training progress counters
        - All hyperparameters
        
        Returns:
            Dictionary containing all checkpoint data
        """
        return {
            'agent_type': 'DQNAgent',
            'q_estimator': self.q_estimator.checkpoint_attributes(),
            'memory': self.memory.checkpoint_attributes(),
            'total_t': self.total_t,
            'train_t': self.train_t,
            'replay_memory_init_size': self.replay_memory_init_size,
            'update_target_estimator_every': self.update_target_estimator_every,
            'discount_factor': self.discount_factor,
            'epsilon_start': self.epsilons.min(),
            'epsilon_end': self.epsilons.max(),
            'epsilon_decay_steps': self.epsilon_decay_steps,
            'batch_size': self.batch_size,
            'num_actions': self.num_actions,
            'train_every': self.train_every,
            'device': self.device,
            'save_path': self.save_path,
            'save_every': self.save_every
        }
    
    @classmethod
    def from_checkpoint(cls, checkpoint: Dict) -> 'DQNAgent':
        """
        Restore agent from a saved checkpoint.
        
        This allows resuming training or loading a trained agent for evaluation.
        
        Args:
            checkpoint: Dictionary created by checkpoint_attributes()
        
        Returns:
            Restored DQNAgent instance
        """
        print("\nINFO - Restoring model from checkpoint...")
        
        # Create new agent instance with saved hyperparameters
        agent_instance = cls(
            replay_memory_size=checkpoint['memory']['memory_size'],
            replay_memory_init_size=checkpoint['replay_memory_init_size'],
            update_target_estimator_every=checkpoint['update_target_estimator_every'],
            discount_factor=checkpoint['discount_factor'],
            epsilon_start=checkpoint['epsilon_start'],
            epsilon_end=checkpoint['epsilon_end'],
            epsilon_decay_steps=checkpoint['epsilon_decay_steps'],
            batch_size=checkpoint['batch_size'],
            num_actions=checkpoint['num_actions'],
            state_shape=checkpoint['q_estimator']['state_shape'],
            train_every=checkpoint['train_every'],
            mlp_layers=checkpoint['q_estimator']['mlp_layers'],
            learning_rate=checkpoint['q_estimator']['learning_rate'],
            device=checkpoint['device'],
            save_path=checkpoint['save_path'],
            save_every=checkpoint['save_every'],
        )
        
        # Restore training progress
        agent_instance.total_t = checkpoint['total_t']
        agent_instance.train_t = checkpoint['train_t']
        
        # Restore networks and memory
        agent_instance.q_estimator = Estimator.from_checkpoint(checkpoint['q_estimator'])
        agent_instance.target_estimator = deepcopy(agent_instance.q_estimator)
        agent_instance.memory = Memory.from_checkpoint(checkpoint['memory'])
        
        return agent_instance
    
    def save_checkpoint(self, path: str, filename: str = 'checkpoint_dqn.pt') -> None:
        """
        Save complete agent state to disk.
        
        Args:
            path: Directory path for saving
            filename: Name of checkpoint file
        """
        torch.save(self.checkpoint_attributes(), os.path.join(path, filename))


# ============================================================================
# Q-VALUE ESTIMATOR CLASS
# ============================================================================

class Estimator:
    """
    Neural network for estimating Q-values (action-value function).
    
    This class wraps a PyTorch neural network and provides methods for:
    - Predicting Q-values without gradients (for action selection)
    - Updating network weights via gradient descent (for training)
    - Saving/loading network state
    
    The same architecture is used for both Q-network and Target-network.
    """
    
    def __init__(
        self,
        num_actions: int = 2,
        learning_rate: float = 0.001,
        state_shape: Optional[List[int]] = None,
        mlp_layers: Optional[List[int]] = None,
        device: Optional[torch.device] = None
    ):
        """
        Initialize the Q-value estimator network.
        
        Args:
            num_actions: Number of possible actions (output dimension)
            learning_rate: Learning rate for Adam optimizer
            state_shape: Shape of state observation (input dimension)
            mlp_layers: Hidden layer sizes for MLP
            device: Computing device (CPU/GPU)
        """
        # Store configuration
        self.num_actions = num_actions
        self.learning_rate = learning_rate
        self.state_shape = state_shape
        self.mlp_layers = mlp_layers
        self.device = device
        
        # ====================================================================
        # CREATE NEURAL NETWORK
        # ====================================================================
        # Build Q-network and move to specified device
        qnet = EstimatorNetwork(num_actions, state_shape, mlp_layers)
        qnet = qnet.to(self.device)
        self.qnet = qnet
        
        # Set to evaluation mode by default (no dropout/batch norm training behavior)
        self.qnet.eval()
        
        # ====================================================================
        # INITIALIZE WEIGHTS
        # ====================================================================
        # Use Xavier initialization for better gradient flow
        # Only initialize weight matrices (tensors with >1 dimension)
        for p in self.qnet.parameters():
            if len(p.data.shape) > 1:
                nn.init.xavier_uniform_(p.data)
        
        # ====================================================================
        # SETUP TRAINING COMPONENTS
        # ====================================================================
        # Mean Squared Error loss for Q-learning
        self.mse_loss = nn.MSELoss(reduction='mean')
        
        # Adam optimizer for gradient descent
        self.optimizer = torch.optim.Adam(self.qnet.parameters(), lr=self.learning_rate)
    
    def predict_nograd(self, s: np.ndarray) -> np.ndarray:
        """
        Predict Q-values without computing gradients.
        
        This is used for:
        1. Action selection during environment interaction
        2. Computing target Q-values (which shouldn't affect gradients)
        
        The no_grad context saves memory and computation by not building
        the computation graph.
        
        Args:
            s: State batch of shape (batch_size, state_shape)
        
        Returns:
            Q-values of shape (batch_size, num_actions)
        """
        with torch.no_grad():
            # Convert numpy array to PyTorch tensor
            s = torch.from_numpy(s).float().to(self.device)
            
            # Forward pass through network
            q_as = self.qnet(s).cpu().numpy()
        
        return q_as
    
    def update(self, s: np.ndarray, a: np.ndarray, y: np.ndarray) -> float:
        """
        Update network weights using gradient descent.
        
        This implements the Q-learning update:
        Minimize: (Q(s,a) - y)^2
        where y is the TD target from the Bellman equation
        
        Args:
            s: State batch of shape (batch_size, state_shape)
            a: Action batch of shape (batch_size,) - indices of actions taken
            y: Target Q-values of shape (batch_size,) - TD targets
        
        Returns:
            batch_loss: Mean squared error for this batch
        """
        # Reset gradients from previous update
        self.optimizer.zero_grad()
        
        # Switch to training mode (enables dropout, batch norm training behavior)
        self.qnet.train()
        
        # ====================================================================
        # CONVERT INPUTS TO TENSORS
        # ====================================================================
        s = torch.from_numpy(s).float().to(self.device)
        a = torch.from_numpy(a).long().to(self.device)
        y = torch.from_numpy(y).float().to(self.device)
        
        # ====================================================================
        # FORWARD PASS
        # ====================================================================
        # Get Q-values for all actions: (batch_size, num_actions)
        q_as = self.qnet(s)
        
        # Extract Q-values for actions that were actually taken
        # gather selects Q-values at indices specified by 'a'
        # Result shape: (batch_size,)
        Q = torch.gather(q_as, dim=-1, index=a.unsqueeze(-1)).squeeze(-1)
        
        # ====================================================================
        # BACKWARD PASS
        # ====================================================================
        # Compute loss between predicted Q-values and TD targets
        batch_loss = self.mse_loss(Q, y)
        
        # Compute gradients via backpropagation
        batch_loss.backward()
        
        # Update weights using gradients
        self.optimizer.step()
        
        # Convert loss to Python float for logging
        batch_loss = batch_loss.item()
        
        # Switch back to evaluation mode
        self.qnet.eval()
        
        return batch_loss
    
    def checkpoint_attributes(self) -> Dict:
        """
        Collect network state for checkpointing.
        
        Returns:
            Dictionary containing network weights, optimizer state, and config
        """
        return {
            'qnet': self.qnet.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'num_actions': self.num_actions,
            'learning_rate': self.learning_rate,
            'state_shape': self.state_shape,
            'mlp_layers': self.mlp_layers,
            'device': self.device
        }
    
    @classmethod
    def from_checkpoint(cls, checkpoint: Dict) -> 'Estimator':
        """
        Restore estimator from checkpoint.
        
        Args:
            checkpoint: Dictionary from checkpoint_attributes()
        
        Returns:
            Restored Estimator instance
        """
        # Create new estimator with saved configuration
        estimator = cls(
            num_actions=checkpoint['num_actions'],
            learning_rate=checkpoint['learning_rate'],
            state_shape=checkpoint['state_shape'],
            mlp_layers=checkpoint['mlp_layers'],
            device=checkpoint['device']
        )
        
        # Restore network weights and optimizer state
        estimator.qnet.load_state_dict(checkpoint['qnet'])
        estimator.optimizer.load_state_dict(checkpoint['optimizer'])
        
        return estimator


# ============================================================================
# NEURAL NETWORK ARCHITECTURE
# ============================================================================

class EstimatorNetwork(nn.Module):
    """
    Multi-layer perceptron (MLP) for Q-value function approximation.
    
    Architecture:
    1. Flatten input state
    2. Batch normalization on input
    3. Fully connected layers with Tanh activation
    4. Output layer (no activation) producing Q-values
    
    Tanh activation provides bounded outputs which can help training stability.
    """
    
    def __init__(
        self,
        num_actions: int = 2,
        state_shape: Optional[List[int]] = None,
        mlp_layers: Optional[List[int]] = None
    ):
        """
        Initialize the Q-network architecture.
        
        Args:
            num_actions: Number of output Q-values (one per action)
            state_shape: Shape of input state observation
            mlp_layers: List of hidden layer sizes
        """
        super(EstimatorNetwork, self).__init__()
        
        self.num_actions = num_actions
        self.state_shape = state_shape
        self.mlp_layers = mlp_layers
        
        # ====================================================================
        # BUILD NETWORK LAYERS
        # ====================================================================
        # Calculate layer dimensions: [input_size, hidden1, hidden2, ..., hiddenN]
        layer_dims = [np.prod(self.state_shape)] + self.mlp_layers
        
        # Build sequential network
        fc = []
        
        # Flatten multi-dimensional state to 1D vector
        fc.append(nn.Flatten())
        
        # Normalize input features for stable training
        fc.append(nn.BatchNorm1d(layer_dims[0]))
        
        # Add hidden layers with Tanh activation
        for i in range(len(layer_dims) - 1):
            fc.append(nn.Linear(layer_dims[i], layer_dims[i + 1], bias=True))
            fc.append(nn.Tanh())
        
        # Output layer: maps last hidden layer to Q-values (no activation)
        fc.append(nn.Linear(layer_dims[-1], self.num_actions, bias=True))
        
        # Combine all layers into sequential module
        self.fc_layers = nn.Sequential(*fc)
    
    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            s: State tensor of shape (batch_size, *state_shape)
        
        Returns:
            Q-values of shape (batch_size, num_actions)
        """
        return self.fc_layers(s)


# ============================================================================
# EXPERIENCE REPLAY MEMORY
# ============================================================================

class Memory:
    """
    Circular buffer for storing and sampling experience transitions.
    
    Experience replay provides two key benefits:
    1. Breaks correlation between consecutive samples (improves stability)
    2. Allows reusing past experiences multiple times (improves data efficiency)
    
    The buffer operates as a FIFO queue - oldest experiences are discarded
    when the buffer is full.
    """
    
    def __init__(self, memory_size: int, batch_size: int):
        """
        Initialize replay memory buffer.
        
        Args:
            memory_size: Maximum number of transitions to store
            batch_size: Number of transitions to sample per batch
        """
        self.memory_size = memory_size
        self.batch_size = batch_size
        self.memory = []  # List storing Transition namedtuples
    
    def save(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        legal_actions: List[int],
        done: bool
    ) -> None:
        """
        Store a transition in the replay buffer.
        
        If buffer is full, removes oldest transition (FIFO).
        
        Args:
            state: Current state observation
            action: Action taken
            reward: Reward received
            next_state: Resulting state
            legal_actions: Available actions in next state
            done: Whether episode terminated
        """
        # Remove oldest transition if buffer is full
        if len(self.memory) == self.memory_size:
            self.memory.pop(0)
        
        # Create and store new transition
        transition = Transition(state, action, reward, next_state, done, legal_actions)
        self.memory.append(transition)
    
    def sample(self) -> Tuple:
        """
        Sample a random minibatch from replay memory.
        
        Random sampling breaks temporal correlation between consecutive
        experiences, which improves training stability.
        
        Returns:
            Tuple of numpy arrays:
            - state_batch: (batch_size, state_shape)
            - action_batch: (batch_size,)
            - reward_batch: (batch_size,)
            - next_state_batch: (batch_size, state_shape)
            - done_batch: (batch_size,)
            - legal_actions_batch: List of lists (variable length per sample)
        """
        # Randomly sample batch_size transitions
        samples = random.sample(self.memory, self.batch_size)
        
        # Transpose list of transitions into separate lists per field
        # zip(*samples) unpacks and transposes the namedtuples
        samples = tuple(zip(*samples))
        
        # Convert to numpy arrays (except legal_actions which has variable length)
        # samples[:-1] contains all fields except legal_actions
        # samples[-1] is legal_actions (kept as list of lists)
        return tuple(map(np.array, samples[:-1])) + (samples[-1],)
    
    def checkpoint_attributes(self) -> Dict:
        """
        Collect memory state for checkpointing.
        
        Returns:
            Dictionary containing memory configuration and stored transitions
        """
        return {
            'memory_size': self.memory_size,
            'batch_size': self.batch_size,
            'memory': self.memory
        }
    
    @classmethod
    def from_checkpoint(cls, checkpoint: Dict) -> 'Memory':
        """
        Restore memory from checkpoint.
        
        Args:
            checkpoint: Dictionary from checkpoint_attributes()
        
        Returns:
            Restored Memory instance with all stored transitions
        """
        # Create new memory instance
        instance = cls(checkpoint['memory_size'], checkpoint['batch_size'])
        
        # Restore stored transitions
        instance.memory = checkpoint['memory']
        
        return instance
