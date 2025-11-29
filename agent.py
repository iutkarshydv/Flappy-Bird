import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
from model import DQN

class ReplayMemory:
    """Memory to store experiences for experience replay"""
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)
        
    def push(self, state, action, next_state, reward, done):
        self.memory.append((state, action, next_state, reward, done))
        
    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)
    
    def __len__(self):
        return len(self.memory)

class DQNAgent:
    """Agent that learns to play Flappy Bird using DQN"""
    def __init__(self, state_size, action_size, learning_rate=0.001, gamma=0.99, 
                 epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995, 
                 memory_size=10000, batch_size=64):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma  # discount factor
        self.epsilon = epsilon_start  # exploration rate
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        
        # Neural Networks
        self.policy_net = DQN(state_size, action_size)
        self.target_net = DQN(state_size, action_size)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss()
        
        # Replay memory
        self.memory = ReplayMemory(memory_size)
        
        # Tracking metrics
        self.losses = []
        self.rewards = []
        self.steps = 0
        
    def act(self, state, training=True):
        """Choose an action based on epsilon-greedy policy"""
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_size)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.policy_net(state_tensor)
            return torch.argmax(q_values).item()
    
    def learn(self):
        """Update the network weights using experience replay"""
        if len(self.memory) < self.batch_size:
            return
        
        # Sample from memory
        batch = self.memory.sample(self.batch_size)
        states, actions, next_states, rewards, dones = zip(*batch)
        
        # Convert to tensors
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions).unsqueeze(1)
        next_states = torch.FloatTensor(np.array(next_states))
        rewards = torch.FloatTensor(rewards).unsqueeze(1)
        dones = torch.FloatTensor(dones).unsqueeze(1)
        
        # Compute current Q values
        current_q = self.policy_net(states).gather(1, actions)
        
        # Compute next Q values (using target network)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1, keepdim=True)[0]
            target_q = rewards + (1 - dones) * self.gamma * next_q
        
        # Compute loss and update
        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Track metrics
        self.losses.append(loss.item())
        self.steps += 1
        
        # Update target network periodically
        if self.steps % 100 == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
    def remember(self, state, action, next_state, reward, done):
        """Store experience in replay memory"""
        self.memory.push(state, action, next_state, reward, done)
        if done:
            # Get the last 100 experiences (or fewer if not enough)
            recent_experiences = list(self.memory.memory)[-100:]
            self.rewards.append(sum(r for _, _, _, r, _ in recent_experiences))
    
    def save(self, file_path):
        """Save the model"""
        self.policy_net.save(file_path)
    
    def load(self, file_path):
        """Load a trained model"""
        self.policy_net.load(file_path)
        self.target_net.load_state_dict(self.policy_net.state_dict())
