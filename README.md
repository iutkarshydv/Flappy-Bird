# Flappy Bird AI with Deep Q-Learning

This project implements a Flappy Bird game with an AI agent that learns to play using Deep Q-Learning (DQN), a reinforcement learning technique.

## Features
- Classic Flappy Bird gameplay
- Deep Q-Network (DQN) implementation for AI learning
- Visualization of learning progress
- Reward system based on distance flown and pipes crossed

## Requirements
- Python 3.8+
- PyGame
- PyTorch
- NumPy
- Matplotlib

## Installation
```
pip install -r requirements.txt
```

## Usage
To start the game with AI training:
```
python main.py
```

To watch a pre-trained model play:
```
python main.py --model saved_model.pth
```

## Project Structure
- `main.py`: Entry point for the application
- `game.py`: Flappy Bird game implementation
- `agent.py`: DQN agent implementation
- `model.py`: Neural network model for the DQN
- `assets/`: Game assets (images, sounds)
