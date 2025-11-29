import pygame
import numpy as np
import argparse
import matplotlib.pyplot as plt
from game import FlappyBird
from agent import DQNAgent
import os
import torch

def parse_args():
    parser = argparse.ArgumentParser(description='Flappy Bird AI with DQN')
    parser.add_argument('--model', type=str, help='Path to a pre-trained model')
    parser.add_argument('--episodes', type=int, default=1000, help='Number of episodes to train')
    parser.add_argument('--no-render', action='store_true', help='Disable rendering for faster training')
    parser.add_argument('--save-interval', type=int, default=50, help='Save model every N episodes')
    return parser.parse_args()

def plot_metrics(agent, save_path='metrics.png'):
    """Plot training metrics"""
    plt.figure(figsize=(12, 5))
    
    # Plot rewards
    plt.subplot(1, 2, 1)
    plt.plot(agent.rewards)
    plt.title('Rewards per Episode')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(agent.losses)
    plt.title('Loss')
    plt.xlabel('Training Step')
    plt.ylabel('Loss')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def main():
    args = parse_args()
    
    # Create output directories if they don't exist
    os.makedirs('models', exist_ok=True)
    
    # Initialize game and agent
    render = not args.no_render
    env = FlappyBird(render=render)
    
    # State size: bird y, bird velocity, distance to pipe, pipe height
    state_size = 4
    # Action size: flap or don't flap
    action_size = 2
    
    agent = DQNAgent(state_size, action_size)
    
    # Load pre-trained model if specified
    if args.model and os.path.exists(args.model):
        print(f"Loading model from {args.model}")
        agent.load(args.model)
    
    # Training loop
    best_score = 0
    scores = []
    
    for episode in range(args.episodes):
        state = env.reset()
        total_reward = 0
        done = False
        
        # Process a single episode
        while not done:
            # Handle events
            if render:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        env.close()
                        return
            
            # Agent selects an action
            action = agent.act(state)
            
            # Take action in environment
            next_state, reward, done, info = env.step(action)
            
            # Agent learns from the experience
            agent.remember(state, action, next_state, reward, done)
            agent.learn()
            
            # Update state and accumulate reward
            state = next_state
            total_reward += reward
            
            # Limit frame rate
            if render:
                pygame.time.delay(30)
        
        # End of episode
        scores.append(info['score'])
        avg_score = np.mean(scores[-100:])
        
        print(f"Episode: {episode+1}/{args.episodes}, Score: {info['score']}, Average Score: {avg_score:.2f}")
        
        # Update the model at regular intervals
        if episode % args.save_interval == 0 and episode > 0:
            # Save/update the model (overwrite existing file)
            os.makedirs('models', exist_ok=True)
            agent.save('models/flappy_bird_best.pth')
            print(f"Model updated at episode {episode}, average score: {avg_score:.2f}")
            
            # Update the metrics plot
            plot_metrics(agent)
            
            # Track best score for reference
            if avg_score > best_score:
                best_score = avg_score
    
    # Save final model
    agent.save('models/flappy_bird_final.pth')
    plot_metrics(agent)
    
    # Close the environment
    env.close()
    print("Training completed!")

if __name__ == "__main__":
    main()
