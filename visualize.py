import matplotlib.pyplot as plt
import numpy as np
import argparse
import os
import json

def load_training_data(file_path):
    """Load training data from a JSON file"""
    if not os.path.exists(file_path):
        return None
    
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data

def save_training_data(data, file_path):
    """Save training data to a JSON file"""
    with open(file_path, 'w') as f:
        json.dump(data, f)

def plot_training_progress(data, save_path=None, show=True):
    """Plot training metrics from the data"""
    if not data:
        print("No training data available")
        return
    
    plt.figure(figsize=(15, 10))
    
    # Plot scores
    plt.subplot(2, 2, 1)
    plt.plot(data['episodes'], data['scores'])
    plt.title('Score per Episode')
    plt.xlabel('Episode')
    plt.ylabel('Score')
    
    # Plot moving average of scores
    plt.subplot(2, 2, 2)
    window_size = min(100, len(data['scores']))
    moving_avg = np.convolve(data['scores'], np.ones(window_size)/window_size, mode='valid')
    plt.plot(data['episodes'][window_size-1:], moving_avg)
    plt.title(f'Moving Average Score (Window: {window_size})')
    plt.xlabel('Episode')
    plt.ylabel('Average Score')
    
    # Plot rewards
    if 'rewards' in data:
        plt.subplot(2, 2, 3)
        plt.plot(data['episodes'], data['rewards'])
        plt.title('Total Reward per Episode')
        plt.xlabel('Episode')
        plt.ylabel('Total Reward')
    
    # Plot epsilon (exploration rate)
    if 'epsilon' in data:
        plt.subplot(2, 2, 4)
        plt.plot(data['episodes'], data['epsilon'])
        plt.title('Exploration Rate (Epsilon)')
        plt.xlabel('Episode')
        plt.ylabel('Epsilon')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Plot saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()

def main():
    parser = argparse.ArgumentParser(description='Visualize Flappy Bird AI training progress')
    parser.add_argument('--data', type=str, default='training_data.json', help='Path to training data JSON file')
    parser.add_argument('--output', type=str, default='training_progress.png', help='Path to save the plot')
    parser.add_argument('--no-show', action='store_true', help='Do not display the plot')
    args = parser.parse_args()
    
    data = load_training_data(args.data)
    if data:
        plot_training_progress(data, args.output, not args.no_show)
    else:
        print(f"Could not load training data from {args.data}")

if __name__ == "__main__":
    main()
