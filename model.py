import torch
import torch.nn as nn
import torch.nn.functional as F

class DQN(nn.Module):
    """
    Deep Q-Network for Flappy Bird
    Input: Game state (bird position, velocity, pipe positions)
    Output: Q-values for actions (flap, don't flap)
    """
    def __init__(self, input_size, output_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, output_size)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)
    
    def save(self, file_path):
        torch.save(self.state_dict(), file_path)
        
    def load(self, file_path):
        self.load_state_dict(torch.load(file_path))
        self.eval()
