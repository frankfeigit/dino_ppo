"""CNN feature extractor for the 4x37x138 pixel observations.

SB3's default NatureCNN (8x8 stride-4 first layer) shrinks a 37-pixel-tall image
to nothing, so this is a smaller-stride variant sized for the wide, short game strip.
"""

import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class DinoCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        c = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=5, stride=2), nn.ReLU(),   # 37x138 -> 17x67
            nn.Conv2d(32, 64, kernel_size=3, stride=2), nn.ReLU(),  # -> 8x33
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),  # -> 6x31
            nn.Flatten(),
        )
        with torch.no_grad():
            n = self.cnn(torch.zeros(1, *observation_space.shape)).shape[1]
        self.head = nn.Sequential(nn.Linear(n, features_dim), nn.ReLU())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.cnn(obs))
