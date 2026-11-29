import math
import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):

    def __init__(self, embedding_dim: int = 256, max_len: int = 512):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.max_len = max_len

        PE = self._build_matrix(max_len, embedding_dim)  # builds the matrix
        self.register_buffer("PE", PE, persistent=False)  # not a parameter; moves with model to GPU

    @staticmethod
    def _build_matrix(max_len: int, embedding_dim: int) -> torch.Tensor:
        pe = torch.zeros(max_len, embedding_dim)  # initialize the empty matrix

        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)  # position vector (max_len, 1)
        # frequencies for the dimensions (embedding_dim / 2 different ones)
        freq = torch.exp(
            torch.arange(0, embedding_dim, 2, dtype=torch.float)
            * (-math.log(10000.0) / embedding_dim)
        )

        pe[:, 0::2] = torch.sin(pos * freq)  # for even dims
        pe[:, 1::2] = torch.cos(pos * freq)  # for odd dims

        return pe


    def forward(self, x: torch.Tensor) -> torch.Tensor:       # x = E, shape (B, T, d_model)]
        seq_len=x.size(1)
        return x + self.PE[: seq_len] 

    

