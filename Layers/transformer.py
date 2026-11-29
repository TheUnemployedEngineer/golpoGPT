import math
import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):

    def __init__(
        self,
        embedding_dim: int = 256,
        num_heads: int = 8,
        max_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()

        assert embedding_dim % num_heads == 0, "embedding_dim must be divisible by num_heads"

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads  # dimention per head 
        self.scale = math.sqrt(self.head_dim)

        # Linear projections for Query, Key, Value, and final Output
        self.W_q = nn.ModuleList([nn.Linear(embedding_dim, self.head_dim) for _ in range(num_heads)])
        self.W_k = nn.ModuleList([nn.Linear(embedding_dim, self.head_dim) for _ in range(num_heads)])
        self.W_v = nn.ModuleList([nn.Linear(embedding_dim, self.head_dim) for _ in range(num_heads)])
        self.W_o = nn.Linear(embedding_dim, embedding_dim)  

        self.attn_dropout = nn.Dropout(dropout)
 
        # Lower-triangular causal mask so tokens only attend to current and past positions
        causal_mask = torch.tril(torch.ones(max_len, max_len, dtype=torch.bool))
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def _split_heads(self, x: torch.Tensor, projections: nn.ModuleList) -> torch.Tensor:
        # x: (B, T, 256). Every head gets the FULL x and projects it to 32 dims.
        # 8 x (B, T, 32) -> stack -> (B, 8, T, 32)
        return torch.stack([proj(x) for proj in projections], dim=1)

    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 8, T, 32) -> 8 x (B, T, 32) -> concat on last dim -> (B, T, 256)
        return torch.cat(x.unbind(dim=1), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x shape: (B, T, embedding_dim)
        B, T, _ = x.size()

        # 1. Each head projects the full x (256) to its own 32-dim space: (B, num_heads, T, head_dim)
        Q = self._split_heads(x, self.W_q)
        K = self._split_heads(x, self.W_k)
        V = self._split_heads(x, self.W_v)

        # 2. Scaled dot-product attention scores: (B, num_heads, T, T)
        scores = (Q @ K.transpose(-2, -1)) / self.scale

        # 3. Apply causal mask (block attending to future tokens)
        scores = scores.masked_fill(~self.causal_mask[:T, :T], float("-inf"))

        # 4. Softmax probabilities + dropout
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # 5. Weighted sum of Values, concat heads, output projection: (B, T, embedding_dim)
        context = attn_weights @ V
        out = self.W_o(self._combine_heads(context))

        return out


class AddAndNorm(nn.Module):

    def __init__(self, embedding_dim: int = 256, dropout: float = 0.1):
        super().__init__()

        self.embedding_dim = embedding_dim

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embedding_dim)  # normalizes over the last dim (embedding_dim)

    def forward(self, x: torch.Tensor, sublayer_out: torch.Tensor) -> torch.Tensor:  # both shape: (B, T, embedding_dim)
        # residual connection (x + sublayer) then layer normalization
        return self.norm(x + self.dropout(sublayer_out))


class FeedForward(nn.Module):

    def __init__(
        self,
        embedding_dim: int = 256,
        ff_dim: int = 1024,  # hidden size, usually 4 * embedding_dim
        dropout: float = 0.1,
    ):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.ff_dim = ff_dim

        # expand -> non-linearity -> project back, applied to each position independently
        self.fc1 = nn.Linear(embedding_dim, ff_dim)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(ff_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x shape: (B, T, embedding_dim)
        x = self.fc1(x)          # (B, T, ff_dim)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.fc2(x)          # (B, T, embedding_dim)
        return x


class TransformerBlock(nn.Module):

    def __init__(
        self,
        embedding_dim: int = 256,
        num_heads: int = 8,
        ff_dim: int = 1024,
        max_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Masked Multi-Head Attention -> Add & Norm
        self.attention = MultiHeadAttention(embedding_dim, num_heads, max_len, dropout)
        self.add_norm1 = AddAndNorm(embedding_dim, dropout)

        # Feed Forward -> Add & Norm
        self.feed_forward = FeedForward(embedding_dim, ff_dim, dropout)
        self.add_norm2 = AddAndNorm(embedding_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x shape: (B, T, embedding_dim)
        # 1. Masked multi-head attention + residual + norm
        x = self.add_norm1(x, self.attention(x))

        # 2. Feed forward + residual + norm
        x = self.add_norm2(x, self.feed_forward(x))

        return x  # (B, T, embedding_dim) -> stack this block Nx times in GPT.py
