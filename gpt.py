import torch
import torch.nn as nn
import torch.nn.functional as F

from Layers.embedding import EmbeddingLayer
from Layers.positional_embedding import PositionalEmbedding
from Layers.transformer import TransformerBlock


class GPT(nn.Module):

    def __init__(
        self,
        vocab_size: int = 8192,
        embedding_dim: int = 256,
        num_heads: int = 8,
        Nx: int = 6,  # Nx -> how many transformer blocks are stacked
        ff_dim: int = 1024,
        max_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_len = max_len

        # Token embedding + positional embedding
        self.token_embedding = EmbeddingLayer(vocab_size, embedding_dim)
        self.positional_embedding = PositionalEmbedding(embedding_dim, max_len)
        self.embedding_dropout = nn.Dropout(dropout)

        # Nx transformer blocks
        self.blocks = nn.ModuleList(
            [TransformerBlock(embedding_dim, num_heads, ff_dim, max_len, dropout) for _ in range(Nx)]
        )

        # Linear layer -> logits over the vocab
        self.lm_head = nn.Linear(embedding_dim, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.embedding.weight  # weight tying (transposed embedding)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module):
        # small normal init (GPT-2 style), keeps the starting logits / loss sane
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor, targets: torch.Tensor = None):  # token_ids shape: (B, T)
        B, T = token_ids.size()
        assert T <= self.max_len, f"sequence length {T} is bigger than max_len {self.max_len}"

        # 1. Token embedding + positional embedding: (B, T, embedding_dim)
        x = self.token_embedding(token_ids)
        x = self.positional_embedding(x)
        x = self.embedding_dropout(x)

        # 2. Pass through the Nx transformer blocks: (B, T, embedding_dim)
        for block in self.blocks:
            x = block(x)

        # 3. Linear -> logits: (B, T, vocab_size)
        logits = self.lm_head(x)

        # 4. Cross entropy (softmax is done inside F.cross_entropy)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(B * T, self.vocab_size), targets.reshape(B * T))

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        token_ids: torch.Tensor,  # (B, T) starting tokens
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = None,
        stop_token_id: int = None,  # stop when this token is generated (default: last vocab id)
    ) -> torch.Tensor:

        if stop_token_id is None:
            stop_token_id = self.vocab_size - 1

        # which sequences in the batch already produced the stop token: (B, 1)
        finished = torch.zeros(token_ids.size(0), 1, dtype=torch.bool, device=token_ids.device)

        for _ in range(max_new_tokens):
            # crop the context so it never goes past max_len
            context = token_ids[:, -self.max_len:]

            # 1. Logits of the last position only: (B, vocab_size)
            logits, _ = self(context)
            logits = logits[:, -1, :] / temperature

            # 2. Keep only the top_k most likely tokens (optional)
            if top_k is not None:
                top_values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.masked_fill(logits < top_values[:, [-1]], float("-inf"))

            # 3. Softmax -> output probabilities, then sample the next token: (B, 1)
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # 4. Sequences that already stopped just keep getting the stop token
            next_token = next_token.masked_fill(finished, stop_token_id)

            # 5. Append and continue
            token_ids = torch.cat([token_ids, next_token], dim=1)

            # 6. Stop when every sequence has generated the stop token
            finished = finished | (next_token == stop_token_id)
            if finished.all():
                break

        return token_ids

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
