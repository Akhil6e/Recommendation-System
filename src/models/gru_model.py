"""GRU sequential recommender: frames recommendation as next-item
prediction. Given a padded sequence of a user's past item indices, the
model outputs a score per item; top-k highest-scoring items (excluding
padding and already-seen items) become the recommendation.

This is the model that is supposed to beat the order-agnostic SVD
baseline by exploiting recency: the final GRU hidden state is a
recency-weighted summary of the whole sequence.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AdditiveAttention(nn.Module):
    """Optional lightweight additive attention over GRU per-timestep outputs
    (CLAUDE.md Section 12 stretch goal). NOT a transformer -- a single
    learned weighting across the sequence, feeding an attention-weighted
    context vector to the output layer instead of only the last hidden
    state. Gated behind config.gru.use_attention (default off).
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.score_proj = nn.Linear(hidden_dim, hidden_dim)
        self.context_vector = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, gru_outputs: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        """
        gru_outputs: (batch, seq_len, hidden_dim) -- per-timestep GRU outputs.
        pad_mask: (batch, seq_len) bool, True where the position is padding.
        Returns: (batch, hidden_dim) attention-weighted context vector.
        """
        scores = self.context_vector(torch.tanh(self.score_proj(gru_outputs)))  # (batch, seq_len, 1)
        scores = scores.squeeze(-1).masked_fill(pad_mask, float("-inf"))  # (batch, seq_len)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)  # (batch, seq_len, 1)
        context = (weights * gru_outputs).sum(dim=1)  # (batch, hidden_dim)
        return context


class GRURecommender(nn.Module):
    def __init__(
        self,
        num_items: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        use_attention: bool = False,
    ):
        super().__init__()
        # +1 because index 0 is the padding token
        self.item_embedding = nn.Embedding(num_items + 1, embed_dim, padding_idx=0)
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.use_attention = use_attention
        if use_attention:
            self.attention = AdditiveAttention(hidden_dim)
        # projects the final (or attention-weighted) hidden state to a score per item
        self.output = nn.Linear(hidden_dim, num_items + 1)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        # seq: (batch, max_seq_len) of item indices, left-padded with 0
        emb = self.item_embedding(seq)  # (batch, seq_len, embed_dim)
        out, h_n = self.gru(emb)  # out: (batch, seq_len, hidden)

        if self.use_attention:
            pad_mask = seq == 0  # (batch, seq_len)
            context = self.attention(out, pad_mask)
        else:
            context = out[:, -1, :]  # (batch, hidden) -- recency: last real/padded position

        context = self.dropout(context)
        logits = self.output(context)  # (batch, num_items + 1)
        return logits
