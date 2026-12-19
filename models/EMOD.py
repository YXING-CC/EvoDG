"""Standalone EMOD baseline adapted for binary EEG classification.

Expected shared project interface
---------------------------------
Input : [batch_size, seq_len, input_dim] = [B, 100, 19]
Output: raw class logits [batch_size, num_classes] = [B, 2]

The implementation retains the central EMOD components:
1. parallel time-domain and frequency-domain token convolutions;
2. channel embeddings;
3. axial attention over EEG channels and token positions;
4. channel and temporal attention pooling for classification.

It is self-contained and does not require the original repository structure or einops.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RelativePositionalEncoding1D(nn.Module):
    """Learnable relative positional vectors for one-dimensional attention."""

    def __init__(self, head_dim: int, max_len: int = 50) -> None:
        super().__init__()
        if head_dim <= 0:
            raise ValueError("head_dim must be positive.")
        if max_len <= 0:
            raise ValueError("max_len must be positive.")

        self.head_dim = head_dim
        self.max_len = max_len
        self.rel_embed = nn.Parameter(torch.randn(2 * max_len - 1, head_dim))

    def forward(self, query_len: int, key_len: int) -> torch.Tensor:
        if query_len > self.max_len or key_len > self.max_len:
            raise ValueError(
                f"Relative-attention length ({query_len}, {key_len}) exceeds "
                f"max_len={self.max_len}. Increase rel_pos_max_len."
            )

        query_positions = torch.arange(query_len, device=self.rel_embed.device)
        key_positions = torch.arange(key_len, device=self.rel_embed.device)
        distances = query_positions[:, None] - key_positions[None, :]
        indices = distances + self.max_len - 1
        return self.rel_embed[indices]  # [query_len, key_len, head_dim]


class AxialAttention(nn.Module):
    """Multi-head self-attention along either channel or token axis."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        axial_dim: str,
        dropout: float = 0.0,
        use_relative_position: bool = True,
        rel_pos_max_len: int = 50,
    ) -> None:
        super().__init__()
        if axial_dim not in {"height", "width"}:
            raise ValueError("axial_dim must be 'height' or 'width'.")
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.axial_dim = axial_dim
        self.use_relative_position = use_relative_position and axial_dim == "width"

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.projection = nn.Linear(embed_dim, embed_dim)
        self.attention_dropout = nn.Dropout(dropout)

        if self.use_relative_position:
            self.relative_position = RelativePositionalEncoding1D(
                head_dim=self.head_dim,
                max_len=rel_pos_max_len,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, channels, tokens, D]
        if x.ndim != 4:
            raise ValueError(f"AxialAttention expects a 4-D tensor, received {x.shape}.")

        batch_size, height, width, embed_dim = x.shape
        if embed_dim != self.embed_dim:
            raise ValueError(
                f"Expected embedding dimension {self.embed_dim}, received {embed_dim}."
            )

        if self.axial_dim == "height":
            # Attend over channels independently at each token position.
            sequence = x.permute(0, 2, 1, 3).contiguous()
            merged_batch, length = batch_size * width, height
        else:
            # Attend over token positions independently for each channel.
            sequence = x
            merged_batch, length = batch_size * height, width

        sequence = sequence.view(merged_batch, length, embed_dim)

        qkv = self.qkv(sequence)
        qkv = qkv.view(
            merged_batch, length, 3, self.num_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(dim=0)

        attention_logits = torch.matmul(query, key.transpose(-2, -1))
        attention_logits = attention_logits * (self.head_dim ** -0.5)

        if self.use_relative_position:
            relative_vectors = self.relative_position(length, length)
            relative_logits = torch.einsum(
                "b h q d, q k d -> b h q k", query, relative_vectors
            )
            attention_logits = attention_logits + relative_logits

        attention = torch.softmax(attention_logits, dim=-1)
        attention = self.attention_dropout(attention)
        output = torch.matmul(attention, value)
        output = output.transpose(1, 2).reshape(merged_batch, length, embed_dim)
        output = self.projection(output)

        if self.axial_dim == "height":
            return output.view(batch_size, width, height, embed_dim).permute(0, 2, 1, 3)
        return output.view(batch_size, height, width, embed_dim)


class AxialTransformerBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        feedforward_dim: int,
        dropout: float = 0.1,
        rel_pos_max_len: int = 50,
    ) -> None:
        super().__init__()

        self.channel_attention = AxialAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            axial_dim="height",
            dropout=dropout,
            use_relative_position=False,
            rel_pos_max_len=rel_pos_max_len,
        )
        self.token_attention = AxialAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            axial_dim="width",
            dropout=dropout,
            use_relative_position=True,
            rel_pos_max_len=rel_pos_max_len,
        )

        self.channel_norm = nn.LayerNorm(embed_dim)
        self.token_norm = nn.LayerNorm(embed_dim)
        self.feedforward_norm = nn.LayerNorm(embed_dim)
        self.residual_dropout = nn.Dropout(dropout)

        self.feedforward = nn.Sequential(
            nn.Linear(embed_dim, feedforward_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.residual_dropout(self.channel_attention(self.channel_norm(x)))
        x = x + self.residual_dropout(self.token_attention(self.token_norm(x)))
        x = x + self.feedforward(self.feedforward_norm(x))
        return x


class AxialTransformer(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        dropout: float = 0.1,
        rel_pos_max_len: int = 50,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                AxialTransformerBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    feedforward_dim=4 * embed_dim,
                    dropout=dropout,
                    rel_pos_max_len=rel_pos_max_len,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class TokenEmbedding(nn.Module):
    """EMOD parallel temporal and spectral token encoder."""

    def __init__(
        self,
        d_model: int,
        output_tokens: int,
        conv_kernel_size: int = 25,
        group_norm_groups: int = 4,
    ) -> None:
        super().__init__()
        if d_model % group_norm_groups != 0:
            raise ValueError(
                f"d_model={d_model} must be divisible by "
                f"group_norm_groups={group_norm_groups}."
            )
        if output_tokens <= 0:
            raise ValueError("output_tokens must be at least 1.")

        padding = conv_kernel_size // 2
        self.output_tokens = output_tokens

        self.time_token_conv = nn.Sequential(
            nn.Conv2d(
                1,
                d_model,
                kernel_size=(1, conv_kernel_size),
                padding=(0, padding),
            ),
            nn.GroupNorm(group_norm_groups, d_model),
            nn.GELU(),
        )
        self.frequency_token_conv = nn.Sequential(
            nn.Conv2d(
                1,
                d_model,
                kernel_size=(1, conv_kernel_size),
                padding=(0, padding),
            ),
            nn.GroupNorm(group_norm_groups, d_model),
            nn.GELU(),
        )

        self.time_pool = nn.AdaptiveAvgPool2d((None, output_tokens))
        self.frequency_pool = nn.AdaptiveAvgPool2d((None, output_tokens))
        self.fusion = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, channels, samples]
        if x.ndim != 3:
            raise ValueError(f"TokenEmbedding expects [B, C, T], received {x.shape}.")

        # Keep the original EMOD choice of the real component of the one-sided FFT.
        frequency = torch.fft.rfft(x, dim=-1, norm="forward").real

        time_features = self.time_token_conv(x.unsqueeze(1))
        frequency_features = self.frequency_token_conv(frequency.unsqueeze(1))

        time_features = self.time_pool(time_features)
        frequency_features = self.frequency_pool(frequency_features)

        # [B, D, C, K] -> [B, C, K, D]
        time_features = time_features.permute(0, 2, 3, 1).contiguous()
        frequency_features = frequency_features.permute(0, 2, 3, 1).contiguous()

        fused = torch.cat((time_features, frequency_features), dim=-1)
        return self.fusion(fused)  # [B, channels, output_tokens, d_model]


class ChannelAttentionAlongChannels(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.score = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T, D]
        batch_size, channels, tokens, d_model = x.shape
        rearranged = x.permute(0, 2, 1, 3).contiguous()
        flattened = rearranged.view(batch_size * tokens, channels, d_model)
        weights = torch.softmax(self.score(flattened), dim=1)
        weights = self.dropout(weights)
        pooled = (flattened * weights).sum(dim=1)
        return pooled.view(batch_size, 1, tokens, d_model)


class TemporalAttentionAlongTokens(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.score = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T, D]
        batch_size, channels, tokens, d_model = x.shape
        flattened = x.contiguous().view(batch_size * channels, tokens, d_model)
        weights = torch.softmax(self.score(flattened), dim=1)
        weights = self.dropout(weights)
        pooled = (flattened * weights).sum(dim=1)
        return pooled.view(batch_size, channels, 1, d_model)


class EMODBinaryClassifier(nn.Module):
    """EMOD backbone adapted to the project's common binary-classification API.

    Parameters use names compatible with your existing training script where possible.
    `d_model` maps to EMOD's `n_filters`, and `num_layers` maps to EMOD's depth.
    The `nhead` argument is accepted for compatibility and is used directly when valid.
    """

    def __init__(
        self,
        input_dim: int = 19,
        seq_len: int = 100,
        d_model: int = 64,
        nhead: int = 8,
        num_layers: int = 2,
        dropout: float = 0.15,
        num_classes: int = 2,
        sampling_rate: int = 100,
        tokens_per_second: int = 5,
        classifier_hidden_dim: int | None = None,
        max_channels: int = 72,
        rel_pos_max_len: int = 50,
    ) -> None:
        super().__init__()

        if input_dim > max_channels:
            raise ValueError(
                f"input_dim={input_dim} exceeds max_channels={max_channels}."
            )
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead.")
        if seq_len <= 0 or sampling_rate <= 0:
            raise ValueError("seq_len and sampling_rate must be positive.")

        # Original EMOD uses floor duration and five tokens per second.
        eeg_duration_seconds = max(1, seq_len // sampling_rate)
        output_tokens = max(1, eeg_duration_seconds * tokens_per_second)
        if output_tokens > rel_pos_max_len:
            raise ValueError(
                f"output_tokens={output_tokens} exceeds rel_pos_max_len={rel_pos_max_len}."
            )

        hidden_dim = classifier_hidden_dim or max(d_model // 2, num_classes)

        self.input_dim = input_dim
        self.seq_len = seq_len
        self.num_classes = num_classes
        self.output_tokens = output_tokens

        self.embedding = TokenEmbedding(
            d_model=d_model,
            output_tokens=output_tokens,
            conv_kernel_size=25,
            group_norm_groups=4,
        )
        self.channel_embeddings = nn.Embedding(max_channels, d_model)
        self.axial_transformer = AxialTransformer(
            embed_dim=d_model,
            num_heads=nhead,
            num_layers=num_layers,
            dropout=dropout,
            rel_pos_max_len=rel_pos_max_len,
        )

        # This is EMOD's generic downstream head (the original `else` branch),
        # selected because the present data are neither FACED nor SEED/SEED-V.
        self.classifier = nn.Sequential(
            ChannelAttentionAlongChannels(d_model, dropout=0.25),
            TemporalAttentionAlongTokens(d_model, dropout=0.25),
            nn.Flatten(start_dim=1),
            nn.Dropout(0.25),
            nn.Linear(d_model, hidden_dim),
            nn.ELU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        channel_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return raw class logits.

        Args:
            x: EEG tensor [B, seq_len, input_dim], normally [B, 100, 19].
            channel_id: Optional channel indices with shape [input_dim] or
                [B, input_dim]. When omitted, channels are indexed 0..C-1.
        """
        if x.ndim != 3:
            raise ValueError(f"Expected input [B, T, C], received {x.shape}.")

        batch_size, seq_len, channels = x.shape
        if channels != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} EEG channels, received {channels}."
            )

        # Keep all layout conversion inside the model so the common loader and
        # training loop remain unchanged.
        x = x.transpose(1, 2).contiguous()  # [B, C, T]
        x = self.embedding(x)               # [B, C, K, D]

        if channel_id is None:
            channel_id = torch.arange(channels, device=x.device)

        if channel_id.ndim == 1:
            if channel_id.numel() != channels:
                raise ValueError("One-dimensional channel_id must contain C entries.")
            channel_embedding = self.channel_embeddings(channel_id.long())[None, :, None, :]
        elif channel_id.ndim == 2:
            if channel_id.shape != (batch_size, channels):
                raise ValueError("Two-dimensional channel_id must have shape [B, C].")
            channel_embedding = self.channel_embeddings(channel_id.long())[:, :, None, :]
        else:
            raise ValueError("channel_id must have shape [C] or [B, C].")

        x = x + channel_embedding
        x = self.axial_transformer(x)
        return self.classifier(x)  # [B, num_classes], raw logits


# Convenient aliases for different import preferences.
EMOD = EMODBinaryClassifier
NewModel = EMODBinaryClassifier


if __name__ == "__main__":
    model = EMODBinaryClassifier(
        input_dim=19,
        seq_len=100,
        d_model=64,
        nhead=8,
        num_layers=2,
        dropout=0.15,
        num_classes=2,
        sampling_rate=100,
    )

    dummy = torch.randn(8, 100, 19)
    logits = model(dummy)
    print("Input shape :", tuple(dummy.shape))
    print("Output shape:", tuple(logits.shape))
    print("Parameters  :", sum(parameter.numel() for parameter in model.parameters()))
