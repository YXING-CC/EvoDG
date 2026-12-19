
import torch
import torch.nn as nn

class RelPositionalEncoding1D(nn.Module):
    def __init__(self, head_dim, max_len=128):
        super().__init__()
        self.max_len = max_len
        self.rel_embed = nn.Parameter(torch.randn(2 * max_len - 1, head_dim))
        nn.init.normal_(self.rel_embed, mean=0.0, std=0.02)

    def forward(self, qlen, klen):
        rq = torch.arange(qlen, device=self.rel_embed.device)
        rk = torch.arange(klen, device=self.rel_embed.device)
        dist = rq[:, None] - rk[None, :] + self.max_len - 1
        return self.rel_embed[dist]

class AxialAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, axial_dim, using_rel_pos=True, max_len=128):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.axial_dim = axial_dim
        self.head_dim = embed_dim // num_heads
        self.use_rel_pos = using_rel_pos
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        if axial_dim == "width" and using_rel_pos:
            self.rel_pos_embed = RelPositionalEncoding1D(self.head_dim, max_len)

    def forward(self, x):
        B, H, W, D = x.shape
        if self.axial_dim == "height":
            z = x.permute(0, 2, 1, 3).contiguous()
            N, L = B * W, H
        else:
            z = x.contiguous()
            N, L = B * H, W

        z = z.view(N, L, D)
        qkv = self.qkv(z).reshape(N, L, 3, self.num_heads, self.head_dim).permute(2,0,3,1,4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2,-1)) * (self.head_dim ** -0.5)

        if self.axial_dim == "width" and self.use_rel_pos:
            rel_pos = self.rel_pos_embed(L, L)
            attn = attn + torch.einsum("bnlh,lmh->bnlm", q, rel_pos)

        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1,2).reshape(N, L, D)
        out = self.proj(out)

        if self.axial_dim == "height":
            return out.view(B, W, H, D).permute(0,2,1,3).contiguous()
        return out.view(B, H, W, D)

class AxialTransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.height_attn = AxialAttention(embed_dim, num_heads, "height", using_rel_pos=False)
        self.width_attn = AxialAttention(embed_dim, num_heads, "width", using_rel_pos=True)
        self.norm_h = nn.LayerNorm(embed_dim)
        self.norm_w = nn.LayerNorm(embed_dim)
        self.norm_f = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim), nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.drop(self.height_attn(self.norm_h(x)))
        x = x + self.drop(self.width_attn(self.norm_w(x)))
        x = x + self.ffn(self.norm_f(x))
        return x

class AxialTransformer(nn.Module):
    def __init__(self, embed_dim, num_heads, num_layers, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            AxialTransformerBlock(embed_dim, num_heads, embed_dim * 4, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

class ChannelAttentionAlongC(nn.Module):
    def __init__(self, d_model, dropout=0.25):
        super().__init__()
        self.attn = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, C, S, D = x.shape
        z = x.permute(0,2,1,3).contiguous().view(B*S, C, D)
        w = torch.softmax(self.attn(z), dim=1)
        w = self.dropout(w)
        z = (z * w).sum(dim=1)
        return z.view(B, 1, S, D)

class EmTFeatureEmbedding(nn.Module):
    def __init__(self, num_feature, embed_dim, dropout=0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(num_feature, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # [B,S,C,F] -> [B,C,S,D]
        return self.proj(x).permute(0,2,1,3).contiguous()

class EMODEmT(nn.Module):
    """
    EMOD adapted for EmT FACED rPSD tensors [B,S,C,F].
    Returns logits [B,num_class], directly compatible with EmT train_model.py.
    """
    def __init__(
        self,
        num_chan=32,
        num_feature=7,
        num_class=2,
        num_segments=16,
        n_filters=32,
        depth=2,
        dropout=0.25,
        num_heads=None,
        max_position_embeddings=72,
    ):
        super().__init__()
        self.num_chan = num_chan
        self.num_feature = num_feature
        self.num_segments = num_segments
        self.n_filters = n_filters

        if num_heads is None:
            num_heads = max(1, n_filters // 8)

        self.embedding = EmTFeatureEmbedding(num_feature, n_filters, dropout)
        self.pos_embeddings = nn.Embedding(max_position_embeddings, n_filters)
        self.axial_transformer = AxialTransformer(
            embed_dim=n_filters,
            num_heads=num_heads,
            num_layers=depth,
            dropout=dropout
        )
        self.channel_attention = ChannelAttentionAlongC(n_filters, dropout)

        cls_dim = n_filters * num_segments
        self.classifier = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Dropout(dropout),
            nn.Linear(cls_dim, n_filters * 4),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(n_filters * 4, n_filters),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(n_filters, num_class)
        )

    def forward(self, x, channel_id=None):
        if x.ndim != 4:
            raise ValueError(f"Expected [B,S,C,F], got {tuple(x.shape)}")

        B, S, C, F = x.shape
        if C != self.num_chan or F != self.num_feature or S != self.num_segments:
            raise ValueError(
                f"Expected [B,{self.num_segments},{self.num_chan},{self.num_feature}], "
                f"got {tuple(x.shape)}"
            )

        x = self.embedding(x)

        if channel_id is None:
            channel_id = torch.arange(C, device=x.device, dtype=torch.long)

        if channel_id.ndim == 1:
            pos = self.pos_embeddings(channel_id).view(1, C, 1, self.n_filters)
        else:
            pos = self.pos_embeddings(channel_id).unsqueeze(2)

        x = x + pos
        x = self.axial_transformer(x)
        x = self.channel_attention(x)
        return self.classifier(x)

EMOD_EmT = EMODEmT

if __name__ == "__main__":
    model = EMODEmT()
    x = torch.randn(2,16,32,7)
    y = model(x)
    print(type(y))
    print(y.shape)
