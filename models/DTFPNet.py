"""Standalone supervised DTFPNet baseline adapted from supplied main_run.py
and layer.py (DTFPNet-DAAC).

Input [B,T,C] by default, output raw logits [B,num_classes].
Only PyTorch is required. Original active dyGIN2d path is preserved; no
Lightning, preprocessing or training code is included.

Important source issues: graph embeddings were not initialized in the source
constructor; Xavier initialization is explicitly called here. Hard binary
Top-K adjacency is preserved (no gradient to graph embeddings). The commented
GIN MLP and third frequency stage remain inactive, as in the source.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


class DCT_GRU(nn.Module):
    """Unnormalized DCT-II -> GRU across frequency bins -> inverse DCT-II.

    Equivalent transform convention to torch_dct.dct/idct(norm=None).
    Fixed cosine matrices avoid an additional torch_dct dependency.
    """
    def __init__(self, dim, length, gru_layers=1):
        super().__init__()
        self.gru_in = nn.GRU(dim, dim, num_layers=gru_layers, batch_first=True)
        n = torch.arange(length, dtype=torch.float64)
        cosine = torch.cos(math.pi / length * n[:, None] * (n[None, :] + 0.5))
        inverse = cosine / length
        inverse[0] *= 0.5
        self.register_buffer('dct_matrix', (2 * cosine.T).float(), persistent=False)
        self.register_buffer('idct_matrix', inverse.float(), persistent=False)

    def forward(self, x):
        dtype = x.dtype
        z = x.float() @ self.dct_matrix.float()
        z, _ = self.gru_in(z.transpose(1, 2).contiguous())
        return (z.transpose(1, 2).float() @ self.idct_matrix.float()).to(dtype)


class MultiShallowEmbedding(nn.Module):
    """Source's global top-K binary adjacency per group, not per node."""
    def __init__(self, num_nodes, k_neighs, num_graphs):
        super().__init__()
        self.num_nodes = num_nodes
        self.k = min(k_neighs, num_nodes * (num_nodes - 1))
        self.num_graphs = num_graphs
        self.emb_s = nn.Parameter(torch.empty(num_graphs, num_nodes, 1))
        self.emb_t = nn.Parameter(torch.empty(num_graphs, 1, num_nodes))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.emb_s)
        nn.init.xavier_uniform_(self.emb_t)

    def forward(self):
        adj = self.emb_s @ self.emb_t
        eye = torch.eye(self.num_nodes, dtype=torch.bool, device=adj.device)
        scores = adj.masked_fill(eye, float('-inf')).flatten(1)
        indices = scores.topk(self.k, dim=-1).indices
        return torch.zeros_like(scores).scatter_(1, indices, 1.).reshape_as(adj)


class DenseGINConv2d(nn.Module):
    """Active source dyGIN2d: normalized adjacency, previous-group message,
    and trainable self contribution. Source's GIN MLP is commented out.
    """
    def __init__(self, groups):
        super().__init__()
        self.groups = groups
        self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, x, adj):
        b, c, n, t = x.shape
        inv = adj.sum(-1).clamp_min(1).rsqrt()
        adj = inv.unsqueeze(-1) * adj * inv.unsqueeze(-2)
        z = x.reshape(b, c, n, self.groups, t // self.groups).transpose(2, 3)
        out = torch.matmul(adj, z)
        # Equivalent to source in-place addition; avoids in-place autograd hazards.
        prev = torch.cat((torch.zeros_like(z[:, :, :1]), z[:, :, :-1]), dim=2)
        out = out + prev + (1 + self.eps) * z
        return out.transpose(2, 3).reshape(b, c, n, t)


class DTFPNet(nn.Module):
    """DTFPNet with original active architecture and configurable dimensions.

    Defaults reproduce main_run.py's architecture hyperparameters, except
    input_dim=19 and seq_len=100 for the user's EEG dataset.
    dropout=None uses source (0.4, 0.5, 0.5); a scalar overrides all stages.
    input_layout='BCT' is available for channel-first datasets.
    """
    def __init__(self, input_dim=19, seq_len=100, num_classes=2,
                 in_dim=54, hidden_dim=108, out_dim=216, groups=2,
                 kern_size=(7, 5, 3), kern_size_mid=(6, 5, 3),
                 dropout=None, dropout_size=(0.4, 0.5, 0.5),
                 gru_layers=1, input_layout='BTC'):
        super().__init__()
        if input_dim < 2 or seq_len < 1 or groups < 1:
            raise ValueError('Require at least two channels and positive length/groups')
        if input_layout not in ('BTC', 'BCT'):
            raise ValueError('input_layout must be BTC or BCT')
        if len(kern_size) != 3 or len(kern_size_mid) != 3 or len(dropout_size) != 3:
            raise ValueError('Expected three stage settings')
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.input_layout = input_layout
        self.groups = groups
        self.pad = (-seq_len) % groups
        length = seq_len + self.pad
        self.dropout_size = tuple(dropout_size) if dropout is None else (dropout,) * 3
        self.g_constr = MultiShallowEmbedding(input_dim, input_dim, groups)
        self.g_constr_fre = MultiShallowEmbedding(input_dim, input_dim, groups)
        # Original forward reuses the same DCT-GRU at both frequency stages.
        self.asb = DCT_GRU(input_dim, length, gru_layers)
        self.tconvs_1 = nn.Conv2d(1, in_dim, (1, kern_size[0]), padding='same')
        self.tconvs_2 = nn.Conv2d(in_dim, hidden_dim, (1, kern_size[1]), padding='same')
        self.tconvs_3 = nn.Conv2d(hidden_dim, out_dim, (1, kern_size[2]), padding='same')
        self.gconvs_1 = DenseGINConv2d(groups)
        self.gconvs_2 = DenseGINConv2d(groups)
        self.gconvs_3 = DenseGINConv2d(groups)
        self.bns_1 = nn.BatchNorm2d(in_dim)
        self.bns_2 = nn.BatchNorm2d(hidden_dim)
        self.bns_3 = nn.BatchNorm2d(out_dim)
        self.tconvs_tmp_1 = nn.Conv2d(2*in_dim, in_dim, (1, kern_size_mid[0]), padding='same')
        self.tconvs_tmp_2 = nn.Conv2d(2*hidden_dim, hidden_dim, (1, kern_size_mid[1]), padding='same')
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.linear = nn.Linear(out_dim, num_classes)

    def forward(self, x):
        expected = (self.seq_len, self.input_dim) if self.input_layout == 'BTC' else (self.input_dim, self.seq_len)
        if x.ndim != 3 or tuple(x.shape[1:]) != expected:
            raise ValueError(f'Expected [B,{expected[0]},{expected[1]}], got {tuple(x.shape)}')
        if self.input_layout == 'BTC':
            x = x.transpose(1, 2).contiguous()
        if self.pad:
            x = F.pad(x, (self.pad // 2, self.pad - self.pad // 2))
        freq = self.asb(x).unsqueeze(1)
        x = x.unsqueeze(1)
        adj, adj_f = self.g_constr(), self.g_constr_fre()
        # Stage 1: shared temporal convolution; separate group graphs.
        t1 = self.gconvs_1(self.bns_1(F.relu(self.tconvs_1(x))), adj)
        f1 = self.gconvs_1(self.tconvs_1(freq), adj_f)
        z1 = self.tconvs_tmp_1(torch.cat((t1, f1), dim=1))
        z1 = F.dropout(z1, self.dropout_size[0], self.training)
        # Stage 2: source propagates the first frequency stream separately.
        t2 = self.gconvs_2(self.bns_2(F.relu(self.tconvs_2(z1))), adj)
        b, e, n, t = f1.shape
        freq = self.asb(f1.reshape(b*e, n, t)).reshape(b, e, n, t)
        f2 = self.gconvs_2(self.tconvs_2(freq), adj_f)
        z2 = self.tconvs_tmp_2(torch.cat((t2, f2), dim=1))
        z2 = F.dropout(z2, self.dropout_size[1], self.training)
        # Stage 3: no separate frequency branch in the released forward.
        z3 = self.gconvs_3(self.bns_3(F.relu(self.tconvs_3(z2))), adj)
        z3 = F.dropout(z3, self.dropout_size[2], self.training)
        return self.linear(self.global_pool(z3).flatten(1))


if __name__ == '__main__':
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DTFPNet().to(device)
    x = torch.randn(2, 100, 19, device=device)
    y = torch.tensor([0, 1], device=device)
    logits = model(x)
    assert logits.shape == (2, 2)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    assert torch.isfinite(logits).all()
    assert model.asb.gru_in.weight_ih_l0.grad is not None
    assert model.linear.weight.grad is not None
    print('Input:', tuple(x.shape), 'Logits:', tuple(logits.shape))
    print('Loss:', loss.item())
    print('Parameters:', sum(p.numel() for p in model.parameters()))
    print('No gradient to hard graph embeddings (as in supplied source):', model.g_constr.emb_s.grad is None)
