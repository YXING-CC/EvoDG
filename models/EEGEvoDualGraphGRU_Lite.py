
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Utilities
# ============================================================

CGX_CHANNEL_NAMES = [
    "F7", "Fp1", "Fp2", "F8", "F3", "Fz", "F4", "C3", "Cz",
    "P8", "P7", "Pz", "P4", "T3", "P3", "O1", "O2", "C4", "T4"
]


def calculate_model_size(model):
    total_params = sum(p.numel() for p in model.parameters())
    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    total_bytes += sum(b.numel() * b.element_size() for b in model.buffers())
    return total_bytes / (1024 ** 2), total_params


def build_geometry_bias(channel_names, sigma=2.0, self_loop=True):
    channel_pos = {
        "Fp1": (-2.0,  4.0),
        "Fp2": ( 2.0,  4.0),
        "F7":  (-4.0,  2.0),
        "F3":  (-2.0,  2.0),
        "Fz":  ( 0.0,  2.2),
        "F4":  ( 2.0,  2.0),
        "F8":  ( 4.0,  2.0),
        "T3":  (-4.5,  0.0),
        "C3":  (-2.0,  0.0),
        "Cz":  ( 0.0,  0.0),
        "C4":  ( 2.0,  0.0),
        "T4":  ( 4.5,  0.0),
        "P7":  (-4.0, -2.0),
        "P3":  (-2.0, -2.0),
        "Pz":  ( 0.0, -2.2),
        "P4":  ( 2.0, -2.0),
        "P8":  ( 4.0, -2.0),
        "O1":  (-2.0, -4.0),
        "O2":  ( 2.0, -4.0),
    }

    coords = torch.tensor(
        [channel_pos[ch] for ch in channel_names],
        dtype=torch.float32
    )
    dist = torch.cdist(coords, coords, p=2)
    bias = torch.exp(-(dist ** 2) / (2 * sigma ** 2))

    if self_loop:
        bias.fill_diagonal_(1.0)

    return bias


def topk_rowwise(adj, k):
    if k is None or k >= adj.size(-1):
        return adj

    _, idx = torch.topk(adj, k=k, dim=-1)
    mask = torch.zeros_like(adj)
    mask.scatter_(-1, idx, 1.0)
    adj = adj * mask

    return adj / adj.sum(dim=-1, keepdim=True).clamp_min(1e-8)


# ============================================================
# Raw EEG feature encoders
# ============================================================

class MultiScaleTemporalStem(nn.Module):
    """
    Input : [B, T, C]
    Output: [B, T, C, D_t]
    """
    def __init__(self, input_dim, branch_dim=8, kernels=(3, 7), dropout=0.2):
        super().__init__()
        self.input_dim = input_dim
        self.branch_dim = branch_dim

        self.branches = nn.ModuleList()

        for k in kernels:
            self.branches.append(
                nn.Sequential(
                    nn.Conv1d(
                        in_channels=input_dim,
                        out_channels=input_dim * branch_dim,
                        kernel_size=k,
                        padding=k // 2,
                        groups=input_dim,
                        bias=False,
                    ),
                    nn.BatchNorm1d(input_dim * branch_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
            )

        self.out_dim = len(kernels) * branch_dim

    def forward(self, x):
        x_c = x.transpose(1, 2)
        outs = []

        for branch in self.branches:
            y = branch(x_c)
            B, _, T = y.shape

            y = y.view(
                B,
                self.input_dim,
                self.branch_dim,
                T
            ).permute(0, 3, 1, 2)

            outs.append(y)

        return torch.cat(outs, dim=-1)


class DynamicLocalBandPowerEncoder(nn.Module):
    """
    Input : [B, T, C]
    Output: [B, T, C, F]
    """
    def __init__(
        self,
        sfreq=50,
        bands=((4, 8), (8, 13), (13, 30), (30, 45)),
        window_size=20,
        use_relative=True,
        log_power=True,
        eps=1e-6,
    ):
        super().__init__()

        self.sfreq = sfreq
        self.bands = bands
        self.window_size = window_size
        self.use_relative = use_relative
        self.log_power = log_power
        self.eps = eps

    def forward(self, x):
        B, T, C = x.shape

        x_bc_t = x.transpose(1, 2)

        pad_left = self.window_size // 2
        pad_right = self.window_size - 1 - pad_left

        x_bc_t = F.pad(
            x_bc_t,
            (pad_left, pad_right),
            mode="reflect"
        )

        x_win = x_bc_t.unfold(
            dimension=-1,
            size=self.window_size,
            step=1
        )

        win = torch.hann_window(
            self.window_size,
            device=x.device,
            dtype=x.dtype
        ).view(1, 1, 1, self.window_size)

        x_win = x_win * win

        fft = torch.fft.rfft(x_win, dim=-1)
        psd = (fft.real ** 2 + fft.imag ** 2) / self.window_size

        freqs = torch.fft.rfftfreq(
            self.window_size,
            d=1.0 / self.sfreq
        ).to(x.device)

        total_mask = (
            (freqs >= self.bands[0][0]) &
            (freqs < self.bands[-1][1])
        )

        total_power = (
            psd[..., total_mask]
            .sum(dim=-1, keepdim=True)
            + self.eps
        )

        band_feats = []

        for f_low, f_high in self.bands:
            mask = (freqs >= f_low) & (freqs < f_high)
            bp = psd[..., mask].sum(dim=-1)
            band_feats.append(bp)

        band_feats = torch.stack(band_feats, dim=-1)

        abs_feats = (
            torch.log(band_feats + self.eps)
            if self.log_power
            else band_feats
        )

        if self.use_relative:
            rel_feats = band_feats / total_power

            rel_feats = (
                torch.log(rel_feats + self.eps)
                if self.log_power
                else rel_feats
            )

            out = torch.cat(
                [abs_feats, rel_feats],
                dim=-1
            )
        else:
            out = abs_feats

        return out.permute(0, 2, 1, 3).contiguous()


class WindowAggregator(nn.Module):
    """
    [B,T,C,D] -> [B,W,C,D]
    """
    def __init__(self, seq_len=100, num_windows=10):
        super().__init__()

        assert seq_len % num_windows == 0

        self.num_windows = num_windows
        self.win_len = seq_len // num_windows

    def forward(self, x):
        B, T, C, D = x.shape

        x = x.view(
            B,
            self.num_windows,
            self.win_len,
            C,
            D
        )

        return x.mean(dim=2)


# ============================================================
# Lightweight evolving shared-specific graph learner
# ============================================================

class LightweightEdgeScorer(nn.Module):
    """
    Low-dimensional Q/K affinity scorer.

    Cost is much lower than explicit pairwise feature expansion.
    """
    def __init__(self, d_model, edge_dim=16):
        super().__init__()

        self.q_proj = nn.Linear(
            d_model,
            edge_dim,
            bias=False
        )

        self.k_proj = nn.Linear(
            d_model,
            edge_dim,
            bias=False
        )

        self.scale = edge_dim ** -0.5

    def forward(self, x):
        q = self.q_proj(x)
        k = self.k_proj(x)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        return torch.matmul(
            q,
            k.transpose(-1, -2)
        ) * self.scale


class LowRankResidualScorer(nn.Module):
    """
    Low-rank branch-specific residual graph.
    """
    def __init__(self, d_model, edge_dim=8):
        super().__init__()

        self.left = nn.Linear(
            d_model,
            edge_dim,
            bias=False
        )

        self.right = nn.Linear(
            d_model,
            edge_dim,
            bias=False
        )

        self.scale = edge_dim ** -0.5

    def forward(self, x):
        l = self.left(x)
        r = self.right(x)

        return torch.matmul(
            l,
            r.transpose(-1, -2)
        ) * self.scale


class EvolvingSharedSpecificGraphLearnerLite(nn.Module):
    """
    Three-scorer version:
      - shared scorer
      - temporal residual scorer
      - frequency residual scorer

    Input:
      x_t, x_f: [B,W,C,D]

    Output:
      A_shared, A_temp, A_freq,
      Delta_temp, Delta_freq
    """
    def __init__(
        self,
        d_model,
        num_nodes,
        geom_bias,
        edge_dim=16,
        residual_edge_dim=8,
        topk=8,
        temperature=0.7,
        geom_mix=0.2,
        residual_scale=0.5,
        gate_hidden=32,
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.topk = topk
        self.temperature = temperature
        self.geom_mix = geom_mix
        self.residual_scale = residual_scale

        self.shared_scorer = LightweightEdgeScorer(
            d_model,
            edge_dim=edge_dim
        )

        self.temp_res_scorer = LowRankResidualScorer(
            d_model,
            edge_dim=residual_edge_dim
        )

        self.freq_res_scorer = LowRankResidualScorer(
            d_model,
            edge_dim=residual_edge_dim
        )

        self.shared_input_proj = nn.Linear(
            2 * d_model,
            d_model
        )

        self.state_gate = nn.Sequential(
            nn.Linear(
                2 * d_model,
                gate_hidden
            ),
            nn.GELU(),
            nn.Linear(
                gate_hidden,
                1
            ),
            nn.Sigmoid()
        )

        self.register_buffer(
            "geom_bias",
            geom_bias.float()
        )

    def _normalize_adj(self, scores):
        adj = torch.softmax(
            scores / self.temperature,
            dim=-1
        )

        adj = topk_rowwise(
            adj,
            self.topk
        )

        eye = torch.eye(
            self.num_nodes,
            device=adj.device
        ).view(1, self.num_nodes, self.num_nodes)

        adj = 0.9 * adj + 0.1 * eye

        return adj / adj.sum(
            dim=-1,
            keepdim=True
        ).clamp_min(1e-8)

    def forward(self, x_t, x_f):
        B, W, C, D = x_t.shape

        shared_list = []
        temp_list = []
        freq_list = []
        delta_t_list = []
        delta_f_list = []

        prev = None

        for w in range(W):
            xt = x_t[:, w]
            xf = x_f[:, w]

            shared_nodes = self.shared_input_proj(
                torch.cat([xt, xf], dim=-1)
            )

            scores_shared = self.shared_scorer(
                shared_nodes
            )

            if self.geom_mix > 0:
                scores_shared = (
                    (1.0 - self.geom_mix) * scores_shared
                    + self.geom_mix *
                    self.geom_bias.unsqueeze(0)
                )

            candidate = self._normalize_adj(
                scores_shared
            )

            if prev is None:
                shared = candidate

            else:
                gate_input = torch.cat(
                    [
                        xt.mean(dim=1),
                        xf.mean(dim=1)
                    ],
                    dim=-1
                )

                alpha = self.state_gate(
                    gate_input
                ).view(B, 1, 1)

                shared = (
                    alpha * prev
                    + (1.0 - alpha) * candidate
                )

                shared = shared / shared.sum(
                    dim=-1,
                    keepdim=True
                ).clamp_min(1e-8)

            delta_t = torch.tanh(
                self.temp_res_scorer(xt)
            ) * self.residual_scale

            delta_f = torch.tanh(
                self.freq_res_scorer(xf)
            ) * self.residual_scale

            A_t = self._normalize_adj(
                torch.log(
                    shared.clamp_min(1e-8)
                ) + delta_t
            )

            A_f = self._normalize_adj(
                torch.log(
                    shared.clamp_min(1e-8)
                ) + delta_f
            )

            shared_list.append(shared)
            temp_list.append(A_t)
            freq_list.append(A_f)
            delta_t_list.append(delta_t)
            delta_f_list.append(delta_f)

            prev = shared

        return (
            torch.stack(shared_list, dim=1),
            torch.stack(temp_list, dim=1),
            torch.stack(freq_list, dim=1),
            torch.stack(delta_t_list, dim=1),
            torch.stack(delta_f_list, dim=1),
        )


# ============================================================
# Fast dense graph propagation
# ============================================================

class FastDynamicGraphConv(nn.Module):
    """
    Dense batched graph propagation.

    x   : [B,W,C,D]
    adj : [B,W,C,C]
    """
    def __init__(
        self,
        d_model,
        dropout=0.2
    ):
        super().__init__()

        self.linear = nn.Linear(
            d_model,
            d_model,
            bias=False
        )

        self.norm = nn.LayerNorm(
            d_model
        )

        self.dropout = nn.Dropout(
            dropout
        )

    def forward(self, x, adj):
        residual = x

        h = self.linear(x)

        out = torch.matmul(
            adj,
            h
        )

        out = F.gelu(out)
        out = self.dropout(out)
        out = self.norm(out)

        return residual + out


# ============================================================
# Fusion and heads
# ============================================================

class NodeLevelDualFusion(nn.Module):
    def __init__(
        self,
        d_model,
        dropout=0.2
    ):
        super().__init__()

        hidden = max(
            32,
            d_model
        )

        self.gate = nn.Sequential(
            nn.Linear(
                4 * d_model,
                hidden
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                hidden,
                d_model
            ),
            nn.Sigmoid()
        )

        self.out_proj = nn.Sequential(
            nn.Linear(
                d_model,
                d_model
            ),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, x_t, x_f):
        h = torch.cat(
            [
                x_t,
                x_f,
                x_t - x_f,
                x_t * x_f
            ],
            dim=-1
        )

        gate = self.gate(h)

        fused = (
            gate * x_t
            + (1.0 - gate) * x_f
        )

        return self.out_proj(fused)


class ChannelAttentionFusion(nn.Module):
    def __init__(
        self,
        d_model,
        dropout=0.2
    ):
        super().__init__()

        hidden = max(
            16,
            d_model // 2
        )

        self.score = nn.Sequential(
            nn.Linear(
                d_model,
                hidden
            ),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(
                hidden,
                1
            )
        )

        self.value = nn.Linear(
            d_model,
            d_model
        )

        self.gate = nn.Sequential(
            nn.Linear(
                d_model,
                d_model
            ),
            nn.Sigmoid()
        )

    def forward(self, x):
        score = self.score(x)
        weight = torch.softmax(
            score,
            dim=2
        )

        value = self.value(x)
        gate = self.gate(x)

        return (
            weight * gate * value
        ).sum(dim=2)


class SequenceAttentionPooling(nn.Module):
    def __init__(
        self,
        d_model,
        dropout=0.2
    ):
        super().__init__()

        hidden = max(
            16,
            d_model // 2
        )

        self.pool = nn.Sequential(
            nn.Linear(
                d_model,
                hidden
            ),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(
                hidden,
                1
            )
        )

    def forward(self, x):
        weight = torch.softmax(
            self.pool(x),
            dim=1
        )

        return (
            weight * x
        ).sum(dim=1)


class BranchHead(nn.Module):
    def __init__(
        self,
        d_model,
        num_classes=2,
        dropout=0.2
    ):
        super().__init__()

        self.channel_fusion = ChannelAttentionFusion(
            d_model,
            dropout
        )

        self.seq_pool = SequenceAttentionPooling(
            d_model,
            dropout
        )

        self.classifier = nn.Sequential(
            nn.Linear(
                d_model,
                d_model
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                d_model,
                num_classes
            )
        )

    def forward(self, x):
        z = self.channel_fusion(x)
        z = self.seq_pool(z)

        return (
            self.classifier(z),
            z
        )


# ============================================================
# Main raw EEG model
# ============================================================

class EEGEvoDualGraphGRU_Lite(nn.Module):
    """
    Lightweight EvoDG for raw EEG [B,100,19].

    Main changes from the heavy version:
      1) projected Q/K shared graph scorer
      2) low-rank temporal/frequency residual scorers
      3) only three graph scorers
      4) dense batched graph propagation
      5) no PyG edge-index construction
    """
    def __init__(
        self,
        input_dim=19,
        seq_len=100,
        num_classes=2,
        sfreq=100,
        num_windows=10,
        temporal_branch_dim=8,
        node_dim=64,
        edge_dim=16,
        residual_edge_dim=8,
        gru_hidden=64,
        gru_layers=2,
        dropout=0.2,
        bidirectional=True,
        graph_topk=8,
        graph_temperature=0.7,
        graph_geom_mix=0.2,
        residual_scale=0.5,
        freq_bands=((4, 8), (8, 13), (13, 30), (30, 45)),
        local_window_size=20,
        aux_loss_weight=0.3,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.seq_len = seq_len
        self.num_classes = num_classes
        self.num_windows = num_windows
        self.aux_loss_weight = aux_loss_weight

        self.channel_names = CGX_CHANNEL_NAMES[:input_dim]

        geom_bias = build_geometry_bias(
            self.channel_names,
            sigma=2.0,
            self_loop=True
        )

        self.register_buffer(
            "geom_bias",
            geom_bias
        )

        self.temporal_stem = MultiScaleTemporalStem(
            input_dim=input_dim,
            branch_dim=temporal_branch_dim,
            kernels=(3, 7),
            dropout=dropout
        )

        self.band_encoder = DynamicLocalBandPowerEncoder(
            sfreq=sfreq,
            bands=freq_bands,
            window_size=local_window_size,
            use_relative=True,
            log_power=True
        )

        temporal_in_dim = (
            1
            + self.temporal_stem.out_dim
        )

        freq_in_dim = (
            len(freq_bands) * 2
        )

        self.temporal_proj = nn.Sequential(
            nn.Linear(
                temporal_in_dim,
                node_dim
            ),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.frequency_proj = nn.Sequential(
            nn.Linear(
                freq_in_dim,
                node_dim
            ),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.temporal_window = WindowAggregator(
            seq_len=seq_len,
            num_windows=num_windows
        )

        self.frequency_window = WindowAggregator(
            seq_len=seq_len,
            num_windows=num_windows
        )

        self.graph_learner = (
            EvolvingSharedSpecificGraphLearnerLite(
                d_model=node_dim,
                num_nodes=input_dim,
                geom_bias=self.geom_bias,
                edge_dim=edge_dim,
                residual_edge_dim=residual_edge_dim,
                topk=graph_topk,
                temperature=graph_temperature,
                geom_mix=graph_geom_mix,
                residual_scale=residual_scale
            )
        )

        self.temporal_graph = FastDynamicGraphConv(
            node_dim,
            dropout=dropout
        )

        self.frequency_graph = FastDynamicGraphConv(
            node_dim,
            dropout=dropout
        )

        self.temporal_aux_head = BranchHead(
            node_dim,
            num_classes,
            dropout
        )

        self.frequency_aux_head = BranchHead(
            node_dim,
            num_classes,
            dropout
        )

        self.dual_fusion = NodeLevelDualFusion(
            node_dim,
            dropout
        )

        self.channel_fusion = ChannelAttentionFusion(
            node_dim,
            dropout
        )

        self.gru = nn.GRU(
            input_size=node_dim,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            dropout=(
                dropout
                if gru_layers > 1
                else 0.0
            ),
            bidirectional=bidirectional
        )

        gru_out_dim = (
            gru_hidden
            * (2 if bidirectional else 1)
        )

        self.seq_pool = SequenceAttentionPooling(
            gru_out_dim,
            dropout
        )

        self.classifier = nn.Sequential(
            nn.Linear(
                gru_out_dim,
                gru_out_dim
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                gru_out_dim,
                num_classes
            )
        )

    def _normalize(self, x):
        mean = x.mean(
            dim=1,
            keepdim=True
        )

        std = x.std(
            dim=1,
            keepdim=True
        ).clamp_min(1e-5)

        return (
            x - mean
        ) / std

    def _build_temporal_nodes(self, x):
        raw = x.unsqueeze(-1)

        temp = self.temporal_stem(x)

        z = torch.cat(
            [raw, temp],
            dim=-1
        )

        z = self.temporal_proj(z)
        z = self.temporal_window(z)

        return z

    def _build_frequency_nodes(self, x):
        z = self.band_encoder(x)
        z = self.frequency_proj(z)
        z = self.frequency_window(z)

        return z

    def forward(
        self,
        x,
        return_features=False
    ):
        if x.ndim != 3:
            raise ValueError(
                f"Expected [B,T,C], got {tuple(x.shape)}"
            )

        if (
            x.size(1) != self.seq_len
            or x.size(2) != self.input_dim
        ):
            raise ValueError(
                f"Expected [B,{self.seq_len},{self.input_dim}], "
                f"got {tuple(x.shape)}"
            )

        x_norm = self._normalize(x)

        x_t_nodes = self._build_temporal_nodes(
            x_norm
        )

        x_f_nodes = self._build_frequency_nodes(
            x_norm
        )

        (
            A_shared,
            A_t,
            A_f,
            Delta_t,
            Delta_f
        ) = self.graph_learner(
            x_t_nodes,
            x_f_nodes
        )

        x_t_graph = self.temporal_graph(
            x_t_nodes,
            A_t
        )

        x_f_graph = self.frequency_graph(
            x_f_nodes,
            A_f
        )

        temp_logits, temp_embed = (
            self.temporal_aux_head(
                x_t_graph
            )
        )

        freq_logits, freq_embed = (
            self.frequency_aux_head(
                x_f_graph
            )
        )

        x_dual = self.dual_fusion(
            x_t_graph,
            x_f_graph
        )

        x_seq = self.channel_fusion(
            x_dual
        )

        x_seq, _ = self.gru(
            x_seq
        )

        x_global = self.seq_pool(
            x_seq
        )

        fused_logits = self.classifier(
            x_global
        )

        out = {
            "fused_logits": fused_logits,
            "temp_logits": temp_logits,
            "freq_logits": freq_logits,
            "A_shared": A_shared,
            "A_temp": A_t,
            "A_freq": A_f,
            "Delta_temp": Delta_t,
            "Delta_freq": Delta_f
        }

        if return_features:
            out.update({
                "normalized": x_norm,
                "temporal_nodes": x_t_nodes,
                "frequency_nodes": x_f_nodes,
                "temporal_graph": x_t_graph,
                "frequency_graph": x_f_graph,
                "dual_graph": x_dual,
                "temp_embed": temp_embed,
                "freq_embed": freq_embed,
                "seq_features": x_seq,
                "global_features": x_global
            })

        return out


# ============================================================
# Loss functions
# ============================================================

def graph_regularization_loss(
    outputs,
    geom_bias,
    smooth_weight=0.10,
    shared_weight=0.10,
    residual_weight=0.02,
    geom_weight=0.05,
):
    A_shared = outputs["A_shared"]
    A_temp = outputs["A_temp"]
    A_freq = outputs["A_freq"]

    Delta_temp = outputs["Delta_temp"]
    Delta_freq = outputs["Delta_freq"]

    if A_shared.size(1) > 1:
        loss_smooth = (
            (
                A_shared[:, 1:]
                - A_shared[:, :-1]
            ) ** 2
        ).mean()
    else:
        loss_smooth = torch.tensor(
            0.0,
            device=A_shared.device
        )

    loss_shared = (
        (
            A_temp - A_shared
        ) ** 2
    ).mean() + (
        (
            A_freq - A_shared
        ) ** 2
    ).mean()

    loss_residual = (
        Delta_temp ** 2
    ).mean() + (
        Delta_freq ** 2
    ).mean()

    geom_penalty = (
        1.0 - geom_bias
    ).unsqueeze(0).unsqueeze(0)

    loss_geom = (
        geom_penalty
        * (
            A_shared
            + A_temp
            + A_freq
        ) / 3.0
    ).mean()

    total = (
        smooth_weight * loss_smooth
        + shared_weight * loss_shared
        + residual_weight * loss_residual
        + geom_weight * loss_geom
    )

    return total


def evo_dual_graph_loss(
    model,
    outputs,
    targets,
    label_smoothing=0.05,
    aux_weight=0.3,
    smooth_weight=0.10,
    shared_weight=0.10,
    residual_weight=0.02,
    geom_weight=0.05,
):
    criterion = nn.CrossEntropyLoss(
        label_smoothing=label_smoothing
    )

    loss_fused = criterion(
        outputs["fused_logits"],
        targets
    )

    loss_temp = criterion(
        outputs["temp_logits"],
        targets
    )

    loss_freq = criterion(
        outputs["freq_logits"],
        targets
    )

    graph_loss = graph_regularization_loss(
        outputs,
        model.geom_bias,
        smooth_weight=smooth_weight,
        shared_weight=shared_weight,
        residual_weight=residual_weight,
        geom_weight=geom_weight
    )

    loss = (
        loss_fused
        + aux_weight * loss_temp
        + aux_weight * loss_freq
        + graph_loss
    )

    stats = {
        "loss_total": loss.item(),
        "loss_fused": loss_fused.item(),
        "loss_temp": loss_temp.item(),
        "loss_freq": loss_freq.item(),
        "loss_graph_reg": graph_loss.item()
    }

    return loss, stats


# ============================================================
# Sanity test
# ============================================================

if __name__ == "__main__":
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = EEGEvoDualGraphGRU_Lite(
        input_dim=19,
        seq_len=100,
        num_classes=2,
        sfreq=100,
        num_windows=10,
        temporal_branch_dim=8,
        node_dim=64,
        edge_dim=16,
        residual_edge_dim=8,
        gru_hidden=64,
        gru_layers=2,
        dropout=0.2,
        bidirectional=True,
        graph_topk=8,
        graph_temperature=0.7,
        graph_geom_mix=0.2,
        residual_scale=0.5,
        local_window_size=20
    ).to(device)

    x = torch.randn(
        8,
        100,
        19,
        device=device
    )

    y = torch.randint(
        0,
        2,
        (8,),
        device=device
    )

    outputs = model(
        x,
        return_features=True
    )

    loss, stats = evo_dual_graph_loss(
        model,
        outputs,
        y
    )

    loss.backward()

    size_mb, params = calculate_model_size(
        model
    )

    print("Input              :", tuple(x.shape))
    print("Output             :", tuple(outputs["fused_logits"].shape))
    print("A_shared           :", tuple(outputs["A_shared"].shape))
    print("Temporal graph     :", tuple(outputs["temporal_graph"].shape))
    print("Frequency graph    :", tuple(outputs["frequency_graph"].shape))
    print("Global feature     :", tuple(outputs["global_features"].shape))
    print(f"Loss               : {stats['loss_total']:.4f}")
    print(f"Params             : {params / 1e6:.4f} M")
    print(f"Size               : {size_mb:.3f} MB")
