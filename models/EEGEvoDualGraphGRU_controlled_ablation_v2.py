"""Controlled extensions of the original EEG model; leave legacy files unchanged.
Place beside EEGEvoDualGraphGRU.py. See registry and controlled_loss below.
"""
import torch
import torch.nn as nn
from EEGEvoDualGraphGRU import (
    EEGEvoDualGraphGRU, EvolvingSharedSpecificGraphLearner,
    CGX_CHANNEL_NAMES, topk_rowwise, evo_dual_graph_loss,
)

# Each graph factorial cell uses the same loss, including the matched full control.
FACTORIAL = ('factorial_full', 'factorial_no_recurrence',
             'factorial_independent_evolving', 'factorial_independent_nonrecurrent')
CHANNEL_GROUPS = {
    'mask_fp1_fp2': ('Fp1', 'Fp2'),
    'mask_frontal': ('F7', 'F3', 'Fz', 'F4', 'F8'),
    'mask_central': ('C3', 'Cz', 'C4'),
    'mask_temporal': ('T3', 'T4'),
    'mask_parietal': ('P7', 'P3', 'Pz', 'P4', 'P8'),
    'mask_occipital': ('O1', 'O2'),
}

class ControlledGraphLearner(EvolvingSharedSpecificGraphLearner):
    def _normalize_adj(self, scores):
        if bool(self.active_channels.all()):
            return super()._normalize_adj(scores)
        m = self.active_channels
        # Mask columns BEFORE top-k; zero inactive source rows afterwards.
        scores = scores.masked_fill(~m[None, None, :], float('-inf'))
        a = torch.softmax(scores / self.temperature, dim=-1)
        a = topk_rowwise(a, self.topk)
        eye = torch.eye(self.num_nodes, device=a.device, dtype=a.dtype)[None]
        a = (0.9 * a + 0.1 * eye) * (m[:, None] & m[None, :])
        return a / a.sum(-1, keepdim=True).clamp_min(1e-8)

    def forward(self, x_t, x_f):
        B, W, C, D = x_t.shape
        geom = self.geom_bias.unsqueeze(0)
        m = self.active_channels
        edge_mask = m[:, None] & m[None, :]
        shared, temp, freq, dts, dfs = [], [], [], [], []
        prev_t = prev_f = None
        for w in range(W):
            xt, xf = x_t[:, w], x_f[:, w]
            et = self.temp_base_scorer(xt, self.geom_bias)
            ef = self.freq_base_scorer(xf, self.geom_bias)
            # Identical normalization/residual order in all factorial cells.
            if self.independent:
                ct = self._normalize_adj((1-self.geom_mix)*et + self.geom_mix*geom)
                cf = self._normalize_adj((1-self.geom_mix)*ef + self.geom_mix*geom)
            else:
                ct = cf = self._normalize_adj((1-self.geom_mix)*(0.5*(et+ef)) + self.geom_mix*geom)
            if self.recurrence and prev_t is not None:
                # Keep the original pooling operation for the unmasked control.
                if bool(m.all()):
                    g = torch.cat([xt.mean(1), xf.mean(1)], -1)
                else:
                    g = torch.cat([xt[:, m].mean(1), xf[:, m].mean(1)], -1)
                alpha = self.state_gate(g).view(B, 1, 1)
                def evolve(old, candidate):
                    a = alpha*old + (1-alpha)*candidate
                    return a / a.sum(-1, keepdim=True).clamp_min(1e-8)
                bt = evolve(prev_t, ct)
                bf = evolve(prev_f, cf) if self.independent else bt
            else:
                bt, bf = ct, cf
            dt = torch.tanh(self.temp_res_scorer(xt, self.geom_bias))*self.residual_scale
            df = torch.tanh(self.freq_res_scorer(xf, self.geom_bias))*self.residual_scale
            dt, df = dt*edge_mask, df*edge_mask
            at = self._normalize_adj(torch.log(bt.clamp_min(1e-8)) + dt)
            af = self._normalize_adj(torch.log(bf.clamp_min(1e-8)) + df)
            # In independent cells this is diagnostic only, never used for propagation.
            shared.append((bt+bf)*0.5 if self.independent else bt)
            temp.append(at); freq.append(af); dts.append(dt); dfs.append(df)
            prev_t, prev_f = bt, bf
        return tuple(torch.stack(v, 1) for v in (shared, temp, freq, dts, dfs))

class ControlledEvoDualGraph(EEGEvoDualGraphGRU):
    def __init__(self, model_key='controlled_full', **kwargs):
        if model_key not in ABLATION_MODEL_REGISTRY:
            raise ValueError(f'Unknown model_key: {model_key}')
        if kwargs.get('input_dim', 19) != 19:
            raise ValueError('Controlled study requires the original 19-channel montage')
        super().__init__(**kwargs)
        self.model_key = model_key
        names = CHANNEL_GROUPS.get(model_key, ())
        if not set(names).issubset(self.channel_names):
            raise ValueError('Mask contains unavailable channels')
        mask = torch.tensor([c not in names for c in self.channel_names], dtype=torch.bool)
        if not mask.any():
            raise ValueError('At least one channel must remain active')
        self.register_buffer('active_channels', mask, persistent=False)
        # Reuse all original parameters, without reinitializing or changing names.
        self.graph_learner.__class__ = ControlledGraphLearner
        self.graph_learner.register_buffer('active_channels', mask.clone(), persistent=False)
        self.graph_learner.independent = model_key in FACTORIAL[2:]
        self.graph_learner.recurrence = model_key not in ('no_recurrence', FACTORIAL[1], FACTORIAL[3])

    def _pool_channels(self, module, x):
        if bool(self.active_channels.all()):
            return module(x)
        m = self.active_channels.view(1,1,-1,1)
        scores = module.score(x).masked_fill(~m, float('-inf'))
        return (scores.softmax(2)*module.gate(x)*module.value(x)).sum(2)

    def _aux(self, module, x):
        if bool(self.active_channels.all()):
            return module(x)
        z = module.seq_pool(self._pool_channels(module.channel_fusion, x))
        return module.classifier(z), z

    def forward(self, x, return_features=False):
        if x.ndim != 3 or x.shape[1:] != (self.seq_len, self.input_dim):
            raise ValueError(f'Expected [B,{self.seq_len},{self.input_dim}], got {x.shape}')
        m = self.active_channels.view(1,1,-1,1)
        x_norm = self._normalize(x.masked_fill(~m.squeeze(-1), 0.0)) * m.squeeze(-1)
        xt = self._build_temporal_nodes(x_norm) * m
        xf = self._build_frequency_nodes(x_norm) * m
        # Same downstream architecture; the unused encoder receives no gradients.
        if self.model_key == 'temporal_only':
            xf = xt
        elif self.model_key == 'frequency_only':
            xt = xf
        ash, at, af, dt, df = self.graph_learner(xt, xf)
        gt = self.temporal_graph(xt, at) * m
        gf = self.frequency_graph(xf, af) * m
        lt, et = self._aux(self.temporal_aux_head, gt)
        lf, ef = self._aux(self.frequency_aux_head, gf)
        if self.model_key == 'mean_fusion_controlled':
            dual = self.dual_fusion.out_proj(0.5*(gt+gf))
        else:
            dual = self.dual_fusion(gt, gf)
        dual = dual * m
        seq = self.seq_dropout(self._pool_channels(self.channel_fusion, dual))
        seq, _ = self.gru(seq)
        seq = self.post_gru_dropout(seq)
        glob = self.seq_pool(seq)
        out = dict(fused_logits=self.classifier(glob), temp_logits=lt, freq_logits=lf,
                   A_shared=ash, A_temp=at, A_freq=af, Delta_temp=dt, Delta_freq=df)
        if return_features:
            out.update(normalized=x_norm, temporal_nodes=xt, frequency_nodes=xf,
                       temporal_graph=gt, frequency_graph=gf, dual_graph=dual,
                       temp_embed=et, freq_embed=ef, seq_features=seq, global_features=glob)
        return out

ABLATION_MODEL_REGISTRY = {k: ControlledEvoDualGraph for k in (
    'controlled_full', 'temporal_only', 'frequency_only', 'no_recurrence',
    'mean_fusion_controlled', *FACTORIAL, *CHANNEL_GROUPS)}

def build_ablation_model(model_key, **kwargs):
    if model_key not in ABLATION_MODEL_REGISTRY:
        raise ValueError(f'Unknown controlled variant: {model_key}')
    return ControlledEvoDualGraph(model_key=model_key, **kwargs)


def controlled_loss(model, outputs, targets, label_smoothing=0.05, aux_weight=0.3,
                    smooth_weight=0.1, shared_weight=0.1, residual_weight=0.02,
                    geom_weight=0.05):
    """Original objective for ordinary controls; matched branch-wise loss for factorial.
    Masked channels are excluded from regularization (active-edge mean).
    """
    factorial = model.model_key in FACTORIAL
    m = model.active_channels
    if not factorial and bool(m.all()):
        return evo_dual_graph_loss(model, outputs, targets, label_smoothing=label_smoothing,
            aux_weight=aux_weight, smooth_weight=smooth_weight, shared_weight=shared_weight,
            residual_weight=residual_weight, geom_weight=geom_weight)
    def active(a):
        return a[..., m, :][..., m]
    ash, at, af, dt, df = [active(outputs[k]) for k in
        ('A_shared','A_temp','A_freq','Delta_temp','Delta_freq')]
    geom = model.geom_bias[m][:, m]
    zero = ash.new_zeros(())
    def smooth(a):
        return (a[:,1:]-a[:,:-1]).square().mean() if a.size(1)>1 else zero
    if factorial:
        ls = 0.5*(smooth(at)+smooth(af))
        lsh = zero
        lg = ((1-geom)*(at+af)*0.5).mean()
        shared_weight = 0.0
    else:
        ls = smooth(ash)
        lsh = (at-ash).square().mean()+(af-ash).square().mean()
        lg = ((1-geom)*(ash+at+af)/3).mean()
    lr = dt.square().mean()+df.square().mean()
    reg = smooth_weight*ls+shared_weight*lsh+residual_weight*lr+geom_weight*lg
    ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    main, t, f = [ce(outputs[k], targets) for k in ('fused_logits','temp_logits','freq_logits')]
    loss = main+aux_weight*(t+f)+reg
    stats = dict(loss_total=loss, loss_fused=main, loss_temp=t, loss_freq=f,
                 loss_graph_reg=reg, loss_graph_smooth=ls, loss_graph_shared=lsh,
                 loss_graph_residual=lr, loss_graph_geom=lg)
    return loss, {k: float(v.detach()) for k,v in stats.items()}
