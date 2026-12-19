import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

FACED_CHANNEL_NAMES = [
    "Fp1","Fp2","Fz","F3","F4","F7","F8","FC1","FC2","FC5","FC6",
    "Cz","C3","C4","T7","T8","CP1","CP2","CP5","CP6","Pz","P3",
    "P4","P7","P8","PO3","PO4","Oz","O1","O2","A1","A2"
]

def calculate_model_size(model):
    n = sum(p.numel() for p in model.parameters())
    return n * 4 / (1024 ** 2), n

def build_geometry_bias(channel_names, sigma=2.0, self_loop=True):
    pos = {
        "Fp1":(-1.6,4.4),"Fp2":(1.6,4.4),"F7":(-4.2,2.8),"F3":(-2.0,2.7),
        "Fz":(0.0,2.9),"F4":(2.0,2.7),"F8":(4.2,2.8),
        "FC5":(-3.3,1.4),"FC1":(-1.1,1.4),"FC2":(1.1,1.4),"FC6":(3.3,1.4),
        "T7":(-4.7,0.0),"C3":(-2.1,0.0),"Cz":(0.0,0.0),"C4":(2.1,0.0),"T8":(4.7,0.0),
        "CP5":(-3.3,-1.4),"CP1":(-1.1,-1.4),"CP2":(1.1,-1.4),"CP6":(3.3,-1.4),
        "P7":(-4.0,-2.7),"P3":(-2.0,-2.7),"Pz":(0.0,-2.9),"P4":(2.0,-2.7),"P8":(4.0,-2.7),
        "PO3":(-1.7,-3.7),"PO4":(1.7,-3.7),"O1":(-1.5,-4.5),"Oz":(0.0,-4.7),
        "O2":(1.5,-4.5),"A1":(-5.5,-0.2),"A2":(5.5,-0.2)
    }
    coords = torch.tensor([pos[c] for c in channel_names], dtype=torch.float32)
    d = torch.cdist(coords, coords)
    g = torch.exp(-(d ** 2) / (2 * sigma ** 2))
    if self_loop:
        g.fill_diagonal_(1.0)
    return g

def topk_rowwise(adj, k):
    if k is None or k >= adj.size(-1):
        return adj
    _, idx = torch.topk(adj, k, dim=-1)
    mask = torch.zeros_like(adj)
    mask.scatter_(-1, idx, 1.0)
    adj = adj * mask
    return adj / adj.sum(-1, keepdim=True).clamp_min(1e-8)

def build_batched_edge_index_from_adjs(adj_batch, eps=1e-8):
    B, N, _ = adj_batch.shape
    eis, ews = [], []
    for b in range(B):
        idx = (adj_batch[b] > eps).nonzero(as_tuple=False).t().contiguous()
        w = adj_batch[b][idx[0], idx[1]]
        eis.append(idx + b * N)
        ews.append(w)
    return torch.cat(eis, 1), torch.cat(ews, 0)

class TemporalViewEncoder(nn.Module):
    def __init__(self, num_feature=7, node_dim=64, dropout=0.25):
        super().__init__()
        self.node_dim = node_dim
        self.input_proj = nn.Sequential(
            nn.Linear(num_feature, node_dim), nn.GELU(), nn.LayerNorm(node_dim)
        )
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(node_dim,node_dim,3,padding=1,groups=node_dim,bias=False),
            nn.BatchNorm1d(node_dim), nn.GELU(),
            nn.Conv1d(node_dim,node_dim,5,padding=2,groups=node_dim,bias=False),
            nn.BatchNorm1d(node_dim), nn.GELU()
        )
        self.mix = nn.Sequential(
            nn.Linear(2*node_dim,node_dim), nn.GELU(), nn.Dropout(dropout),
            nn.LayerNorm(node_dim)
        )

    def forward(self, x):
        B,S,C,_ = x.shape
        base = self.input_proj(x)
        z = base.permute(0,2,3,1).contiguous().view(B*C,self.node_dim,S)
        z = self.temporal_conv(z)
        z = z.view(B,C,self.node_dim,S).permute(0,3,1,2).contiguous()
        return self.mix(torch.cat([base,z], dim=-1))

class SpectralViewEncoder(nn.Module):
    def __init__(self, num_feature=7, node_dim=64, spectral_dim=32, heads=4, dropout=0.25):
        super().__init__()
        self.num_feature = num_feature
        self.spectral_dim = spectral_dim
        self.value_proj = nn.Linear(1, spectral_dim)
        self.band_embedding = nn.Parameter(torch.randn(1,1,1,num_feature,spectral_dim)*0.02)
        self.attn = nn.MultiheadAttention(spectral_dim, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(spectral_dim)
        self.ffn = nn.Sequential(
            nn.Linear(spectral_dim,2*spectral_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(2*spectral_dim,spectral_dim), nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(spectral_dim)
        self.out = nn.Sequential(
            nn.Linear(num_feature*spectral_dim,node_dim), nn.GELU(),
            nn.Dropout(dropout), nn.LayerNorm(node_dim)
        )

    def forward(self, x):
        B,S,C,F = x.shape
        z = self.value_proj(x.unsqueeze(-1)) + self.band_embedding
        z = z.view(B*S*C,F,self.spectral_dim)
        a,_ = self.attn(z,z,z,need_weights=False)
        z = self.norm1(z+a)
        z = self.norm2(z+self.ffn(z))
        z = z.view(B,S,C,F*self.spectral_dim)
        return self.out(z)

class PairwiseEdgeScorer(nn.Module):
    def __init__(self, d_model, hidden_dim=64):
        super().__init__()
        self.src = nn.Linear(d_model, hidden_dim)
        self.dst = nn.Linear(d_model, hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim*4+1, hidden_dim), nn.GELU(), nn.Linear(hidden_dim,1)
        )

    def forward(self, x, geom):
        B,C,_ = x.shape
        s,d = self.src(x), self.dst(x)
        si = s.unsqueeze(2).expand(B,C,C,-1)
        dj = d.unsqueeze(1).expand(B,C,C,-1)
        g = geom.unsqueeze(0).unsqueeze(-1).expand(B,C,C,1)
        return self.mlp(torch.cat([si,dj,si-dj,si*dj,g],-1)).squeeze(-1)

class EdgewiseEvolvingSharedSpecificGraphLearner(nn.Module):
    def __init__(self, d_model, num_nodes, geom_bias, hidden_dim=64, topk=8,
                 temperature=0.7, geom_mix=0.2, residual_scale=0.5):
        super().__init__()
        self.num_nodes = num_nodes
        self.topk = topk
        self.temperature = temperature
        self.geom_mix = geom_mix
        self.residual_scale = residual_scale
        self.temp_base = PairwiseEdgeScorer(d_model,hidden_dim)
        self.freq_base = PairwiseEdgeScorer(d_model,hidden_dim)
        self.temp_res = PairwiseEdgeScorer(d_model,hidden_dim)
        self.freq_res = PairwiseEdgeScorer(d_model,hidden_dim)
        self.edge_gate = nn.Sequential(
            nn.Linear(4*d_model+2,hidden_dim), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim,1), nn.Sigmoid()
        )
        self.register_buffer("geom_bias", geom_bias.float())

    def _norm(self, scores):
        a = torch.softmax(scores/self.temperature, dim=-1)
        a = topk_rowwise(a,self.topk)
        eye = torch.eye(self.num_nodes,device=a.device,dtype=a.dtype).unsqueeze(0)
        a = 0.9*a + 0.1*eye
        return a/a.sum(-1,keepdim=True).clamp_min(1e-8)

    def _gate(self, xt, xf, prev, cand):
        B,C,D = xt.shape
        h = 0.5*(xt+xf)
        hi = h.unsqueeze(2).expand(B,C,C,D)
        hj = h.unsqueeze(1).expand(B,C,C,D)
        f = torch.cat([hi,hj,hi-hj,hi*hj,prev.unsqueeze(-1),cand.unsqueeze(-1)],-1)
        return self.edge_gate(f).squeeze(-1)

    def forward(self, xts, xfs):
        B,S,_,_ = xts.shape
        shareds, ats, afs, dts, dfs = [],[],[],[],[]
        prev = None
        geom = self.geom_bias.unsqueeze(0)
        for s in range(S):
            xt, xf = xts[:,s], xfs[:,s]
            es = 0.5*(self.temp_base(xt,self.geom_bias)+self.freq_base(xf,self.geom_bias))
            es = (1-self.geom_mix)*es + self.geom_mix*geom
            cand = self._norm(es)
            if prev is None:
                shared = cand
            else:
                alpha = self._gate(xt,xf,prev,cand)
                shared = alpha*prev + (1-alpha)*cand
                shared = shared/shared.sum(-1,keepdim=True).clamp_min(1e-8)
            dt = torch.tanh(self.temp_res(xt,self.geom_bias))*self.residual_scale
            df = torch.tanh(self.freq_res(xf,self.geom_bias))*self.residual_scale
            at = self._norm(torch.log(shared.clamp_min(1e-8))+dt)
            af = self._norm(torch.log(shared.clamp_min(1e-8))+df)
            shareds.append(shared); ats.append(at); afs.append(af); dts.append(dt); dfs.append(df)
            prev = shared
        return tuple(torch.stack(v,1) for v in (shareds,ats,afs,dts,dfs))

class DynamicGraphBlockFromAdj(nn.Module):
    def __init__(self, d_model, dropout=0.25):
        super().__init__()
        self.conv = GCNConv(d_model,d_model,add_self_loops=False,normalize=False)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, adjs):
        B,S,C,D = x.shape
        outs = []
        for s in range(S):
            ei,ew = build_batched_edge_index_from_adjs(adjs[:,s])
            flat = x[:,s].reshape(B*C,D)
            y = self.conv(flat,ei,ew)
            y = self.norm(self.drop(F.gelu(y))) + flat
            outs.append(y.view(B,C,D))
        return torch.stack(outs,1)

class NodeLevelDualFusion(nn.Module):
    def __init__(self, d_model, dropout=0.25):
        super().__init__()
        h = max(32,d_model)
        self.gate = nn.Sequential(
            nn.Linear(4*d_model,h), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(h,d_model), nn.Sigmoid()
        )
        self.out = nn.Sequential(nn.Linear(d_model,d_model),nn.GELU(),nn.Dropout(dropout))

    def forward(self, xt, xf):
        h = torch.cat([xt,xf,xt-xf,xt*xf],-1)
        g = self.gate(h)
        return self.out(g*xt+(1-g)*xf)

class ChannelAttentionFusion(nn.Module):
    def __init__(self, d_model, dropout=0.25):
        super().__init__()
        h=max(16,d_model//2)
        self.score=nn.Sequential(nn.Linear(d_model,h),nn.Tanh(),nn.Dropout(dropout),nn.Linear(h,1))
        self.value=nn.Linear(d_model,d_model)
        self.gate=nn.Sequential(nn.Linear(d_model,d_model),nn.Sigmoid())

    def forward(self,x):
        w=torch.softmax(self.score(x),dim=2)
        return (w*self.gate(x)*self.value(x)).sum(2)

class SequenceAttentionPooling(nn.Module):
    def __init__(self,d_model,dropout=0.25):
        super().__init__()
        h=max(16,d_model//2)
        self.pool=nn.Sequential(nn.Linear(d_model,h),nn.Tanh(),nn.Dropout(dropout),nn.Linear(h,1))
    def forward(self,x):
        w=torch.softmax(self.pool(x),dim=1)
        return (w*x).sum(1)

class BranchHead(nn.Module):
    def __init__(self,d_model,num_classes,dropout=0.25):
        super().__init__()
        self.cf=ChannelAttentionFusion(d_model,dropout)
        self.sp=SequenceAttentionPooling(d_model,dropout)
        self.cls=nn.Sequential(nn.Linear(d_model,d_model),nn.GELU(),nn.Dropout(dropout),
                               nn.Linear(d_model,num_classes))
    def forward(self,x):
        e=self.sp(self.cf(x))
        return self.cls(e),e

class TemporalContextBlock(nn.Module):
    def __init__(self,d_model,heads=4,dropout=0.25):
        super().__init__()
        self.attn=nn.MultiheadAttention(d_model,heads,dropout=dropout,batch_first=True)
        self.n1=nn.LayerNorm(d_model)
        self.ffn=nn.Sequential(nn.Linear(d_model,2*d_model),nn.GELU(),nn.Dropout(dropout),
                               nn.Linear(2*d_model,d_model),nn.Dropout(dropout))
        self.n2=nn.LayerNorm(d_model)
    def forward(self,x):
        a,_=self.attn(x,x,x,need_weights=False)
        x=self.n1(x+a)
        return self.n2(x+self.ffn(x))

class EEGEvoDualGraphEmTV2(nn.Module):
    def __init__(self, num_chan=32, num_feature=7, num_class=2, channel_names=None,
                 node_dim=64, graph_hidden_dim=64, spectral_dim=32, spectral_heads=4,
                 graph_topk=8, graph_temperature=0.7, graph_geom_mix=0.2,
                 residual_scale=0.5, geometry_sigma=2.0, gru_hidden=64,
                 gru_layers=1, bidirectional=True, temporal_attention_heads=4,
                 dropout=0.25):
        super().__init__()
        self.num_chan=num_chan; self.num_feature=num_feature; self.num_class=num_class
        if channel_names is None:
            channel_names = FACED_CHANNEL_NAMES if num_chan==32 else None
        if channel_names is None or len(channel_names)!=num_chan:
            raise ValueError("Provide channel_names when num_chan != 32")
        geom=build_geometry_bias(channel_names,geometry_sigma,True)
        self.register_buffer("geom_bias",geom)

        self.temporal_encoder=TemporalViewEncoder(num_feature,node_dim,dropout)
        self.frequency_encoder=SpectralViewEncoder(num_feature,node_dim,spectral_dim,spectral_heads,dropout)
        self.graph_learner=EdgewiseEvolvingSharedSpecificGraphLearner(
            node_dim,num_chan,self.geom_bias,graph_hidden_dim,graph_topk,
            graph_temperature,graph_geom_mix,residual_scale
        )
        self.temporal_graph=DynamicGraphBlockFromAdj(node_dim,dropout)
        self.frequency_graph=DynamicGraphBlockFromAdj(node_dim,dropout)
        self.temporal_aux_head=BranchHead(node_dim,num_class,dropout)
        self.frequency_aux_head=BranchHead(node_dim,num_class,dropout)
        self.dual_fusion=NodeLevelDualFusion(node_dim,dropout)
        self.channel_fusion=ChannelAttentionFusion(node_dim,dropout)
        self.gru=nn.GRU(node_dim,gru_hidden,gru_layers,batch_first=True,
                        dropout=dropout if gru_layers>1 else 0.0,bidirectional=bidirectional)
        out_dim=gru_hidden*(2 if bidirectional else 1)
        self.temporal_context=TemporalContextBlock(out_dim,temporal_attention_heads,dropout)
        self.seq_pool=SequenceAttentionPooling(out_dim,dropout)
        self.classifier=nn.Sequential(nn.Linear(out_dim,out_dim),nn.GELU(),nn.Dropout(dropout),
                                      nn.Linear(out_dim,num_class))

    def forward(self,x,return_features=False,return_dict=False):
        if x.ndim!=4:
            raise ValueError(f"Expected [B,S,C,F], got {tuple(x.shape)}")
        if x.size(2)!=self.num_chan or x.size(3)!=self.num_feature:
            raise ValueError(f"Expected [B,S,{self.num_chan},{self.num_feature}], got {tuple(x.shape)}")
        if not torch.isfinite(x).all():
            raise ValueError("Input contains NaN or Inf")

        xt=self.temporal_encoder(x)
        xf=self.frequency_encoder(x)
        ash,at,af,dt,df=self.graph_learner(xt,xf)
        gt=self.temporal_graph(xt,at)
        gf=self.frequency_graph(xf,af)
        lt,et=self.temporal_aux_head(gt)
        lf,ef=self.frequency_aux_head(gf)
        dual=self.dual_fusion(gt,gf)
        seq=self.channel_fusion(dual)
        seq,_=self.gru(seq)
        seq=self.temporal_context(seq)
        glob=self.seq_pool(seq)
        logits=self.classifier(glob)

        if not return_dict:
            return logits

        out={"fused_logits":logits,"temp_logits":lt,"freq_logits":lf,
             "A_shared":ash,"A_temp":at,"A_freq":af,
             "Delta_temp":dt,"Delta_freq":df}
        if return_features:
            out.update({"temporal_nodes":xt,"frequency_nodes":xf,
                        "temporal_graph":gt,"frequency_graph":gf,
                        "dual_graph":dual,"temp_embed":et,"freq_embed":ef,
                        "sequence_features":seq,"global_features":glob})
        return out

EEGEvoDualGraphEmT = EEGEvoDualGraphEmTV2

def graph_regularization_loss(outputs,geom_bias,smooth_weight=0.10,
                              shared_weight=0.10,residual_weight=0.02,geom_weight=0.05):
    ash=outputs["A_shared"]; at=outputs["A_temp"]; af=outputs["A_freq"]
    dt=outputs["Delta_temp"]; df=outputs["Delta_freq"]
    ls=((ash[:,1:]-ash[:,:-1])**2).mean() if ash.size(1)>1 else ash.new_tensor(0.0)
    lsh=((at-ash)**2).mean()+((af-ash)**2).mean()
    lr=(dt**2).mean()+(df**2).mean()
    gp=(1-geom_bias).unsqueeze(0).unsqueeze(0)
    lg=(gp*(ash+at+af)/3.0).mean()
    total=smooth_weight*ls+shared_weight*lsh+residual_weight*lr+geom_weight*lg
    return total,{"loss_graph_smooth":float(ls.detach()),"loss_graph_shared":float(lsh.detach()),
                  "loss_graph_residual":float(lr.detach()),"loss_graph_geom":float(lg.detach())}

def evo_dual_graph_loss(model,outputs,targets,label_smoothing=0.05,aux_weight=0.30,
                        smooth_weight=0.10,shared_weight=0.10,residual_weight=0.02,
                        geom_weight=0.05):
    ce=nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    lf=ce(outputs["fused_logits"],targets)
    lt=ce(outputs["temp_logits"],targets)
    lfr=ce(outputs["freq_logits"],targets)
    lg,stats=graph_regularization_loss(outputs,model.geom_bias,smooth_weight,
                                       shared_weight,residual_weight,geom_weight)
    loss=lf+aux_weight*lt+aux_weight*lfr+lg
    out={"loss_total":float(loss.detach()),"loss_fused":float(lf.detach()),
         "loss_temp":float(lt.detach()),"loss_freq":float(lfr.detach()),
         "loss_graph_reg":float(lg.detach())}
    out.update(stats)
    return loss,out

if __name__=="__main__":
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=EEGEvoDualGraphEmTV2().to(device)
    x=torch.randn(2,16,32,7,device=device)
    y=torch.randint(0,2,(2,),device=device)
    logits=model(x)
    out=model(x,return_dict=True,return_features=True)
    loss,stats=evo_dual_graph_loss(model,out,y)
    loss.backward()
    mb,n=calculate_model_size(model)
    print("Input:",x.shape)
    print("Logits:",logits.shape)
    print("Temporal nodes:",out["temporal_nodes"].shape)
    print("Spectral nodes:",out["frequency_nodes"].shape)
    print("A_shared:",out["A_shared"].shape)
    print("Loss:",stats["loss_total"])
    print("Parameters:",n)
    print("Model size (MB):",round(mb,2))
