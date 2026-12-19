"""EvoBrain adapted for fixed-length EEG classification, input [B,T,C].
Source: https://github.com/Kotoge/EvoBrain (Kotoge et al., NeurIPS 2025).
Original repository MIT, Copyright (c) 2025 Kotoge.
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Adaptation: 5 nonoverlapping windows of 20 samples by default, log FFT,
per-window absolute normalized cross-correlation (zero lag, no centering),
row top-k + diagonal; independent node/edge Mamba-1 streams, final states,
positive edge weights, detached directed Laplacian PE, two SSGConv K=1
(alpha=.05), concatenation and node-wise classifier followed by max pooling.
Corrects upstream B/S reshape, hidden/feature reshape and duplicate GNN class
missing SSGConv. Uses per-sample edge union rather than batch-wide union to
avoid predictions depending on other samples. Dense SSG equivalent to PyG K=1.
Native mamba_ssm backend recommended for CUDA training; explicit reference
backend implements the same Mamba-1 recurrence in plain PyTorch for CPU tests.
No native/reference numerical parity test has been performed.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


class ReferenceMamba(nn.Module):
    """Unfused Mamba-1 selective scan, for CPU or explicit diagnostic use."""
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        h = d_model * expand
        rank = math.ceil(d_model / 16)
        self.h, self.d_state, self.rank, self.d_conv = h, d_state, rank, d_conv
        self.in_proj = nn.Linear(d_model, 2*h, bias=False)
        self.conv1d = nn.Conv1d(h, h, d_conv, groups=h, padding=d_conv-1)
        self.x_proj = nn.Linear(h, rank+2*d_state, bias=False)
        self.dt_proj = nn.Linear(rank, h)
        nn.init.uniform_(self.dt_proj.weight, -rank**-.5, rank**-.5)
        dt = torch.exp(torch.rand(h)*(math.log(.1)-math.log(.001))+math.log(.001))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.dt_proj.bias._no_reinit = True
        self.A_log = nn.Parameter(torch.arange(1,d_state+1,dtype=torch.float32).log().repeat(h,1))
        self.D = nn.Parameter(torch.ones(h))
        self.A_log._no_weight_decay = True
        self.D._no_weight_decay = True
        self.out_proj = nn.Linear(h,d_model,bias=False)

    def forward(self, x):
        u,z = self.in_proj(x).chunk(2,dim=-1)
        u = F.silu(self.conv1d(u.transpose(1,2))[...,:x.size(1)].transpose(1,2))
        dt,b,c = self.x_proj(u).split([self.rank,self.d_state,self.d_state],dim=-1)
        dt = F.softplus(self.dt_proj(dt)).float()
        a = -self.A_log.float().exp()
        state = torch.zeros(x.size(0),self.h,self.d_state,device=x.device,dtype=torch.float32)
        ys=[]
        for t in range(x.size(1)):
            step = dt[:,t,:,None]
            ut = u[:,t].float()
            state = torch.exp(step*a)*state + step*b[:,t,None,:].float()*ut[:,:,None]
            yt = (state*c[:,t,None,:].float()).sum(-1)+self.D.float()*ut
            ys.append(yt)
        y = torch.stack(ys,dim=1).to(u.dtype)*F.silu(z)
        return self.out_proj(y)


def make_mamba(width, backend):
    if backend == 'reference':
        return ReferenceMamba(width)
    if backend != 'native':
        raise ValueError("backend must be 'native' or 'reference'")
    try:
        from mamba_ssm import Mamba
    except ImportError as exc:
        raise ImportError('Install mamba-ssm in your CUDA environment, or explicitly use backend="reference" for diagnostics.') from exc
    return Mamba(d_model=width,d_state=16,d_conv=4,expand=2)


def dynamic_adjacency(features, top_k):
    """[B,W,C,F] -> [B,W,C,C], original zero-lag normalized xcorr."""
    with torch.no_grad():
        unit = F.normalize(features.float(),p=2,dim=-1,eps=1e-12)
        a = (unit @ unit.transpose(-1,-2)).abs().clamp(max=1)
        eye = torch.eye(a.size(-1),device=a.device,dtype=torch.bool)
        mask = eye.expand_as(a).clone()
        if top_k:
            ids = a.masked_fill(eye,-torch.inf).topk(top_k,dim=-1).indices
            mask.scatter_(-1,ids,True)
        return (a*mask).masked_fill(eye,1.)


class DenseSSGConv(nn.Module):
    """SSGConv(alpha=.05,K=1), with source-row adjacency convention."""
    def __init__(self, in_dim, out_dim, alpha=.05):
        super().__init__()
        self.alpha = alpha
        self.lin = nn.Linear(in_dim,out_dim)
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self,x,a):
        # PyG source-to-target gcn_norm: incoming degree, existing loops retained.
        eye = torch.eye(a.size(-1),device=a.device,dtype=a.dtype)
        a = a + eye*(a.diagonal(dim1=-2,dim2=-1)==0).unsqueeze(-1)
        deg = a.sum(-2).clamp_min(1e-12).rsqrt()
        norm = deg.unsqueeze(-1)*a*deg.unsqueeze(-2)
        return self.lin(self.alpha*x+(1-self.alpha)*(norm.transpose(-1,-2)@x))


@torch.no_grad()
def laplacian_pe(a,k,random_sign):
    """Match directed normalized-Laplacian convention of upstream PyG PE.
    No gradient through eigendecomposition, as in the source implementation.
    CPU eig avoids CUDA synchronization for each individual small graph.
    """
    if k == 0:
        return a.new_empty(a.size(0),a.size(1),0)
    w = a.detach().float().cpu()
    n = w.size(-1)
    eye = torch.eye(n,dtype=w.dtype)
    w = w*(1-eye)
    degree = w.sum(-1)
    d = torch.where(degree>0,degree.clamp_min(1e-12).rsqrt(),0.)
    lap = eye-d.unsqueeze(-1)*w*d.unsqueeze(-2)
    values,vectors = torch.linalg.eig(lap)
    # numpy complex argsort in the original sorts by real, then imaginary.
    i = values.imag.argsort(dim=-1,stable=True)
    order = i.gather(-1,values.real.gather(-1,i).argsort(dim=-1,stable=True))
    pe = vectors.real.gather(-1,order[:,None,:].expand(-1,n,-1))[:,:,1:k+1]
    if random_sign:
        pe = pe*(torch.randint(0,2,(w.size(0),1,k))*2-1)
    else:
        # Canonical sign at evaluation; avoids random sign flips between calls.
        pivot = pe.abs().argmax(dim=1,keepdim=True)
        sign = pe.gather(1,pivot).sign()
        pe = pe*torch.where(sign==0,1.,sign)
    return pe.to(device=a.device,dtype=a.dtype)


class EvoBrain(nn.Module):
    def __init__(self,input_dim=19,seq_len=100,num_classes=2,num_windows=5,
                 embed_dim=100,hidden_dim=64,top_k=3,num_eigenvectors=16,
                 dropout=0.,use_fft=True,input_layout='BTC',backend='native',
                 agg='max',edge_chunk_size=4096):
        super().__init__()
        if seq_len%num_windows or seq_len//num_windows<2:
            raise ValueError('seq_len must divide into windows of >=2 samples')
        if not 0<=top_k<input_dim or not 0<=num_eigenvectors<input_dim:
            raise ValueError('top_k and num_eigenvectors must be < number of channels')
        if input_layout not in ('BTC','BCT') or agg not in ('max','mean','sum','concat'):
            raise ValueError('Invalid layout or aggregation')
        if edge_chunk_size<1:
            raise ValueError('edge_chunk_size must be positive')
        self.channels,self.seq_len,self.num_windows=input_dim,seq_len,num_windows
        self.window_len=seq_len//num_windows
        self.use_fft,self.input_layout,self.top_k=use_fft,input_layout,top_k
        self.num_eigenvectors,self.agg=num_eigenvectors,agg
        self.edge_chunk_size=edge_chunk_size
        f=self.window_len//2 if use_fft else self.window_len
        self.node_stream=nn.Sequential(nn.Linear(f,embed_dim),make_mamba(embed_dim,backend))
        self.edge_stream=nn.Sequential(nn.Linear(1,embed_dim),make_mamba(embed_dim,backend))
        self.edge_transform=nn.Linear(embed_dim,1)
        self.gnn1=DenseSSGConv(embed_dim+num_eigenvectors,embed_dim)
        self.gnn2=DenseSSGConv(embed_dim,hidden_dim)
        width=hidden_dim+embed_dim+num_eigenvectors
        self.fc=nn.Linear(width*input_dim if agg=='concat' else width,num_classes)
        self.dropout=nn.Dropout(dropout)

    def preprocess(self,x):
        if self.input_layout=='BCT':
            x=x.transpose(1,2)
        if x.ndim!=3 or x.shape[1:]!=(self.seq_len,self.channels):
            raise ValueError(f'Expected [B,{self.seq_len},{self.channels}] after layout conversion, got {tuple(x.shape)}')
        b=x.size(0)
        feat=x.reshape(b,self.num_windows,self.window_len,self.channels).transpose(-1,-2).contiguous()
        if self.use_fft:
            amp=torch.fft.rfft(feat.float(),dim=-1).abs()[...,:self.window_len//2]
            feat=torch.where(amp==0,1e-8,amp).log()
        return feat

    def forward(self,x,return_features=False):
        feat=self.preprocess(x)
        b,w,c,f=feat.shape
        adj=dynamic_adjacency(feat,self.top_k)
        nodes=self.node_stream(feat.transpose(1,2).reshape(b*c,w,f))[:,-1].reshape(b,c,-1)
        # Per-sample union of nonzero edges across time, not across batch.
        # Process only existing edge trajectories to avoid unnecessary Mamba work.
        bi,si,di=(adj.abs().sum(1)>1e-4).nonzero(as_tuple=True)
        edge_seq=adj.permute(0,2,3,1)[bi,si,di].unsqueeze(-1).to(nodes.dtype)
        weight_parts=[]
        for chunk in edge_seq.split(self.edge_chunk_size):
            state=self.edge_stream(chunk)[:,-1]
            weight_parts.append(F.softplus(self.edge_transform(state)).squeeze(-1))
        weights=torch.cat(weight_parts)
        evolved=weights.new_zeros(b,c,c).index_put((bi,si,di),weights)
        pe=laplacian_pe(evolved,self.num_eigenvectors,self.training)
        n=torch.tanh(torch.cat([nodes,pe],dim=-1))
        g=self.gnn2(torch.tanh(self.gnn1(n,evolved)),evolved)
        hidden=torch.cat([g,n],dim=-1)
        if self.agg=='concat':
            logits=self.fc(F.relu(self.dropout(hidden.flatten(1))))
        else:
            logits=self.fc(F.relu(self.dropout(hidden)))
            if self.agg=='max': logits=logits.max(dim=1).values
            elif self.agg=='mean': logits=logits.mean(dim=1)
            else: logits=logits.sum(dim=1)
        if return_features:
            return {'logits':logits,'node_features':nodes,'A_input':adj,'A_evolved':evolved,'laplacian_pe':pe,'hidden':hidden}
        return logits


EvoBrainClassifier=EvoBrain


def self_test(backend='reference'):
    device='cuda' if backend=='native' else 'cpu'
    torch.manual_seed(7)
    model=EvoBrain(backend=backend).to(device)
    x=torch.randn(2,100,19,device=device)
    y=torch.tensor([0,1],device=device)
    result=model(x,return_features=True)
    assert result['logits'].shape==(2,2)
    assert result['A_input'].shape==(2,5,19,19)
    assert result['laplacian_pe'].shape==(2,19,16)
    loss=F.cross_entropy(result['logits'],y)
    loss.backward()
    for module in (model.node_stream,model.edge_stream,model.edge_transform,model.gnn1,model.gnn2,model.fc):
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    with torch.no_grad():
        one=model(x[:1]); together=model(x)[:1]
        torch.testing.assert_close(one,together,atol=1e-4,rtol=1e-4)
    print('backend:',backend,'output:',tuple(result['logits'].shape),'loss:',loss.item())
    print('parameters:',sum(p.numel() for p in model.parameters()))
    print('Forward, backward, finite gradients and batch independence: PASS')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--backend',choices=['native','reference'],default='reference')
    self_test(p.parse_args().backend)
