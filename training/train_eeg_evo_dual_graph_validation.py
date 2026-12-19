"""Original EvoDG or supplied Lite variant; native multi-objective loss."""
import torch
from torch import nn
from training_utils_validation import parser,run


def factory(name,a):
    kw=dict(input_dim=19,seq_len=100,num_classes=2,sfreq=a.sfreq,num_windows=10,temporal_branch_dim=8,node_dim=128,gru_hidden=128,gru_layers=3,dropout=.3,bidirectional=True,graph_topk=8,graph_temperature=.7,graph_geom_mix=.2,residual_scale=.5,freq_bands=((4,8),(8,13),(13,25)) if a.sfreq==50 else ((4,8),(8,13),(13,30),(30,45)),local_window_size=20,aux_loss_weight=.3)
    if name=='EvoDG':
        from EEGEvoDualGraphGRU import EEGEvoDualGraphGRU
        m=EEGEvoDualGraphGRU(**kw,graph_hidden_dim=128)
    else:
        from EEGEvoDualGraphGRU_Lite import EEGEvoDualGraphGRU_Lite
        m=EEGEvoDualGraphGRU_Lite(**kw)
    for layer in m.modules():
        if isinstance(layer,(nn.Linear,nn.Conv1d,nn.Conv2d)):
            nn.init.xavier_normal_(layer.weight)
            if layer.bias is not None:nn.init.zeros_(layer.bias)
        elif isinstance(layer,(nn.LSTM,nn.GRU)):
            for key,p in layer.named_parameters():
                if 'weight_ih' in key:nn.init.xavier_normal_(p)
                elif 'weight_hh' in key:nn.init.orthogonal_(p)
                elif 'bias' in key:nn.init.zeros_(p)
    return m

def forward(name,m,x):return m(x)
def loss_fn(m,out,y):
    if type(m).__name__.endswith('Lite'):
        from EEGEvoDualGraphGRU_Lite import evo_dual_graph_loss
    else:
        from EEGEvoDualGraphGRU import evo_dual_graph_loss
    loss,stats=evo_dual_graph_loss(m,out,y,label_smoothing=.05,aux_weight=.3,smooth_weight=.1,shared_weight=.1,residual_weight=.02,geom_weight=.05)
    # Lite's native loss omits individual graph terms from its logging.
    s,t,f=out['A_shared'],out['A_temp'],out['A_freq']
    stats.update(loss_graph_smooth=((s[:,1:]-s[:,:-1])**2).mean().item(),loss_graph_shared=(((t-s)**2).mean()+((f-s)**2).mean()).item(),loss_graph_residual=((out['Delta_temp']**2).mean()+(out['Delta_freq']**2).mean()).item(),loss_graph_geom=((1-m.geom_bias)*(s+t+f)/3).mean().item())
    return loss,stats

def optim_factory(m,a):
    opt=torch.optim.AdamW(m.parameters(),lr=a.learning_rate,betas=(.9,.999),weight_decay=a.weight_decay)
    return opt,torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.num_epochs,eta_min=1e-5)

if __name__=='__main__':
    p=parser(__doc__,'results/validation_revision')
    p.add_argument('--model',choices=['EvoDG','EvoDG-Lite'],default='EvoDG-Lite')
    p.add_argument('--weight-decay',type=float,default=.0001)
    a=p.parse_args(); run(a,[a.model],factory,forward,loss_fn,optim_factory,clip=1.)
