"""Baseline trainer: independent inner validation, outer test once."""
import torch
from torch import nn
from training_utils_validation import parser,run

MODELS=['LSTM','BiLSTM','GRU','BiGRU','EEGNet','EISATC','EmT','EMOD','DTFPNet','EvoBrain']

def factory(name,a):
    if name in MODELS[:4]:
        import Model
        m=getattr(Model,name+'BinaryClassifier')(feature_dim=19,hidden_dim=64,num_layers=2,dropout=0.)
    elif name=='EEGNet':
        from Model import EEGNet
        m=EEGNet(n_channels=19,n_classes=2,sampling_rate=a.sfreq)
    elif name=='EISATC':
        from EISATC_model import EISATC
        m=EISATC(eeg_chans=19,samples=100,n_classes=2,device=a.device)
        # CrossEntropyLoss expects logits, not the original softmax output.
        m.softmax=nn.Identity()
    elif name=='EmT':
        from EmT import EmT
        m=EmT(layers_graph=[1,2],layers_transformer=4,num_adj=2,num_chan=19,num_feature=1,hidden_graph=32,K=4,num_head=16,dim_head=32,dropout=.25,num_class=2,graph2token='Linear',encoder_type='Cheby',alpha=.25)
    elif name=='EMOD':
        from new_model1 import EMODBinaryClassifier
        m=EMODBinaryClassifier(input_dim=19,seq_len=100,d_model=64,nhead=8,num_layers=2,dropout=.15,num_classes=2,sampling_rate=a.sfreq)
    elif name=='DTFPNet':
        from DTFPNet import DTFPNet
        m=DTFPNet(input_dim=19,seq_len=100,num_classes=2,in_dim=54,hidden_dim=108,out_dim=216,groups=2,kern_size=(7,5,3),kern_size_mid=(6,5,3),dropout_size=(.4,.5,.5),gru_layers=1,input_layout='BTC')
    elif name=='EvoBrain':
        from EvoBrain import EvoBrain
        m=EvoBrain(input_dim=19,seq_len=100,num_classes=2,num_windows=5,embed_dim=100,hidden_dim=64,top_k=3,num_eigenvectors=16,dropout=0.,use_fft=True,input_layout='BTC',backend=a.evobrain_backend,agg='max')
    else:raise ValueError(name)
    # Keep native Mamba initialization intact; generic Xavier overwrites dt_proj.
    if name!='EvoBrain':
        for layer in m.modules():
            if isinstance(layer,(nn.Linear,nn.Conv2d)):
                # weight_norm exposes computed weight, not a writable leaf.
                if not hasattr(layer,'weight_g'):
                    nn.init.xavier_normal_(layer.weight)
                if layer.bias is not None:nn.init.zeros_(layer.bias)
            elif isinstance(layer,(nn.LSTM,nn.GRU)):
                for key,p in layer.named_parameters():
                    if 'weight_ih' in key:nn.init.xavier_normal_(p)
                    elif 'weight_hh' in key:nn.init.orthogonal_(p)
                    elif 'bias' in key:nn.init.zeros_(p)
    return m

def forward(name,m,x):
    if name=='EEGNet':x=x.transpose(1,2).unsqueeze(1).contiguous()
    elif name=='EISATC':x=x.transpose(1,2).contiguous()
    elif name=='EmT':x=x.unsqueeze(-1)
    return m(x)

def loss_fn(m,out,y):return nn.functional.cross_entropy(out,y),{}
def optim_factory(m,a):return torch.optim.Adam(m.parameters(),lr=a.learning_rate,betas=(.9,.999),weight_decay=a.weight_decay),None

if __name__=='__main__':
    p=parser(__doc__,'results/validation_revision')
    p.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
    p.add_argument('--weight-decay',type=float,default=.001)
    p.add_argument('--evobrain-backend',choices=['native','reference'],default='native')
    a=p.parse_args(); run(a,a.models,factory,forward,loss_fn,optim_factory)
