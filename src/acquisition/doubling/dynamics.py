import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers.masking_utils import create_causal_mask

MU = .017010007119361258


class PrivateMoE(nn.Module):
    def __init__(self,dense):
        super().__init__(); self.dense=dense; dense.requires_grad_(False)
        self.M=nn.Parameter(torch.zeros_like(dense.down_proj.weight)); self.U=nn.Parameter(torch.zeros(576))
        self.register_buffer('c',torch.tensor([.5,.5,-.5,-.5]))
    def forward(self,h):
        phi=F.silu(self.dense.gate_proj(h))*self.dense.up_proj(h); y=self.dense.down_proj(phi)
        p=torch.softmax((h@self.U).unsqueeze(-1)*self.c,dim=-1)
        return y+(p*self.c).sum(-1,keepdim=True)*F.linear(phi,self.M)


def context(model,h):
    pos=torch.arange(h.shape[1])
    if h.ndim==3: pos=pos.unsqueeze(0).expand(h.shape[0],-1)
    mask=create_causal_mask(config=model.config,inputs_embeds=h,attention_mask=None,past_key_values=None,position_ids=pos)
    rot=model.model.rotary_emb(h,position_ids=pos)
    return dict(attention_mask=mask,position_embeddings=rot,position_ids=pos,use_cache=False)


def prefix_one(model,row):
    with torch.no_grad():
        h=model.model.embed_tokens(row[None]); kw=context(model,h)
        for layer in model.model.layers[:20]: h=layer(h,**kw)
    return h.detach()


def suffix(model,h,ids):
    for layer in model.model.layers[20:]: h=layer(h,**context(model,h))
    logits=model.lm_head(model.model.norm(h)).float()
    return F.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),ids[:,1:].reshape(-1))


def capture_operator(model,dense,ids):
    hs=[]; ps=[]; gs=[]
    for n,row in enumerate(ids):
        cache={}
        def hook(mod,args,y):
            h=args[0].detach(); cache['h']=h; cache['phi']=(F.silu(mod.gate_proj(h))*mod.up_proj(h)).detach()
            cache['y']=y.detach().requires_grad_(True); return cache['y']
        handle=dense.register_forward_hook(hook)
        try:
            loss=model(input_ids=row[None],labels=row[None],use_cache=False).loss
            g=torch.autograd.grad(loss,cache['y'])[0]/len(ids)
        finally: handle.remove()
        hs.append(cache['h'].reshape(-1,576)); ps.append(cache['phi'].reshape(-1,1536)); gs.append(g.detach().reshape(-1,576))
        if (n+1)%8==0: print(f'operator capture {n+1}/{len(ids)}',flush=True)
    return torch.cat(hs),torch.cat(ps),torch.cat(gs)


class FrozenCOperator:
    # Archived C = -H_UX. This sign convention is verified against the stored singular pair.
    def __init__(self,h,p,g,coef=.25): self.h=h; self.p=p; self.g=g; self.coef=coef
    def ct(self,u): return -self.coef*(self.g.T@((self.h@u).unsqueeze(-1)*self.p))
    def c(self,m): return -self.coef*(self.h.T@(self.g*F.linear(self.p,m)).sum(-1))


def assign(moe,state):
    with torch.no_grad(): moe.M.copy_(state[0]); moe.U.copy_(state[1])


def bank_gradient(model,moe,ids,hidden,state,lam):
    assign(moe,state); gm=torch.zeros_like(moe.M,dtype=torch.float64); gu=torch.zeros_like(moe.U,dtype=torch.float64); losses=[]
    for row,h in zip(ids,hidden):
        loss=suffix(model,h,row[None]); a,b=torch.autograd.grad(loss,(moe.M,moe.U)); gm+=a.detach().double(); gu+=b.detach().double(); losses.append(float(loss.detach()))
    gm/=len(ids); gu/=len(ids); gm+=MU*state[0].double(); gu+=lam*state[1].double()
    return gm,gu,float(np.mean(losses))
