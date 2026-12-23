import hashlib
import json
import os
import socket
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')


def deny_network(*args, **kwargs):
    raise RuntimeError('Offline check')


socket.create_connection = socket.socket.connect = socket.socket.connect_ex = deny_network
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM
from transformers.models.llama import modeling_llama as llama

import sys

START = time.monotonic()


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def rms64(self, hidden_states):
    assert hidden_states.dtype == self.weight.dtype == torch.float64
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    return self.weight * (hidden_states * torch.rsqrt(variance + self.variance_epsilon))


@torch.no_grad()
def rope64(self, x, position_ids):
    assert self.rope_type == 'default' and x.dtype == self.inv_freq.dtype == torch.float64
    inv_freq = self.inv_freq[None, :, None].expand(position_ids.shape[0], -1, 1)
    freqs = (inv_freq @ position_ids[:, None, :].to(x.dtype)).transpose(1, 2)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos() * self.attention_scaling, emb.sin() * self.attention_scaling


def attention64(module, query, key, value, attention_mask, scaling, dropout=0., **kwargs):
    assert query.dtype == key.dtype == value.dtype == torch.float64
    assert attention_mask is None or attention_mask.dtype == torch.float64
    key_states = llama.repeat_kv(key, module.num_key_value_groups)
    value_states = llama.repeat_kv(value, module.num_key_value_groups)
    weights = (query @ key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        weights = weights + attention_mask
    weights = F.dropout(weights.softmax(dim=-1), p=dropout, training=module.training)
    return (weights @ value_states).transpose(1, 2).contiguous(), weights


def setup64(model):
    llama.LlamaRMSNorm.forward = rms64
    llama.LlamaRotaryEmbedding.forward = rope64
    llama.eager_attention_forward = attention64
    rot = model.model.rotary_emb
    dim = model.config.head_dim
    frequency = 1. / (model.config.rope_parameters['rope_theta'] **
                      (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    rot.inv_freq = frequency
    rot.original_inv_freq = frequency.clone()


def load_verified(binding):
    for row in binding['model_files']:
        if sha(Path(binding['model_dir']).expanduser() / row['name']) != row['expected_sha256']:
            raise RuntimeError('Model digest mismatch: ' + row['name'])
    paths = [Path(binding[k]['path']).expanduser() for k in ('F0', 'spectrum')]
    for key, path in zip(('F0', 'spectrum'), paths):
        if sha(path) != binding[key]['expected_sha256']:
            raise RuntimeError('Input digest mismatch: ' + key)
    tokens = np.load(paths[0], allow_pickle=False)
    if hashlib.sha256(np.ascontiguousarray(tokens).tobytes()).hexdigest() != binding['F0']['expected_array_sha256']:
        raise RuntimeError('F0 array digest mismatch')
    with np.load(paths[1], allow_pickle=False) as spec:
        assert {'s', 'u', 'v'} <= set(spec.files)
        s, u, v = (torch.from_numpy(spec[k].copy()) for k in ('s', 'u', 'v'))
    return torch.from_numpy(tokens), s[0], u[:, 0], v[:, :, 0]


def objective(model, ids, dtype):
    logits = model(input_ids=ids, use_cache=False).logits
    if dtype == torch.float32:
        logits = logits.float()
    assert logits.dtype == dtype
    value = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
    assert value.dtype == dtype
    return value, logits.dtype


def load_model(binding, dtype):
    model = AutoModelForCausalLM.from_pretrained(
        str(Path(binding['model_dir']).expanduser()), dtype=dtype, local_files_only=True,
        attn_implementation='eager', use_safetensors=True, trust_remote_code=False).eval()
    model.requires_grad_(False)
    if dtype == torch.float64:
        setup64(model)
    assert (model.config.hidden_size, model.config.intermediate_size,
            model.config.num_hidden_layers) == (576, 1536, 30)
    assert {(p.dtype, p.device.type) for p in model.parameters()} == {(dtype, 'cpu')}
    assert {(p.dtype, p.device.type) for p in model.buffers()} == {(dtype, 'cpu')}
    return model


def setup():
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)


def capture(model, tokens, v, w):
    """Capture the exact frozen input, residual, output, and downstream context."""
    layer = model.model.layers[20]
    seen = {}
    def residual(mod, args):
        seen['residual'] = args[0]
    def dense(mod, args, y):
        h = args[0]
        phi = F.silu(mod.gate_proj(h)) * mod.up_proj(h)
        seen.update(phi=phi,h=h,y=y, p=F.linear(phi, v), b=(h @ w).unsqueeze(-1))
    def next_layer(mod, args, kwargs):
        seen['context'] = dict(kwargs)
        assert torch.equal(args[0], seen['residual'] + seen['y'])
    handles = [layer.post_attention_layernorm.register_forward_pre_hook(residual),
               layer.mlp.register_forward_hook(dense),
               model.model.layers[21].register_forward_pre_hook(next_layer, with_kwargs=True)]
    try:
        with torch.no_grad():
            loss, _ = objective(model, tokens, torch.float64)
    finally:
        for handle in handles:
            handle.remove()
    y = seen['y']
    residual = seen['residual']
    targets = tokens[:, 1:].reshape(-1)
    context = seen['context']
    assert context.get('past_key_values') is None and not context.get('use_cache', False)
    def from_output(y_out):
        h = residual + y_out
        for downstream in model.model.layers[21:]:
            h = downstream(h, **context)
        logits = model.lm_head(model.model.norm(h))
        assert logits.dtype == torch.float64
        value = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), targets)
        assert value.dtype == torch.float64
        return value
    assert all(seen[k].dtype == torch.float64 for k in ('p', 'b', 'y', 'residual'))
    return seen['phi'][0],seen['h'][0],y[0],loss.item(),from_output


out=Path(sys.argv[1]);out.mkdir(exist_ok=False,parents=True)
root=Path(__file__).resolve().parent
binding=json.loads((root/'bindings.json').read_text())
binding['model_dir']=os.environ['SMOL_MODEL']
binding['F0']['path']=os.environ['SMOL_SOURCE_TOKENS']
binding['spectrum']['path']=os.environ['SMOL_SPECTRUM']
ref=json.loads((root/'reference.json').read_text())
setup()
ids,s,u,v=load_verified(binding)
assert ids.shape==(32,256)
v=v.double()/v.double().norm()
# The physical perturbation adds m*P, so its soft router direction in this convention is -w.
w=u.double()/u.double().norm()
model=load_model(binding,torch.float64)
import core
from numpy.linalg import norm
assert __debug__
h=float(ref['C0'])
b13=-ref['D2_axis']/(3*h)
beta=(4*b13+2*ref['C2']/h)/h
def pack(X,u):return np.r_[X.reshape(-1),u]
def unpack(x):return x[:-576].reshape(576,1536),x[-576:]
V,W=v.numpy(),w.numpy()
axis=core.unit(pack(V,W))
cache=[capture(model,row[None],v,w) for row in ids]
F0=np.concatenate([t[0].numpy() for t in cache])
H=np.concatenate([t[1].numpy() for t in cache])
def downstream(Y,dY=None):
    loss=[]; gs=[]; hs=[]
    for j,(_,_,base,_,obj) in enumerate(cache):
        sl=slice(j*256,(j+1)*256)
        y=(base+torch.from_numpy(Y[sl])).detach().requires_grad_()
        l=obj(y[None])
        g=torch.autograd.grad(l,y,create_graph=dY is not None)[0]
        loss.append(l.item())
        gs.append(g.detach().numpy()/32)
        if dY is not None:
            gg=torch.autograd.grad(g,y,torch.from_numpy(dY[sl]))[0]
            hs.append(gg.detach().numpy()/32)
        del l,g,y
    return np.array(loss),np.concatenate(gs),np.concatenate(hs) if hs else None
baseline,G0,_=downstream(np.zeros_like(H))
d0=((F0@V.T)*G0).sum(1)
q=H@W
c0=-d0*q/4
np.testing.assert_allclose(baseline,[r['loss'] for r in ref['per_sequence']],atol=1e-11,rtol=0)
np.testing.assert_allclose(32*c0.reshape(32,-1).sum(1),[r['C0'] for r in ref['per_sequence']],rtol=1e-7,atol=1e-10)
R3=(d0@q**2)/(8*h**1.5)
np.testing.assert_allclose([c0.sum(),abs(R3)],[h,8.910187878493097],rtol=1e-9)
def state(x):
    X,u=unpack(x)
    p=F0@X.T
    m=.5*np.tanh((H@u)*.5)
    return p,m,.25-m*m
def objective(x):
    X,u=unpack(x)
    p,m,r=state(x)
    losses,G,_=downstream(p*m[:,None])
    gx=(G*m[:,None]).T@F0
    gu=H.T@(r*(p*G).sum(1))
    cost=.5*(np.sum(X*X)+(1-eps)*(u@u))
    return (losses-baseline).mean()/h+cost,pack(X+gx/h,(1-eps)*u+gu/h)
def longitudinal(b):
    Z,vb=unpack(b)
    dy=F0@Z.T
    db=H@vb
    _,G,K=downstream(p*m[:,None],dy*m[:,None]+p*(r*db)[:,None])
    gx=(K*m[:,None]+G*(r*db)[:,None]).T@F0
    gu=H.T@(r*((G*dy+K*p).sum(1)-2*m*db*(G*p).sum(1)))
    return pack(Z+gx/h,(1-eps)*vb+gu/h)
def trace(n,L,e,t,x):
    row=dict(n=n,energy_scaled=float(L),relative_gradient=e,projection=t,seconds=time.monotonic()-START)
    history.append(row);write(folder/'iterations.json',history)
    print(folder,n,L,e,t,flush=True)
    np.save(out/'restart_local.npy',x)
def transverse(X,u,G,tag,epsilon):
    result=[]
    for sign,C,D,A in core.blocks(F0,H,G,X,u,h,h*(1-epsilon)):
        K=core.reduce_block(C,D,h)
        l,B=np.linalg.eigh(K)
        S=D-C/h
        ss=np.linalg.eigvalsh(S)
        if epsilon:assert (ss<0).sum()==(l<0).sum()
        y=B[576:,0]
        assert l[0]<h
        Z=-(G*(A@y)[:,None]).T@F0/(h-l[0])
        err=norm(A.T@((F0@Z.T)*G).sum(1)+D@y-l[0]*y)/h
        assert err<1e-7
        np.savez_compressed(folder/(tag+str(sign)+'.npz'),C=C,D=D,spectrum=l,schur=ss)
        result.append(dict(group=sign,negative=int(sum(ss<0)) if epsilon else None,above_two=int(sum(.2*l/h>2)),min_scaled=l[0]/h,second_scaled=l[1]/h,max_scaled=l[-1]/h,log_rate=np.log1p(-.2*l[0]/h),residual=err))
    return result
folder=out
origin=transverse(np.zeros_like(V),np.zeros_like(W),G0,'zero',0.)
write(out/'origin.json',dict(h=h,R3=R3,beta=beta,origin=origin,torch=str(torch.__version__),numpy=np.__version__,python=sys.version))
assert abs(origin[0]['min_scaled'])<1e-5 and origin[0]['second_scaled']>.2
last=None
for eps in (.02,.04,.08):
    folder=out/f'e{int(100*eps):02d}'
    folder.mkdir()
    history=[]
    es=eps/(1-eps)
    amp=np.sqrt(es/beta)
    initial=axis*amp*np.sqrt(2/h) if last is None else last*np.sqrt(es/prev)
    x=core.solve(objective,initial,axis,eps,trace)
    X,u=unpack(x)
    p,m,r=state(x)
    losses,G,_=downstream(p*m[:,None])
    l,g=objective(x)
    assert l<0 and norm(g)/norm(x)<2e-9 and axis@core.unit(x)>.8
    np.savez_compressed(folder/'balanced.npz',X=X,u=u,gradient_scaled=g,losses=losses)
    row=dict(epsilon=eps,epsilon_s=es,amp_leading=amp,axis_coordinate=np.sqrt(h/2)*(axis@x),cosine=axis@core.unit(x),relative_gradient=norm(g)/norm(x),energy_scaled=l,leading_transverse=3*abs(R3)*amp/10,leading_longitudinal=-2*es/10)
    row['groups']=transverse(X,u,G,'group',eps)
    write(folder/'result.json',row)
    last,prev=x,es
    print(row,flush=True)
for eps in (.08,.04,.02):
    folder=out/f'e{int(100*eps):02d}'
    with np.load(folder/'balanced.npz') as data:x=pack(data['X'],data['u'])
    p,m,r=state(x)
    if eps==.08:
        hv=longitudinal(axis)
        test={}
        for step in (1e-4,1e-5):
            fd=(objective(x+step*axis)[1]-objective(x-step*axis)[1])/(2*step)
            test[str(step)]=float(norm(fd-hv)/norm(hv))
        write(folder/'hvp_check.json',test)
        assert min(test.values())<1e-5
    series=[]
    for t in core.lanczos(longitudinal,axis):
        series.append(t)
        write(folder/'longitudinal.json',series)
        print(eps,t,flush=True)
write(out/'finished.json',dict(seconds=time.monotonic()-START))
