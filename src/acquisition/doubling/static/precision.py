"""Float64 RMS normalization, rotary embedding and attention for the static scan."""
import torch
from torch.nn import functional as F
from transformers.models.llama import modeling_llama as llama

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


def objective(model, ids, dtype):
    logits = model(input_ids=ids, use_cache=False).logits
    if dtype == torch.float32:
        logits = logits.float()
    assert logits.dtype == dtype
    value = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
    assert value.dtype == dtype
    return value, logits.dtype
