"""The program of a model that transformers has no class for, as a maker publishes it beside the weights: two layers, each an attention with rotated heads and a feed-forward part with a gate.

Written for tests/overgear/test_judge.py. Its numbers and the names of its weights are those of transformers' class for `llama`, so that there is a table for it, and so that the two programs can be compared."""
import torch
from torch import nn
from transformers import PreTrainedModel
from transformers.activations import ACT2FN
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_own import OwnConfig


class OwnNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rotated(x, positions, base):
    """Each head turned by the position of its token: the first half of its numbers against the second."""
    size = x.shape[-1]
    angles = positions[:, None] / base ** (torch.arange(0, size, 2, dtype=x.dtype) / size)
    first, second = x.chunk(2, dim=-1)
    return torch.cat((first * angles.cos() - second * angles.sin(), second * angles.cos() + first * angles.sin()), dim=-1)


class OwnAttention(nn.Module):
    def __init__(self, config, layer):
        super().__init__()
        self.layer = layer
        self.heads, self.shared_heads, self.size, self.base = config.num_attention_heads, config.num_key_value_heads, config.head_dim, config.rope_theta
        self.q_proj = nn.Linear(config.hidden_size, self.heads * self.size, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, self.shared_heads * self.size, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, self.shared_heads * self.size, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.heads * self.size, config.hidden_size, bias=config.attention_bias)

    def forward(self, hidden_states, positions, past):
        batch, tokens, _ = hidden_states.shape
        query, key, value = (part(hidden_states).view(batch, tokens, -1, self.size).transpose(1, 2) for part in (self.q_proj, self.k_proj, self.v_proj))
        query, key = rotated(query, positions, self.base), rotated(key, positions, self.base)
        if past is not None:
            key, value = past.update(key, value, self.layer)
        key, value = (x.repeat_interleave(self.heads // self.shared_heads, dim=1) for x in (key, value))
        scores = query @ key.transpose(2, 3) / self.size ** 0.5
        later = torch.ones(tokens, key.shape[2], dtype=torch.bool).triu(key.shape[2] - tokens + 1)
        read = scores.masked_fill(later, float("-inf")).softmax(-1) @ value
        return self.o_proj(read.transpose(1, 2).reshape(batch, tokens, -1))


class OwnFeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class OwnLayer(nn.Module):
    def __init__(self, config, layer):
        super().__init__()
        self.self_attn = OwnAttention(config, layer)
        self.mlp = OwnFeedForward(config)
        self.input_layernorm = OwnNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = OwnNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, positions, past):
        hidden_states = hidden_states + self.self_attn(self.input_layernorm(hidden_states), positions, past)
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class OwnPreTrainedModel(PreTrainedModel):
    config_class = OwnConfig
    base_model_prefix = "model"


class OwnModel(OwnPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(OwnLayer(config, layer) for layer in range(config.num_hidden_layers))
        self.norm = OwnNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_init()

    def forward(self, input_ids, past=None):
        before = past.get_seq_length() if past is not None else 0
        hidden_states = self.embed_tokens(input_ids)
        positions = torch.arange(before, before + input_ids.shape[1], dtype=hidden_states.dtype)
        for layer in self.layers:
            hidden_states = layer(hidden_states, positions, past)
        return self.norm(hidden_states)


class OwnForCausalLM(OwnPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.model = OwnModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def forward(self, input_ids, past_key_values=None, use_cache=False, **_):
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()
        return CausalLMOutputWithPast(logits=self.lm_head(self.model(input_ids, past_key_values)), past_key_values=past_key_values)
