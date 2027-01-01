"""The configuration of the program in modeling_own.py."""
from transformers import PretrainedConfig


class OwnConfig(PretrainedConfig):
    model_type = "own-program"

    def __init__(self, vocab_size=32000, hidden_size=512, intermediate_size=1536, num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=4, head_dim=48, hidden_act="silu", rms_norm_eps=1e-5, rope_theta=10000.0,
                 max_position_embeddings=8192, attention_bias=False, mlp_bias=False, tie_word_embeddings=False, **kwargs):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings
        self.attention_bias = attention_bias
        self.mlp_bias = mlp_bias
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
