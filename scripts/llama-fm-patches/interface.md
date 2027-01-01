# fm-composed: the interface

State: **second version, after the code** (2026-12-22). It describes what the patch `0001-models-one-general-graph-steered-by-keys.patch` does; every statement was run. The lists of section 2 are made by a program from the converter's own list, and `options.json` beside this
file says the same for programs, with the measurements.

What changed against the first version, the most important first:

1. **Four options are new and required**, so a table written before is refused: `f16_guard_matrices` (always), `f16_guard_experts` and `n_expert_groups` (with experts; `false` and `1` are the plain values), `n_expert_groups_used` (with more than one group). Groups of experts are now in reach.
2. **The rope options exist under other conditions** than written: `rope_size` always; `rope_kind`, `rope_scaling`, `rope_attention_factor`, `rope_factors` when some layer has a rope; `rope_base` only when a layer **without** a window has a rope; `rope_base_window` only when a layer **with** a window has one;
   `rope_scaling_layers` only when both kinds of layers have a rope and there is something to scale. `attention_gate_place` exists also when the file's own block is the gate.
3. **`rope_factors`** is `false`, `{"llama3": "rope_parameters"}`, `{"yarn": "rope_parameters"}` or `{"list": "<expression>"}`. `true` is refused: it does not say which numbers.
4. **`vocabulary`** may be an object: `{"kind": "sentencepiece", "add_space_prefix": true}` (required for sentencepiece), `{"kind": "gpt2", "pre": "<name>"}` for a tokenizer whose rules for cutting a text nobody recognised yet (section 6).
5. **A file with a block of its own**: other names of functions and macros, two helpers for its tensors, `own_keys` in the table for its numbers, and another example, which was built and proved (section 5).
6. **Points**: `inp_embd` is the embedding after its scale, `inp_normed` after its norm; there is no `inp_scaled`. More steps have names (section 4). `ffn_moe_topk` holds whole numbers.
7. **`split`** can take every n-th number (`every`), its parts can have steps of their own; `{any}` in `from` for lines that drop; all reasons of a refusal come at once.
8. Two values that exclude each other: the list is in section 1. An option that has no effect is refused when it is a constant and ignored when it is an expression.
9. Where the configuration comes from is written down (section 6); the old keys `rope_theta`, `rope_scaling`, `partial_rotary_factor` arrive as `rope_parameters`.
10. A state can be saved and loaded, two texts can run at once and positions can be moved, also with YaRN.

One general model file for llama.cpp (tag b13448). `general.architecture = fm-composed`; the graph is steered by keys of the GGUF; the converter is steered by a table in JSON. No C++ for a new combination of known blocks; one function in a file of its own for one unknown block.

Files of the patch: `src/models/fm-composed.h`, `src/models/fm-composed.cpp`, `src/models/fm-archs.def` (one line for each architecture of ours), `conversion/fm_composed.py`, `convert_hf_to_gguf.py` (one option), a fixture in `tests/test-llama-archs.cpp`, and the registration.

## 1. The rules that hold for every key

- **Every key is required.** A key that is missing, has an unknown value or the wrong type stops the load: `key 'fm-composed.compose.norm' is missing: every key is required, "nothing" is written as a value too`; `key 'fm-composed.compose.norm' is 'rmsnorm', it must be one of: rms, rms_no_weight, layer, layer_bias, layer_no_weight`.
  There is no silent default anywhere: "nothing" is a value (`none`, `false`, `0`, `0.0`, `1.0`).
- **A key with a condition** ("exists when" in the lists) is required when the condition holds, and stops the load when it does not hold.
- **A key or a tensor that nobody reads stops the load**: every key of the file that begins with `fm-composed.` must be known, every tensor must be asked for by a key.
- The prefix is the architecture's name: a file of its own (`fm-<name>`) has the same keys as `fm-<name>.compose.norm` and so on.
- In the lists: `u32`, `f32`, `bool`, `str`; "list" = one value for each layer. The table may always give one value for all layers. "Option" is the name in the converter's table, "key" is what stands in the GGUF. The converter writes the keys; nobody writes them by hand.
- **Two values that exclude each other** stop the load, with the name of the key:
  `ffn_norm_place = shared` without `parallel = true` or without a norm before the attention; `embedding_norm = weight` with a norm that has no weight; `attention_gate = head` after the output projection; a limit (`ffn_clamp`, `expert_clamp`) without `silu` and a gate; `swiglu_oai` without a gate; for experts:
  `gelu`, and `relu2` with a gate; `rope_factors` with more than one `rope_size`; `residual = depth` with `parallel`; `attention_scale_layers = no_rope` when every layer has a rope; a length or strength of 0 for the scale by position; `router_scale = 0`; a window without a layer that has it; groups that leave
  fewer experts open than a token uses.

## 2. Every option

The last column is measured (`options.json` has every trial): one value of a right table was made wrong, and this is where it showed. *converter*: the table is refused, because tensors or shapes do not fit; *loader*: the engine refuses the file; a name: the first compared point whose numbers were wrong.
**not always seen**: some wrong values change no number; `options.json`, `not_seen`, says when and what would show them.

### Sizes

| option | key | type | what it is, and its values | a wrong value shows first at |
|---|---|---|---|---|
| `own_blocks` | `compose.own_blocks` | str, list of any length | the blocks that a file of its own (fm-<name>) replaces; [] for fm-composed. names: embedding, norm, attention, query, attention_gate, ffn, experts, shared_experts, residual, head | converter |
| `n_layer` | `block_count` | u32 | layers. a number | converter |
| `n_ctx` | `context_length` | u32 | the longest text the model was made for. a number; it changes no result, programs offer it as the largest context | **not always seen** |
| `n_embd` | `embedding_length` | u32 | width of the stream. a number | converter |
| `n_head` | `attention.head_count` | u32 or list | heads of the query. a number, or one for each layer | converter; `Qcur` |
| `n_head_kv` | `attention.head_count_kv` | u32 or list | heads of key and value; equal to n_head when there are no groups. a number, or one for each layer | converter |
| `head_size` | `compose.head_size` | u32, list | numbers in one head. a number, or one for each layer | converter; `Qcur` |
| `n_ff` | `feed_forward_length` | u32 or list | inner width of the dense feed-forward part. a number, or one for each layer; 0 when all layers have experts | converter |

### Norms of the stream

| option | key | type | what it is, and its values | a wrong value shows first at |
|---|---|---|---|---|
| `norm` | `compose.norm` | str | the kind of all norms on the stream. `rms`: RMS norm with a weight; `rms_no_weight`: RMS norm without; `layer`: LayerNorm with a weight, no bias; `layer_bias`: LayerNorm with weight and bias; `layer_no_weight`: LayerNorm without either | converter; `attn_norm` |
| `norm_eps` | `attention.layer_norm_rms_epsilon`, or `attention.layer_norm_epsilon` with `layer*` | f32 | epsilon of every norm, also of query and key and behind the experts. a number | `attn_norm` |
| `attention_norm_place` | `compose.attention_norm_place` | str | where the norm of the attention stands. `before`: on its input; `after`: on its output, before the sum; `both`: one on each side | converter; `Qcur` |
| `ffn_norm_place` | `compose.ffn_norm_place` | str | where the norm of the feed-forward part stands. `before`: on its input; `after`: on its output, before the sum; `both`: one on each side; `shared`: it reads the normed input of the attention (needs parallel and a norm before the attention) | converter; `ffn_out` |
| `parallel` | `use_parallel_residual` | bool | order of the two parts of a layer. `false`: attention, sum, feed-forward part, sum; `true`: both read the input of the layer, and are added together | loader; `ffn_norm`, `ffn_out` |
| `embedding_norm` | `compose.embedding_norm` | str | a norm on the embedding before the first layer. `none`: none; `weight`: a norm of the kind of `norm`; `no_weight`: one of that kind without weight and bias | converter; `attn_norm` |

### Query, key, value

| option | key | type | what it is, and its values | a wrong value shows first at |
|---|---|---|---|---|
| `qk_norm` | `compose.qk_norm` | str | norm of query and key, of the kind of `norm`, never with a bias. `none`: none; `head`: over the numbers of one head; `width`: over the whole projection, before it is cut into heads | converter; `Qcur_rope` |
| `q_norm_weight` | `compose.q_norm_weight` | bool | whether the query's norm has a weight. Exists when `qk_norm != 'none'` | converter |
| `k_norm_weight` | `compose.k_norm_weight` | bool | whether the key's norm has a weight. Exists when `qk_norm != 'none'` | converter |
| `q_bias` | `compose.q_bias` | bool | bias of the query's projection | converter |
| `k_bias` | `compose.k_bias` | bool | bias of the key's projection | converter |
| `v_bias` | `compose.v_bias` | bool | bias of the value's projection | converter |
| `o_bias` | `compose.o_bias` | bool | bias of the attention's output projection | converter |

### Window and rope

| option | key | type | what it is, and its values | a wrong value shows first at |
|---|---|---|---|---|
| `window` | `attention.sliding_window` | u32 | tokens that a layer with a window sees. 0: no layer has one; n: a token sees itself and the n - 1 before it | `attn_out`, `Qcur_rope` |
| `window_layers` | `attention.sliding_window_pattern` | bool, list | the layers with the window. true or false for each layer, at least one true. Exists when `window > 0` | converter; `Qcur_rope` |
| `rope_size` | `compose.rope_size` | u32, list | numbers of each head that turn with the position. even, at most head_size; 0: this layer has no rope; one number, or one for each layer | `Qcur_rope`, `attn_out` |
| `rope_kind` | `compose.rope_kind` | str | which numbers of a head turn together. `halves`: number i with number i + rope_size / 2 (rotate_half in transformers); `pairs`: number 2i with 2i + 1 (complex numbers, or [..., ::2]); also a model of halves whose q and k the table permutes. Exists when `any(rope_size)` | `Qcur_rope` |
| `rope_base` | `rope.freq_base` | f32 | base of the rope in the layers without a window. a number. Exists when `rope_outside_window` | `Qcur_rope` |
| `rope_base_window` | `rope.freq_base_swa` | f32 | base of the rope in the layers with a window. a number. Exists when `rope_inside_window` | `Qcur_rope` |
| `rope_scaling` | `rope.scaling.type` | str | what is done to the positions for long texts. `none`: nothing, or the tensor of rope_factors; `linear`: positions divided by the factor; `yarn`: YaRN, with its two limits rounded to whole numbers (truncate true). Exists when `any(rope_size)` | converter; `Qcur_rope` |
| `rope_scaling_factor` | `rope.scaling.factor` | f32 | the factor of linear and YaRN. above 0. Exists when `any(rope_size) and rope_scaling != 'none'` | `Qcur_rope` |
| `rope_scaling_context` | `rope.scaling.original_context_length` | u32 | YaRN: the context before the scaling. a number. Exists when `any(rope_size) and rope_scaling == 'yarn'` | `Qcur_rope`. **not always seen** |
| `rope_yarn_beta_fast` | `rope.scaling.yarn_beta_fast` | f32 | YaRN: the upper limit. a number. Exists when `any(rope_size) and rope_scaling == 'yarn'` | `Qcur_rope`. **not always seen** |
| `rope_yarn_beta_slow` | `rope.scaling.yarn_beta_slow` | f32 | YaRN: the lower limit. a number. Exists when `any(rope_size) and rope_scaling == 'yarn'` | `Qcur_rope`. **not always seen** |
| `rope_yarn_ext_factor` | `rope.scaling.yarn_ext_factor` | f32 | YaRN: how much of it is mixed in. 1.0 in every known model. Exists when `any(rope_size) and rope_scaling == 'yarn'` | `Qcur_rope` |
| `rope_attention_factor` | `rope.scaling.attn_factor` | f32 | a further factor on cos and sin. 1.0: nothing more; with YaRN the engine has already applied 0.1 x ln(factor) + 1. Exists when `any(rope_size)` | `Qcur_rope` |
| `rope_factors` | `compose.rope_factors` | bool | numbers that divide the frequencies, one for each pair that turns; the converter makes the tensor rope_freqs.weight. `false`: none; `{"llama3": "rope_parameters"}`: by the rule of llama3, from that part of the configuration; `{"yarn": "rope_parameters"}`: YaRN without rounding (truncate false); rope_scaling is then none and rope_attention_factor 0.1 x ln(factor) + 1; `{"list": "<expression>"}`: the numbers themselves. Exists when `any(rope_size)` | `Qcur_rope` |
| `rope_scaling_layers` | `compose.rope_scaling_layers` | str | which layers the scaling, the factors and the factor on cos and sin are for. `full`: the layers without a window; `all`: all layers. Exists when `rope_outside_window and rope_inside_window and (rope_scaling != 'none' or rope_factors or rope_attention_factor != 1.0)` | `Qcur_rope` |

### Attention

| option | key | type | what it is, and its values | a wrong value shows first at |
|---|---|---|---|---|
| `attention_scale` | `attention.scale` | f32 | what the scores are multiplied by before the softmax. 0.0: 1 / sqrt(head_size); another number: that number | `attn_out` |
| `attention_scale_position` | `compose.attention_scale_position` | str | a further scale of the query that depends on the position p, with length n, strength s and offset o. `none`: none; `log`: 1 + s x ln(1 + floor((p + o) / n)); `power`: (1 + (p + o) / n) ^ s | `attn_out`, `Qcur_scaled` |
| `attention_scale_layers` | `compose.attention_scale_layers` | str | the layers of that scale. `all`: all; `no_rope`: those without a rope. Exists when `attention_scale_position != 'none'` | `attn_out` |
| `attention_scale_length` | `attention.temperature_length` | u32 | n of that scale. above 0. Exists when `attention_scale_position != 'none'` | `Qcur_scaled` |
| `attention_scale_strength` | `attention.temperature_scale` | f32 | s of that scale. not 0. Exists when `attention_scale_position != 'none'` | `Qcur_scaled` |
| `attention_scale_offset` | `compose.attention_scale_offset` | f32 | o of that scale. 0.0 or 1.0: whether the positions count from 0 or from 1. Exists when `attention_scale_position != 'none'` | `Qcur_scaled` |
| `attention_soft_cap` | `attn_logit_softcapping` | f32 | a soft limit of the scores before the softmax. 0.0: none; c: c x tanh(score / c) | `attn_out` |
| `attention_gate` | `compose.attention_gate` | str | a gate on the attention's output: sigmoid of a projection. `none`: none; `head`: one number for each head; `number`: one for each number | converter |
| `attention_gate_place` | `compose.attention_gate_place` | str | where the gate stands. `before_output`: on the heads, before the output projection; `after_output`: on the width of the stream, after it (only with number). Exists when `attention_gate != 'none' or 'attention_gate' in own_blocks` | converter and loader; `attn_out` |
| `attention_gate_input` | `compose.attention_gate_input` | str | what the gate reads. `normed`: what query, key and value read; `stream`: the input of the layer before the norm. Exists when `attention_gate != 'none'` | `attn_out`, `attn_gated` |
| `attention_gate_bias` | `compose.attention_gate_bias` | bool | bias of the gate's projection, one for each of its rows. Exists when `attention_gate != 'none'` | converter |
| `attention_sinks` | `compose.attention_sinks` | bool | one learned score for each head that takes part in the softmax and adds nothing | converter |

### Feed-forward

| option | key | type | what it is, and its values | a wrong value shows first at |
|---|---|---|---|---|
| `ffn_activation` | `hidden_activation` | str | the activation of every feed-forward part. `silu`: x sigmoid(x), also called swish; `gelu`: the exact one; `gelu_pytorch_tanh`: with tanh; also called gelu_new and gelu_fast; `relu`; `relu2`: relu squared; with experts only without a gate; `swiglu_oai`: a gated unit with limits: gate at most 7, up within 7, 1.702 inside the sigmoid | loader; `ffn_out`, `ffn_moe_out` |
| `ffn_gate` | `compose.ffn_gate` | bool | the form of every feed-forward part. `true`: down(act(gate(x)) x up(x)); `false`: down(act(up(x))) | converter |
| `ffn_bias` | `compose.ffn_bias` | bool | bias of the matrices of the dense part and of the shared experts | converter |
| `ffn_clamp` | `swiglu_clamp_shexp` | f32 or list | a limit inside the dense part and the shared experts. 0.0: none; c: up within +-c and the activated gate at most c (silu with a gate); one number, or one for each layer | `ffn_out`. **not always seen** |
| `f16_guard_matrices` | `compose.f16_guard_matrices` | bool | arithmetic of the card: the last matrix of the attention and of the dense parts adds up in more than 16 bits | **not always seen** |

### Experts

| option | key | type | what it is, and its values | a wrong value shows first at |
|---|---|---|---|---|
| `expert_layers` | `compose.expert_layers` | bool, list | the layers with experts. true or false for each layer, or one for all | converter |
| `n_expert` | `expert_count` | u32 | experts of one layer. 0 when no layer has them | converter |
| `n_expert_used` | `expert_used_count` | u32 or list | experts chosen for a token. a number, or one for each layer. Exists when `any(expert_layers)` | `ffn_moe_out` |
| `n_expert_groups` | `expert_group_count` | u32 | groups of experts, of which only some are open to a token: those with the largest sum of their two best scores. 1: no groups. Exists when `any(expert_layers)` | `ffn_moe_topk` |
| `n_expert_groups_used` | `expert_group_used_count` | u32 | groups open to a token. from 1 to n_expert_groups - 1. Exists when `any(expert_layers) and n_expert_groups > 1` | loader; `ffn_moe_topk` |
| `n_ff_expert` | `expert_feed_forward_length` | u32 or list | inner width of one expert. a number, or one for each layer. Exists when `any(expert_layers)` | converter |
| `expert_clamp` | `swiglu_clamp_exp` | f32 or list | the limit of ffn_clamp inside the experts. 0.0: none; one number, or one for each layer. Exists when `any(expert_layers)` | `ffn_latent_out`, `ffn_moe_out`. **not always seen** |
| `router` | `expert_gating_func` | str | what makes weights of the router's scores. `softmax`: softmax over all experts; `sigmoid`: sigmoid of each score; `softmax_chosen`: the choice by the scores, then softmax over the chosen ones; `sqrtsoftplus`: square root of softplus. Exists when `any(expert_layers)` | `ffn_moe_probs` |
| `router_bias` | `compose.router_bias` | str | a bias of the router. `none`: none; `scores`: an ordinary bias: it counts for the choice and for the weights; `choice_probs`: added to the probabilities, for the choice only; `choice_logits`: added to the scores, for the choice only. Exists when `any(expert_layers)` | converter; `ffn_moe_topk`, `ffn_moe_probs` |
| `router_norm` | `expert_weights_norm` | bool | the chosen weights are divided by their sum. Exists when `any(expert_layers)` | `ffn_moe_out`, `ffn_moe_weights_scaled`, `ffn_moe_weights_norm`. **not always seen** |
| `router_scale` | `expert_weights_scale` | f32 | the chosen weights times this. 1.0: nothing; not 0. Exists when `any(expert_layers)` | `ffn_moe_out` |
| `expert_bias` | `compose.expert_bias` | bool | bias of the experts' matrices. Exists when `any(expert_layers)` | converter |
| `expert_output_norm` | `compose.expert_output_norm` | bool | an RMS norm on the output of each expert, with a weight for each expert, before the weighted sum. Exists when `any(expert_layers)` | converter |
| `f16_guard_experts` | `compose.f16_guard_experts` | bool | arithmetic of the card: the last matrix of the experts adds up in more than 16 bits. Exists when `any(expert_layers)` | **not always seen** |
| `expert_latent_size` | `expert_latent_length` | u32 | experts in a smaller space: down to this many numbers, the experts, up again. 0: none. Exists when `any(expert_layers)` | converter |
| `router_input` | `compose.router_input` | str | what the router reads when the experts work in a smaller space. `full`: the stream; `latent`: the small space. Exists when `any(expert_layers) and expert_latent_size > 0` | converter |
| `n_expert_shared` | `expert_shared_count` | u32 | experts that every token goes through. 0: none; only 0 or not 0 counts in the graph. Exists when `any(expert_layers)` | converter. **not always seen** |
| `n_ff_shared` | `expert_shared_feed_forward_length` | u32 | inner width of the shared experts together. a number. Exists when `any(expert_layers) and n_expert_shared > 0` | converter |
| `shared_gate` | `compose.shared_expert_gate` | bool | the output of the shared experts times sigmoid of one learned score. Exists when `any(expert_layers) and n_expert_shared > 0` | converter |
| `shared_output_norm` | `compose.shared_expert_output_norm` | bool | an RMS norm with a weight on their output. Exists when `any(expert_layers) and n_expert_shared > 0` | converter |

### Stream and output

| option | key | type | what it is, and its values | a wrong value shows first at |
|---|---|---|---|---|
| `embedding_scale` | `embedding_scale` | f32 | the embedding times this. 1.0: nothing | `inp_embd` |
| `residual` | `compose.residual` | str | how a part is added to the stream. `plain`: x + part; `scaled`: x + s x part; `depth`: part / sqrt(i) + x x sqrt((i - 1) / i), i counting the parts from 2 (not with parallel) | loader; `ffn_inp`, `l_out` |
| `residual_scale` | `residual_scale` | f32 | s of scaled. a number. Exists when `residual == 'scaled'` | `l_out` |
| `logit_scale` | `logit_scale` | f32 | the logits times this. 1.0: nothing | `result_output` |
| `logit_soft_cap` | `final_logit_softcapping` | f32 | a soft limit of the logits. 0.0: none; c: c x tanh(logit / c) | `result_output` |
| `output` | `compose.output` | str | the output matrix. `separate`: a tensor of its own (output); `tied`: the matrix of the embedding | converter |
| `output_bias` | `compose.output_bias` | bool | bias of the output matrix | converter |
Notes to the lists:

- **`rope_kind` and `permute`.** A model of `halves` may be written as `pairs` when the table permutes q and k (the step `"permute"`), as Llama's files are. Both give the same numbers; without `permute` the kind must be the maker's.
- **`rope_attention_factor` with YaRN.** The engine applies 0.1 x ln(factor) + 1 by itself. When the maker's configuration names its own `attention_factor`, the option is that number divided by this one.
- **The scale by position**: `log` is 1 + s x ln(1 + floor((p + o) / n)); `power` is (1 + (p + o) / n) ^ s; p counts from 0.
- **One kind of norm, one epsilon, one activation** for the whole model; the norms behind experts are always RMS, with the same epsilon.
- **Groups of experts**: a group counts as much as the sum of its two best scores (with the bias of the choice); experts of the closed groups cannot be chosen.
- **`f16_guard_*`** change no number on processors. On the card they make the last matrices add up in more than 16 bits. Set them when the card gives numbers that are not finite.

## 3. Tensor names

The ordinary ones of llama.cpp; the quantization rules and the placement of the experts go by name. Shapes as the converter prints them, rows first.

| tensor | exists when | shape |
|---|---|---|
| `token_embd.weight` | always | n_vocab x n_embd |
| `token_embd_norm.weight` | `embedding_norm = weight` | n_embd |
| `output_norm.weight` | the norm has a weight | n_embd |
| `output.weight` | `output = separate` | n_vocab x n_embd |
| `output.bias` | `output_bias` | n_vocab |
| `rope_freqs.weight` | `rope_factors` (the converter makes it) | rope_size / 2 |
| `blk.N.attn_norm.weight`, `blk.N.post_attention_norm.weight` | by `attention_norm_place`: before, after | n_embd |
| `blk.N.ffn_norm.weight`, `blk.N.post_ffw_norm.weight` | by `ffn_norm_place`: before, after | n_embd |
| `blk.N.attn_q.weight` | always | (n_head x head_size) x n_embd |
| `blk.N.attn_k.weight`, `blk.N.attn_v.weight` | always | (n_head_kv x head_size) x n_embd |
| `blk.N.attn_output.weight` | always | n_embd x (n_head x head_size) |
| `blk.N.attn_q.bias`, `attn_k.bias`, `attn_v.bias`, `attn_output.bias` | `q_bias`, `k_bias`, `v_bias`, `o_bias` | the rows of the matrix |
| `blk.N.attn_q_norm.weight`, `blk.N.attn_k_norm.weight` | `q_norm_weight`, `k_norm_weight` | head_size; with `width`: n_head (or n_head_kv) x head_size |
| `blk.N.attn_gate.weight` | `attention_gate` | `head`: n_head x n_embd; `number`: (n_head x head_size) x n_embd, after the output n_embd x n_embd |
| `blk.N.attn_gate.bias` | `attention_gate_bias` | the rows of the matrix |
| `blk.N.attn_sinks.weight` | `attention_sinks` | n_head |
| `blk.N.ffn_gate.weight`, `ffn_up.weight`, `ffn_down.weight` | layer without experts (`ffn_gate` only with the option) | n_ff x n_embd, down: n_embd x n_ff |
| `blk.N.ffn_gate_inp.weight` | layer with experts | n_expert x n_embd; `router_input = latent`: n_expert x expert_latent_size |
| `blk.N.ffn_gate_inp.bias` | `router_bias = scores` | n_expert |
| `blk.N.exp_probs_b.bias` | `router_bias = choice_probs` or `choice_logits` | n_expert |
| `blk.N.ffn_gate_exps.weight`, `ffn_up_exps.weight`, `ffn_down_exps.weight` | layer with experts | n_expert x n_ff_expert x n_embd, down: n_expert x n_embd x n_ff_expert; with a smaller space expert_latent_size for n_embd |
| `blk.N.ffn_post_exp_norm.weight` | `expert_output_norm` | n_expert x n_embd (or expert_latent_size) |
| `blk.N.ffn_latent_down.weight`, `blk.N.ffn_latent_up.weight` | `expert_latent_size` above 0 | expert_latent_size x n_embd, n_embd x expert_latent_size |
| `blk.N.ffn_gate_shexp.weight`, `ffn_up_shexp.weight`, `ffn_down_shexp.weight` | `n_expert_shared` above 0 | n_ff_shared x n_embd, down: n_embd x n_ff_shared |
| `blk.N.ffn_gate_inp_shexp.weight` | `shared_gate` | 1 x n_embd |
| `blk.N.ffn_post_shexp_norm.weight` | `shared_output_norm` | n_embd |
| `blk.N.fm_own.<name>`, `blk.N.fm_own_mat.<name>` | a block of the file's own (section 5) | what its code says |

A norm also has a `.bias` with `norm = layer_bias` (the norms of the stream, not those of query and key). The matrices of the feed-forward parts have a `.bias` with `ffn_bias` (dense and shared) and `expert_bias`: one number for each row; experts: n_expert x rows.
The loader also accepts `blk.N.attn_qkv` and `blk.N.ffn_gate_up_exps` (matrices in one), which this converter does not write.

## 4. The compared points

Every step that a graph has carries its name; `name-N` in layer N. A step that the options leave out makes no node (a node that does nothing would part the sequences that the card fuses), so its point does not exist and the one in the third column stands for it.

| point | what it is | when the step is left out |
|---|---|---|
| `inp_embd` | the embedding, after `embedding_scale` | |
| `inp_normed` | after the embedding's norm | `inp_embd` |
| `attn_norm` | input of the attention | `l_out` of the layer before (layer 0: the last `inp_*`) |
| `Qcur`, `Kcur`, `Vcur` | the projections with their bias | |
| `Qcur_normed`, `Kcur_normed` | after the norm of query and key | `Qcur`, `Kcur` |
| `Qcur_rope`, `Kcur_rope` | after the rope | the one before |
| `Qcur_scaled` | the query after the scale by position | the one before |
| `attn_gate_proj`, `attn_gate_sig`, `attn_gated` | the gate's scores, after the sigmoid, the attention's output with the gate on it | |
| `attn_out` | output of the attention, after gate and output projection | |
| `attn_post_norm` | after the norm that follows | `attn_out` |
| `ffn_inp` | the stream after the attention's sum | with `parallel`: the layer's input |
| `ffn_norm` | input of the feed-forward part | `ffn_inp`; with `shared`: `attn_norm` |
| `ffn_moe_logits` | the router's scores | |
| `ffn_moe_logits_biased` | with an ordinary bias (`router_bias = scores`) | `ffn_moe_logits` |
| `ffn_moe_probs` | after the router's function. With `softmax_chosen` the function comes after the choice: then this is the last name of the scores themselves, with their bias, and `ffn_moe_logits_biased` (or, without a bias, `ffn_moe_logits`) does not appear | |
| `ffn_moe_probs_biased`, `ffn_moe_group_topk` | what the choice is made from, with `choice_probs` or `choice_logits`; the numbers of the open groups | `ffn_moe_probs`; no groups |
| `ffn_latent_down` | what the experts read in the smaller space | `ffn_norm` |
| `ffn_moe_topk` | the numbers of the chosen experts, the best first; whole numbers | |
| `ffn_moe_weights`, `ffn_moe_weights_norm`, `ffn_moe_weights_scaled` | their weights; after `router_norm`; after `router_scale` | the one before |
| `ffn_latent_out` | the experts' sum in the smaller space | `ffn_moe_out` |
| `ffn_moe_out` | the experts' weighted sum | |
| `ffn_shexp_gate` | the gate of the shared experts, after the sigmoid | |
| `ffn_shexp` | output of the shared experts, after norm and gate | |
| `ffn_out` | output of the feed-forward part (with shared experts: the sum) | in a layer with experts and no shared ones: `ffn_moe_out` |
| `ffn_post_norm` | after the norm that follows | `ffn_out` |
| `l_out` | the stream after the layer | |
| `result_norm` | after the last norm | |
| `result_output` | the logits | |

- When a name occurs twice in a layer (`Qcur` before and after its bias), the last one counts.
- The steps inside upstream's shared builders have names too: `kq`, `kq_soft_max`, `kqv_out` (attention), `ffn_up`, `ffn_gate`, `ffn_moe_up`, `ffn_moe_gate`, `ffn_moe_down` and more. They help to look closer once the point above is known.
- With `permute` in the table the numbers of `Qcur` and `Kcur` stand in another order than the maker's; compare them sorted.
- The last layer keeps only the rows whose logits were asked for: ask for all positions (`logits` of the batch true for each token) and nothing is cut.
- The upper points have many causes, the lower ones few: `options.json`, `by_point`, gives for each point the options whose wrong value showed there first, the most frequent first. That is the order in which a program tries.

## 5. A file of its own: one block replaced

1. `src/models/fm-<name>.cpp` with the class (below).
2. **One line** in `src/models/fm-archs.def`: `FM_ARCH(FM_<NAME>, "fm-<name>", llama_model_fm_<name>)`. Enumerator, name, creation, rope and the rest of the registration come from it. Then run CMake again once, because it lists the files of `src/models` itself.
3. The table says `"architecture": "fm-<name>"`, `"own_blocks": ["<block>", ...]`, the lines for the block's tensors (`"to": "blk.{bid}.fm_own.<tensor>"`, or `fm_own_mat` for a matrix), and `own_keys` for its numbers. The converter needs no change.

The class inherits everything and replaces the functions of its blocks. `own_blocks()` must name the same blocks as the table: the loader of `fm-composed` refuses a file with own blocks, the loader of `fm-<name>` refuses one that names others. When `ffn`, `experts` or `shared_experts` is replaced, the
ordinary tensors of that part are not asked for; for the other blocks they are still what the options say (for a gate of the file's own: `attention_gate = none`, and `attention_gate_place` says where it stands).

```cpp
struct llama_model_fm_composed : public llama_model_base {
    fm_options fm;                                              // what the keys say
    virtual std::set<std::string> own_blocks() const;           // the names of the replaced blocks
    virtual void load_own_hparams(fm_keys & keys);              // keys.num("own.<name>"), .real, .flag, .text; .nums, .reals, .flags for one value per layer; .stop(name, why) refuses
    virtual void load_own_tensors();                            // calls own_tensor() for each layer
    void own_tensor(const std::string & name, int il, const std::initializer_list<int64_t> & ne, bool matrix = false); // ne: columns first, as ggml counts
    ggml_tensor * own(const std::string & name, int il) const;  // for the graph
    struct graph;
};
struct llama_model_fm_composed::graph : public llm_graph_context {
    // cur: what the block reads; stream: the layer's input before the norm; il: the layer. In a block of the graph: fmodel (the model), fm (its options), hparams, ctx0, n_tokens
    virtual ggml_tensor * block_embedding     ();
    virtual ggml_tensor * block_norm          (ggml_tensor * cur, ggml_tensor * weight, ggml_tensor * bias, int il);
    virtual ggml_tensor * block_attention     (ggml_tensor * cur, ggml_tensor * stream, int il);
    virtual ggml_tensor * block_query         (ggml_tensor * q, int il);                                              // the scales of the query, after norm and rope
    virtual ggml_tensor * block_attention_gate(ggml_tensor * out, ggml_tensor * cur, ggml_tensor * stream, int il);   // out: the heads side by side, or the output of wo
    virtual ggml_tensor * block_ffn           (ggml_tensor * cur, int il);                                            // the dense part
    virtual ggml_tensor * block_experts       (ggml_tensor * cur, int il);                                            // without the shared ones
    virtual ggml_tensor * block_shared_experts(ggml_tensor * cur, int il);
    virtual ggml_tensor * block_residual      (ggml_tensor * stream, ggml_tensor * part, int il, bool ffn);           // ffn: the sum behind the feed-forward part
    virtual ggml_tensor * block_head          (ggml_tensor * cur);                                                    // normed stream -> logits
};
```

A whole file, built and proved as it stands: a learned number for each head scales the query.

```cpp
#include "fm-composed.h"

// a learned number for each head scales its query
struct llama_model_fm_heads : public llama_model_fm_composed {
    using llama_model_fm_composed::llama_model_fm_composed;

    std::set<std::string> own_blocks() const override { return { "query" }; }

    void load_own_tensors() override {
        for (int il = 0; il < (int) hparams.n_layer(); ++il) {
            own_tensor("head_scale", il, { hparams.n_head(il) });
        }
    }

    struct graph : public llama_model_fm_composed::graph {
        using llama_model_fm_composed::graph::graph;

        ggml_tensor * block_query(ggml_tensor * q, int il) override { // q: head size x heads x tokens
            q = ggml_mul(ctx0, q, ggml_reshape_3d(ctx0, fmodel.own("head_scale", il), 1, hparams.n_head(il), 1));
            cb(q, "Qcur_heads", il);
            return llama_model_fm_composed::graph::block_query(q, il); // and the scales that the keys ask for
        }
    };
    FM_GRAPH(graph)
};

FM_CREATE(llama_model_fm_heads)
```

Its table is an ordinary one with `"architecture": "fm-heads"`, `"own_blocks": ["query"]` and the line `{"from": "model.layers.{bid}.self_attn.head_scale", "to": "blk.{bid}.fm_own.head_scale"}`.

- `own_tensor(name, il, ne)` is for numbers that multiply or are added one by one, `own_tensor(name, il, ne, true)` for a matrix (use it with `build_lora_mm(matrix, cur)`): the engine chooses the place of a tensor by the operation that uses it.
- A block names its steps with `cb(cur, "...", il)`, so that the judge can find them; the points of section 4 are named by the general file.
- `llama_model_fm_composed::graph::block_...(...)` calls the ordinary block, before or after the new step.
- A number of the configuration comes through `own_keys` (section 6) and `keys.real("own.<name>")`.

## 6. The table of the converter

`python convert_hf_to_gguf.py MODEL_DIR --fm-table TABLE.json --outfile OUT.gguf --outtype f32` (or a file `fm-table.json` in the model's folder). A whole example, for a model with experts:

```json
{
  "format": 1, "architecture": "fm-composed", "class": "Qwen3MoeForCausalLM", "vocabulary": "gpt2",
  "options": {
    "own_blocks": [],
    "n_layer": {"expr": "num_hidden_layers"},
    "n_ctx": {"expr": "max_position_embeddings"},
    "n_embd": {"expr": "hidden_size"},
    "n_head": {"expr": "num_attention_heads"},
    "n_head_kv": {"expr": "num_key_value_heads"},
    "head_size": {"expr": "hidden_size // num_attention_heads"},
    "n_ff": {"expr": "intermediate_size"},
    "norm": "rms",
    "norm_eps": {"expr": "rms_norm_eps"},
    "attention_norm_place": "before",
    "ffn_norm_place": "before",
    "parallel": false,
    "embedding_norm": "none",
    "qk_norm": "head",
    "q_bias": {"expr": "attention_bias"},
    "k_bias": {"expr": "attention_bias"},
    "v_bias": {"expr": "attention_bias"},
    "o_bias": {"expr": "attention_bias"},
    "window": 0,
    "rope_size": {"expr": "head_size"},
    "rope_kind": "halves",
    "rope_base": {"expr": "rope_parameters['rope_theta']"},
    "rope_scaling": {"expr": "{'default': 'none', 'linear': 'linear', 'yarn': 'yarn'}[rope_parameters['rope_type']]"},
    "rope_attention_factor": 1.0,
    "rope_factors": false,
    "attention_scale": 0.0,
    "attention_scale_position": "none",
    "attention_soft_cap": 0.0,
    "attention_gate": "none",
    "attention_sinks": false,
    "ffn_activation": {"expr": "hidden_act"},
    "ffn_gate": true,
    "ffn_bias": false,
    "ffn_clamp": 0.0,
    "f16_guard_matrices": false,
    "expert_layers": {"expr": "[i not in mlp_only_layers and (i + 1) % decoder_sparse_step == 0 for i in range(num_hidden_layers)]"},
    "n_expert": {"expr": "num_local_experts"},
    "embedding_scale": 1.0,
    "residual": "plain",
    "logit_scale": 1.0,
    "logit_soft_cap": 0.0,
    "output": {"expr": "'tied' if tie_word_embeddings else 'separate'"},
    "output_bias": false,
    "q_norm_weight": true,
    "k_norm_weight": true,
    "n_expert_groups": 1,
    "n_expert_used": {"expr": "num_experts_per_tok"},
    "n_ff_expert": {"expr": "moe_intermediate_size"},
    "expert_clamp": 0.0,
    "router": "softmax",
    "router_bias": "none",
    "router_norm": {"expr": "norm_topk_prob"},
    "router_scale": 1.0,
    "expert_bias": false,
    "expert_output_norm": false,
    "f16_guard_experts": false,
    "expert_latent_size": 0,
    "n_expert_shared": 0
  },
  "tensors": [
    {"from": "model.embed_tokens.weight", "to": "token_embd.weight"},
    {"from": "model.norm.weight", "to": "output_norm.weight"},
    {"from": "lm_head.weight", "to": "output.weight", "when": "not tie_word_embeddings"},
    {"from": "model.layers.{bid}.input_layernorm.weight", "to": "blk.{bid}.attn_norm.weight"},
    {"from": "model.layers.{bid}.post_attention_layernorm.weight", "to": "blk.{bid}.ffn_norm.weight"},
    {"from": "model.layers.{bid}.self_attn.q_proj.weight", "to": "blk.{bid}.attn_q.weight"},
    {"from": "model.layers.{bid}.self_attn.k_proj.weight", "to": "blk.{bid}.attn_k.weight"},
    {"from": "model.layers.{bid}.self_attn.v_proj.weight", "to": "blk.{bid}.attn_v.weight"},
    {"from": "model.layers.{bid}.self_attn.o_proj.weight", "to": "blk.{bid}.attn_output.weight"},
    {"from": "model.layers.{bid}.self_attn.q_norm.weight", "to": "blk.{bid}.attn_q_norm.weight"},
    {"from": "model.layers.{bid}.self_attn.k_norm.weight", "to": "blk.{bid}.attn_k_norm.weight"},
    {"from": "model.layers.{bid}.mlp.experts.{xid}.gate_proj.weight", "to": "blk.{bid}.ffn_gate_exps.weight"},
    {"from": "model.layers.{bid}.mlp.experts.{xid}.up_proj.weight", "to": "blk.{bid}.ffn_up_exps.weight"},
    {"from": "model.layers.{bid}.mlp.experts.{xid}.down_proj.weight", "to": "blk.{bid}.ffn_down_exps.weight"},
    {"from": "model.layers.{bid}.mlp.gate.weight", "to": "blk.{bid}.ffn_gate_inp.weight"}
  ],
  "not_read": {
    "use_sliding_window": "false: no layer has a window",
    "sliding_window": "not used while use_sliding_window is false",
    "output_router_logits": "asks for the router's scores in the answer",
    "router_aux_loss_coef": "a loss of the training"
  }
}
```

- **An option** is a constant, or `{"expr": "..."}`: an expression over the configuration in Python's syntax: names of the configuration, `config['a key that is no name']`, numbers, strings, lists, `a[...]`, `.get(...)`, arithmetic, comparisons, `and`/`or`/`not`, `x if c else y`, `[... for i in range(...) if ...]`, and the
  functions `len range min max sum int float bool str list zip enumerate any all abs round sqrt log exp floor ceil`. The names of other options are allowed too (`head_size`); an option's own name inside its expression means the configuration's key. Nothing else runs: a small evaluator reads it, never `eval`.
  An expression marks every configuration key that it names, also on the side of an `if` that does not run; that is how "nobody read this key" is known.
- **An option without effect** is refused when it is a constant and ignored when it is an expression, so that one table can serve models that differ in a key (`"rope_scaling_factor": {"expr": "rope_parameters['factor']"}` with `rope_type: default`).
- **`tensors`**: `from` is the maker's name, with `{bid}` (layer) and `{xid}` (expert: all are stacked into one tensor, in order, none may be missing). Then one of:
  - `"to": "<name>"`;
  - `"split": {"axis": 0, "parts": [{"size": <number or {"expr"}>, "to": "..."}, ...]}`: one tensor cut into parts, in order (query, key and value in one matrix; a gate behind the query). `"split": {"axis": -1, "every": 2, "parts": [{"to": "..."}, {"to": "..."}]}`: the numbers 0, 2, 4, ... and 1, 3, 5, ...
    A part may have `do`, or `"drop": "<reason>"` instead of `to`;
  - `"drop": "<reason>"`: the tensor is left out. Only here `from` may have `{any}`.
  `do` is one step or a list of steps, done before the cut, in order: `"transpose"` (the last two axes), `"permute"` (rows of q or k from `halves` to `pairs`), `{"multiply": x}`, `{"add": x}` (a norm whose weight is stored less one: 1), `{"reshape": [a, b]}`; x, a, b are numbers or `{"expr"}`. In the expressions of a line `bid` is the
  layer and the name of an option is its value in that layer. `when`: an expression; the line holds only when it is true. A line without `when` must match at least one tensor.
- **`not_read`**: configuration keys that do not steer the graph, each with a reason; `a.b` for a key inside another, `a` for all inside it. Keys of pure bookkeeping (`transformers_version`, `dtype`, `architectures`, token numbers, dropout, ...) need no line. **A reason here is a claim that the judge does not check by itself: say what the
  key means and why this model does not need it.**
- **`vocabulary`**: `"gpt2"` (merges in tokenizer.json), `{"kind": "sentencepiece", "add_space_prefix": true or false}`, `"llama_hf"`, `"none"`: the ordinary functions of `conversion/base.py`, none of those that run the maker's code. For `gpt2` the converter recognises the rules that cut a text before the merges by what they do to one text. A new
  tokenizer stops there; `{"kind": "gpt2", "pre": "<name>"}` then names the rules, one of the names in `src/llama-vocab.cpp` whose expression equals the one in tokenizer.json. When the tokenizer is known, a different name is refused. Only whole texts prove that the name is right.
  When no name fits, `{"kind": "gpt2", "rules": ["<expression>", ...]}` gives the rules themselves, and the file carries them (next point).
- **The rules in the file** (patch `0002`: `tokenizer.ggml.pre` = `fm-rules`, the list `tokenizer.ggml.pre_rules`, and `tokenizer.ggml.ignore_merges`, which the converter takes from tokenizer.json): the expressions of `pre_tokenizer` in
  tokenizer.json, in their order. Each is applied to every piece that the rules before it left; what it matches is a piece, and so is what stands between two matches. That is a `Split` with `"behavior": "Isolated"`, or with `"Removed"` and
  `"invert": true` when the expression leaves no gap; no other behavior can be given. A `ByteLevel` with `"use_regex": true` is a rule too, the one of GPT-2.
  - **The engine's cutter is not the tokenizer's library.** It is `std::regex`, and for a rule that names a category (`\p{L}`) a text is one byte for each character. A rule that it cannot apply, or would read in another way, stops the load:
    `key 'tokenizer.ggml.pre_rules': the rule '\p{Han}+' cannot be applied: \p{Han} is no category that the cutter knows: ...`. Write `(?i:'s|'t)` as `(?:'[sS]|'[tT])`, a possessive repeat `x++` as `x+` (the same when what comes next cannot begin with an x), `\d` as `[0-9]` or as
    `\p{N}` (which takes ½ and Ⅷ too), `.` as `[^\n]`; a category and a character beyond ASCII go in two rules. A look behind, `&&`, and a category other than L, Lu, Ll, Lt, Lm, Lo, M, N, P and S cannot be written.
  - **What stays different**: Lt, Lm and Lo are one category there, and `(?i:` in the makers' library also takes the long s (U+017F) for an s and the Kelvin sign (U+212A) for a k. Against that library on 2026-12-22, with the published tokenizers of eight
    recent models and 6,869 texts made to be hard: every text cut in another way (at most 3.1 % of them) has a letter of Lt, a long s or a Kelvin sign.
  - **What the file does not say** is a change of the text before it is cut (`normalizer`, mostly NFC): only a text whose letters are composed already gets the maker's tokens.
  - The general way takes about half a microsecond for each character: 2 seconds for a text of a million tokens. A rule that is, byte for byte, one of the cutters written by hand in `src/unicode.cpp` is cut by that one, with the same pieces, faster.
- **`own_keys`**, only with a block of the file's own: `{"<name>": {"type": "u32", "f32", "bool" or "word", "value": <constant or {"expr"}>}}`, one value for the model or a list with one for each layer; in the file `fm-<name>.own.<name>`.
- **Which configuration a table reads**: what transformers' `AutoConfig` gives for the folder when it knows the class (with the class's defaults), else `config.json` as it is; the part `text_config` lies on the ground level. `rope_theta`, `rope_scaling` and `partial_rotary_factor` of older files are put into `rope_parameters`
  (`{"rope_type": ..., "rope_theta": ..., ...}`), or left out when `rope_parameters` already says the same. For a class with its own code save its complete configuration first: `config.json` alone does not have the defaults of that code.
- **It refuses**, with the names and the numbers, all reasons at once: a tensor of the checkpoint that no line names, or two; a line that matches nothing; a target written twice, or missing although the options need it, or not asked for by the options; experts that are missing or differ in shape; a shape that is not the product it must be; a
  configuration key that nobody read and that is not excused; an option that is missing, unknown, of the wrong type or without effect. Examples of its lines:

```
- tensor 'model.layers.0.self_attn.q_norm.weight' [16] of the checkpoint: no line of the table takes it (and 2 more like this)
- line 'model.final_norm.weight': no tensor of the checkpoint has such a name
- 'blk.0.attn_q.weight' must be 96 x 64 = (n_head 4 x head_size 24) x n_embd 64, but 'model.layers.0.self_attn.q_proj.weight' makes it 64 x 64 (and 2 more like this)
- 'blk.0.ffn_gate_shexp.weight' is missing: the options ask for 40 x 64 = n_ff_shared 40 x n_embd 64 (and 2 more like this)
- option 'router_norm' is missing: it is needed when any(expert_layers)
- option 'rope_scaling_factor' has no effect here: it exists only when any(rope_size) and rope_scaling != 'none'
- option 'norm': 'rmsnorm' is not one of rms, rms_no_weight, layer, layer_bias, layer_no_weight
- nobody read the configuration's key 'router_aux_loss_coef' = 0.001: an option must use it, or not_read must say why not
```

- The same refusals come through `conversion.fm_composed.Refused`, whose `.reasons` is the list; `conversion.fm_composed.OPTIONS` is the list of options with keys, kinds, words and conditions; `Table(table, config)` computes the options without any tensor, and `.wanted()` gives the tensors that they ask for.

## 7. Out of reach (on purpose)

Recurrent layers (Mamba, linear attention, short convolutions), latent attention (MLA), a sparse choice of keys (DSA and the like), memories of n-grams, mixes across layers (hyper-connections, residuals of attention or of values), layers whose keys and values come from another layer, loops over the same layers, positions other
than rope (learned, ALiBi, three-part rope of pictures), ropes whose numbers change with the length of the text (`dynamic`, `longrope`), encoders, towers for pictures or sound, layers that draft tokens, embeddings for each layer, routers of more than one matrix, a different activation, norm or epsilon in different parts of one model, a window that
sees to both sides.
One step that is not in the lists and stays inside one of the ten blocks of section 5 is a file of its own. Two or more such steps, or anything of the list above, is not worth starting.
