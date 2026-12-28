from transformers.models.qwen2.modeling_qwen2 import Qwen2Config, Qwen2Attention, Qwen2RotaryEmbedding

from .LlamaAttention import Mixer as LlamaMixer


class Mixer(LlamaMixer):
    config_cls = Qwen2Config
    attention_cls = Qwen2Attention
    rotary_cls = Qwen2RotaryEmbedding
