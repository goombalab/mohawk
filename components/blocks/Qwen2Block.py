from transformers.models.qwen2.modeling_qwen2 import Qwen2Config, Qwen2RMSNorm, Qwen2MLP

from .LlamaBlock import Block as LlamaBlock


class Block(LlamaBlock):
    config_cls = Qwen2Config
    norm_cls = Qwen2RMSNorm
    mlp_cls = Qwen2MLP
