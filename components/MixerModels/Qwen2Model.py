from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm

from .LlamaModel import MixerModel as LlamaMixerModel


class MixerModel(LlamaMixerModel):
    norm_cls = Qwen2RMSNorm
