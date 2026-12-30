from importlib import import_module

def Registry(name):
    module, class_name = REGISTRY[name].rsplit(".", 1)
    return getattr(import_module(module), class_name)



REGISTRY = {

    # Language model
    "CausalLM": "components.CausalLM.CausalLM",


    # MixerModels
    "LlamaModel": "components.MixerModels.LlamaModel.MixerModel",
    "Qwen2Model": "components.MixerModels.Qwen2Model.MixerModel",


    # Blocks
    "MambaPhi": "components.blocks.MambaPhi.Block",
    "LlamaBlock": "components.blocks.LlamaBlock.Block",
    "Qwen2Block": "components.blocks.Qwen2Block.Block",
    "FalconBlock": "components.blocks.FalconBlock.Block",
    "DoubleMixerBlock": "components.blocks.DoubleMixerBlock.DoubleMixerBlock",


    # Cores
    "DiscreteMamba2": "components.cores.discrete_mamba2.Mixer",
    "Qwen2Attention": "components.cores.Qwen2Attention.Mixer",
    "LlamaAttention": "components.cores.LlamaAttention.Mixer",
    "PhiAttention": "components.cores.phi_attention.Mixer",
    "DiscreteMamba2Rotary": "components.cores.discrete_mamba2.RotaryMixer",
    "FalconMambaMixer": "transformers.models.falcon_mamba.modeling_falcon_mamba.FalconMambaMixer",

}
