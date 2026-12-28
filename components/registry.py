from importlib import import_module

def Registry(name):
    module, class_name = REGISTRY[name].rsplit(".", 1)
    return getattr(import_module(module), class_name)



REGISTRY = {

    # LMHeads
    "LayeredMambaLM": "components.LMHeads.LayeredMambaLM.LMHeadModel",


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
    "Mamba1": "mamba_ssm.Mamba",
    "Mamba2": "mamba_ssm.Mamba2",
    "DiscreteMamba2": "components.cores.discrete_mamba2.Mixer",
    "Qwen2Attention": "components.cores.Qwen2Attention.Mixer",
    "LlamaAttention": "components.cores.LlamaAttention.Mixer",
    "PhiAttention": "components.cores.phi_attention.Mixer",
    "DiscreteMamba2Rotary": "components.cores.discrete_mamba2.RotaryMixer",
    "FalconMambaMixer": "transformers.models.falcon_mamba.modeling_falcon_mamba.FalconMambaMixer",

}
