"""Resolve local and Hub checkpoints and normalize released configurations."""
import os

from utils.config import Config


class LocalHfCacheError(RuntimeError):
    pass


def resolve_hf_model_source(model_id: str, local_files_only: bool = False) -> str:
    if not local_files_only or os.path.isdir(model_id):
        return model_id

    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(model_id, local_files_only=True)
    except Exception as exc:
        raise LocalHfCacheError(
            f"Could not resolve {model_id!r} from the local Hugging Face cache. "
            "Populate the cache first or rerun without local_files_only."
        ) from exc


PHI_TOKENIZER = "microsoft/phi-1_5"
RELEASE_TOKENIZERS = {
    "goombalab/Phi-Mamba": PHI_TOKENIZER,
    "goombalab/Hybrid-Phi-Mamba": PHI_TOKENIZER,
    "cartesia-ai/Llamba-1B": "meta-llama/Llama-3.2-1B",
    "cartesia-ai/Llamba-3B": "meta-llama/Llama-3.2-3B",
    "cartesia-ai/Llamba-8B": "meta-llama/Llama-3.1-8B",
    "cartesia-ai/Llamba-8B-untied": "meta-llama/Llama-3.1-8B",
    "goombalab/Llamba-8B-untied-unaligned": "meta-llama/Llama-3.1-8B",
}


def resolve_mohawk_checkpoint(model_id, *, local_files_only=False, access_token=None, revision=None):
    """Resolve releases whose weights use Mohawk modules rather than Transformers."""
    if model_id not in RELEASE_TOKENIZERS or os.path.isdir(model_id):
        return model_id
    from huggingface_hub import snapshot_download

    return snapshot_download(
        model_id, allow_patterns=["config.json", "model.safetensors", "pytorch_model.bin"],
        local_files_only=local_files_only, token=access_token, revision=revision,
    )


def _llamba_components(cfg):
    """Map Cartesia's flat Llamba config onto Mohawk's existing Llama blocks."""
    if cfg.mlp_cfg.bias or cfg.ssm_cfg.get("expand", 1) != 1:
        raise ValueError("Llamba requires a bias-free MLP and SSM expansion of 1")
    ssm = cfg.ssm_cfg.to_dict()
    ssm.setdefault("norm_cls", "none")
    ssm.setdefault("initializer", dict(z="identity", out="default", convolution="default"))
    block = Config(
        name="LlamaBlock", n_layers=cfg.n_layer,
        input=Config(resid_dropout=cfg.resid_dropout, norm_epsilon=cfg.norm_epsilon,
                     mlp_intermediate_size=cfg.mlp_cfg.intermediate_size, mlp_act_fn=cfg.mlp_cfg.act_fn),
        Layer=Config(name="DiscreteMamba2", input=Config.from_dict(ssm)),
    )
    return Config(
        name="CausalLM",
        input=Config(vocab_size=cfg.vocab_size, pad_vocab_size_multiple=cfg.pad_vocab_size_multiple,
                     tie_embeddings=cfg.tie_embeddings, lm_head_bias=cfg.lm_head_bias),
        MixerModel=Config(name="LlamaModel", Blocks=[block],
                          input=Config(d_model=cfg.d_model, n_layer=cfg.n_layer,
                                       norm_epsilon=cfg.norm_epsilon, lm_head_prenorm="rms")),
    )


def load_checkpoint_config(directory):
    cfg = Config.from_json(os.path.join(directory, "config.json"))
    # Older checkpoints stored the previous registry key in the model config.
    components = cfg.get("ComponentsConfig", cfg)
    if components.get("name") == "LayeredMambaLM":
        components.name = "CausalLM"
    if cfg.get("model_type") == "llamba":
        cfg.ComponentsConfig = _llamba_components(cfg)
        cfg.TrainConfig = Config(model_dtype="float32", tokenizer=_llamba_tokenizer(cfg))
    return cfg


def is_hf_config(cfg):
    return "model_type" in cfg and "ComponentsConfig" not in cfg


def model_backend(model_id, requested="auto"):
    """Classify resolved checkpoints consistently for training and evaluation."""
    native = False
    if os.path.isdir(model_id):
        cfg = load_checkpoint_config(model_id)
        native = not is_hf_config(cfg)
    backend = "mohawk" if native else "hf"
    if requested not in ("auto", backend):
        raise ValueError(f"{model_id!r} requires the {backend} backend, got {requested}")
    return backend


def _llamba_tokenizer(cfg):
    size = {2048: "1B", 3072: "3B", 4096: "8B"}.get(cfg.d_model)
    return RELEASE_TOKENIZERS.get(f"cartesia-ai/Llamba-{size}")
