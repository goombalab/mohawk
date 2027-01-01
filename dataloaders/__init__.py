"""Build registered data sources, transforms and mixers from Mohawk YAML."""
import inspect

from .checkpointing import Batches, ReadAhead
from .collators import TokenizedDataLoader, pad
from .mixing import Rotation, RoundRobinLoader, SequentialLoader, ShuffleLoader
from .packing import PackingDataLoader, Repeat
from .sources import HFDataset, TokenFile, json_files, streaming_c4
from .synthetic import CopyingTaskDataset, KVRetrieval, NeedleInHaystackDataset, RandomDataLoader

__all__ = ["setup_dataloader"]


DATASETS = {
    "TokenFile": TokenFile,
    "C4DataLoader": streaming_c4,
    "RandomDataLoader": RandomDataLoader,
    "JSONIterableDataset": json_files,
    "HFDataset": HFDataset,
    "CycleDataLoader": Repeat,
    "RoundRobinLoader": RoundRobinLoader,
    "ShuffleLoader": ShuffleLoader,
    "PackingDataLoader": PackingDataLoader,
    "Tokenize": TokenizedDataLoader,
    "TokenizedDataLoader": TokenizedDataLoader,
    "AggregationDataLoader": ReadAhead,
    "TorchDataLoader": Batches,
    "PaddingDataLoader": pad,
    "SequentialLoader": SequentialLoader,
    "CopyingTaskDataset": CopyingTaskDataset,
    "NeedleInHaystackDataset": NeedleInHaystackDataset,
    "KVRetrieval": KVRetrieval,
}


def setup_dataloader(data_cfg, **kwargs):
    """Build the configured chain. Local stage settings override shared defaults."""
    stream = None
    stages = data_cfg["loaders"]
    for index, name in enumerate(stages):
        factory = DATASETS[name]
        params = inspect.signature(factory).parameters
        settings = data_cfg[name]
        accepts_extra = any(p.kind == p.VAR_KEYWORD for p in params.values())
        options = {key: value for scope in (kwargs, data_cfg)
                   for key, value in scope.items() if key in params}
        if "unbatched" in params:
            # The packer already consumes entire tokenizer batches directly.
            if "PackingDataLoader" in stages:
                options["unbatched"] = factory is ShuffleLoader
            else:
                options["unbatched"] = "TorchDataLoader" in stages or "PaddingDataLoader" in stages
        if "data_cfg" in params:
            options["data_cfg"] = settings
        else:
            options.update({key: value for key, value in settings.items() if accepts_extra or key in params})
        if factory is TokenizedDataLoader:
            # A packer that adds EOS owns document boundaries. Other chains
            # (including saved Phi configs) keep tokenizer-provided special tokens.
            packer = data_cfg["PackingDataLoader"] if "PackingDataLoader" in stages[index + 1:] else {}
            options.setdefault("full_documents", options.pop("continuous", packer.get("append_eos", False)))
        elif factory is PackingDataLoader and "continuous" in options:
            # Configs saved before the split used a single flag for both settings.
            continuous = options.pop("continuous")
            options.setdefault("append_eos", continuous)
            options.setdefault("strip_padding", not continuous)
        if "iterable" in params or (stream is not None and accepts_extra):
            options["iterable"] = stream
        stream = factory(**options)
    return stream


def _sequences(data, counts=None, *, exact=False):
    """Visit every output sequence producer, optionally assigning items per worker."""
    for name in reversed(data.loaders):
        settings = data[name]
        if "max_seq_len" in settings:
            if exact and name in ("PaddingDataLoader", "Tokenize", "TokenizedDataLoader"):
                # Fixed-width padding cannot satisfy a real-token budget.
                # Pack with isolated positions instead of counting synthetic pads.
                from utils.config import Config
                index = data.loaders.index(name)
                settings = Config(max_seq_len=settings.max_seq_len, append_eos=True, strip_padding=False)
                data.PackingDataLoader = settings
                if name == "PaddingDataLoader":
                    data.loaders[index] = "PackingDataLoader"
                else:
                    output = data.loaders.index("TorchDataLoader") if "TorchDataLoader" in data.loaders else len(data.loaders)
                    data.loaders.insert(output, "PackingDataLoader")
            yield settings, counts
            return
        children = settings.get("train_data_configs")
        if not children:
            continue
        if counts is None:
            assignments = [None] * len(children)
        else:
            ratio = settings.get("ratio")
            if name == "SequentialLoader":
                if "max_samples" not in settings:
                    raise ValueError("Set max_samples to budget sequential sources")
                ratio = [settings.max_samples] * len(children)
            assignments = Rotation(len(children), ratio).shares(counts)
        for child, shares in zip(children, assignments, strict=True):
            yield from _sequences(child.TrainDataConfig, shares, exact=exact)
        return
    raise ValueError("Configure max_seq_len for token-budget training")


def sequence_length(data):
    lengths = {source.max_seq_len for source, _ in _sequences(data)}
    if len(lengths) != 1:
        raise ValueError("Mixture requires equal sequence lengths")
    return lengths.pop()


def configure_epochs(data, train, world_size):
    if train.n_tokens % (train.epochs * world_size):
        raise ValueError("Token budget must split evenly across epochs")
    tokens = int(train.n_tokens // (train.epochs * world_size))
    batches = train.steps * train.accumulation_steps
    size = data.TorchDataLoader.batch_size
    workers = data.TorchDataLoader.get("num_workers", 0) or 1
    rounds, extra = divmod(batches, workers)
    counts = [(rounds + int(i < extra)) * size for i in range(workers)]
    offset = 0
    for source, shares in _sequences(data, counts, exact=train.get("exact_epochs", False)):
        count = sum(shares)
        if not count:
            continue
        source.epoch_tokens = (offset + count) * tokens // sum(counts) - offset * tokens // sum(counts)
        if train.get("exact_epochs"):
            source.epochs = train.epochs
            source.num_batches = batches
            source.worker_batch_size = size
            if shares != counts:
                # Use one cumulative token budget across all branches. Rounding
                # each source separately can overflow a full-length block.
                source.epoch_tokens = tokens
                source.worker_blocks = shares
                source.block_offset = offset
        offset += count


def requests_assistant_loss(config):
    """Raw --tokens replaces chat formatting, but cannot satisfy an explicit mask request."""
    for name in config.loaders:
        settings = config[name]
        if settings.get("assistant_only_loss", config.get("assistant_only_loss", False)):
            return True
        if name == "ShuffleLoader" and any(map(requests_assistant_loss, ShuffleLoader.sources(settings))):
            return True
        if any(requests_assistant_loss(child.TrainDataConfig) for child in settings.get("train_data_configs", [])):
            return True
    return False


def token_file_config(data, path):
    """Apply the local-token override without dropping saved loader settings."""
    from utils.config import load_config

    if requests_assistant_loss(data):
        raise ValueError("--tokens has no chat role metadata for assistant_only_loss")
    if "TokenFile" in data.loaders:
        data.TokenFile.path = str(path)
        return data
    local = load_config("configs/data/token_file.yaml").TrainDataConfig
    local.TokenFile.path = str(path)
    local.TokenFile.max_seq_len = sequence_length(data)
    reserved = sum(source.get("reserved_tokens", 0) for source, _ in _sequences(data))
    if reserved:
        local.TokenFile.reserved_tokens = reserved
    local.TorchDataLoader = data.TorchDataLoader
    return local


def reserve_validation(source, stages, sequences):
    """Use one prefix per rank and exclude it on every pass through that source."""
    from copy import deepcopy

    validation = deepcopy(source)
    length = sequence_length(source)
    name = source.loaders[0]
    settings = source[name]
    source_key = getattr(DATASETS[name], "pre_shard_reservation_key", None)
    shared = []
    for stage in stages:
        data = stage.TrainDataConfig
        if data.loaders[0] != name:
            continue
        if source_key:
            if data[name][source_key] != settings[source_key]:
                continue
        elif data[name] != settings:
            continue
        shared.append(data)

    # Native HF shuffle happens per worker. If stages use different worker
    # counts, identify the held-out documents before workers shard the source.
    multiple_layouts = len({max(1, data.TorchDataLoader.get("num_workers", 0))
                            for data in shared}) > 1
    for data in shared:
        for pack, (count,) in _sequences(data, [sequences]):
            pack.reserved_tokens = count * length
            if multiple_layouts and not source_key:
                pack.reserve_before_workers = True
    validation.TorchDataLoader.batch_size = sequences
    if source_key or multiple_layouts:
        validation.TorchDataLoader.num_workers = 0
        validation.TorchDataLoader.prefetch_factor = None
    return validation
