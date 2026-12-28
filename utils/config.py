import re
import json
import os
from pathlib import Path
from collections.abc import Mapping
from functools import reduce

import yaml


REFERENCE = re.compile(r"\$\{([^{}]+)\}")


# Preserve runtime credentials during composition, but never persist them.
_CREDENTIAL = re.compile(
    r"(?:^|_)(?:api_?key|access_key(?:_id)?|secret(?:_access_key|_key)?|password|passwd|private_key|"
    r"(?:hf|hub|access|api|auth|bearer|refresh)_token)$|^token$",
    re.IGNORECASE,
)


class _SecretReference(str):
    """Keep a resolved string usable at runtime while marking it for redaction."""


def _sensitive(key, parent):
    return ((parent == "wandb" and key == "key")
            or (parent == "env_vars" and key.upper().endswith("_TOKEN"))
            or key.lower() == "authorization"
            or _CREDENTIAL.search(key))


def checkpoint_dir(directory):
    path = Path(directory)
    if (path / ".incomplete").exists():
        raise RuntimeError(f"Incomplete checkpoint: {directory}")
    return path


class Config(Mapping):
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def __getitem__(self, key):
        return getattr(self, key)

    # Support item assignment
    def __setitem__(self, key, value):
        setattr(self, key, value)

    # Support ** unpacking
    def __iter__(self):
        return iter(self.__dict__)

    # Support in operator
    def __contains__(self, key):
        return hasattr(self, key)

    def __len__(self):
        return len(self.__dict__)

    def __repr__(self):
        return self.to_json()
    
    def save(self, path):
        with open(path, "w") as f:
            if str(path).endswith((".yaml", ".yml")):
                yaml.safe_dump(self.to_dict(redact=True), f, sort_keys=False)
            else:
                f.write(self.to_json())

    @classmethod
    def load(cls, path, **kwargs):
        return load_config(path, **kwargs)

    def to_dict(self, *, redact=False):
        def convert(value, parent=None):
            if redact and isinstance(value, _SecretReference):
                return "[REDACTED]"
            if isinstance(value, Mapping):
                return {key: convert(item, key) for key, item in value.items()
                        if not (redact and _sensitive(key, parent))}
            if isinstance(value, (list, tuple)):
                return [convert(item) for item in value]
            return value

        return convert(self)

    def to_json(self, ident=4, sort_keys=False):
        return json.dumps(self.to_dict(redact=True), indent=ident, sort_keys=sort_keys, ensure_ascii=False)

    def get(self, key, default=None):
        return getattr(self, key, default)

    @classmethod
    def from_dict(cls, _dict):
        if not isinstance(_dict, dict):
            raise ValueError("Input data must be a dictionary")
        return setup_config(_dict)

    @classmethod
    def from_json(cls, path):
        # HF checkpoint metadata is literal JSON, not a YAML overlay.
        return cls.from_dict(_read_config(path))

    def iterate_items(self, root=""):
        """
        Iterate over the items of the config
        """
        for key, value in self.__dict__.items():
            path = f"{root}.{key}" if root else key
            if isinstance(value, Config):
                yield from value.iterate_items(root=path)
            else:
                yield (path, value)


def setup_config(cfg):
    if isinstance(cfg, Mapping):
        return Config(**{key: setup_config(value) for key, value in cfg.items()})
    if isinstance(cfg, (list, tuple)):
        return type(cfg)(setup_config(value) for value in cfg)
    return cfg


class _ConfigLoader(yaml.SafeLoader):
    pass


def _load_yaml(loader, node):
    if isinstance(node, yaml.MappingNode):
        options = loader.construct_mapping(node)
        loaded = _load_config(options["path"])[options["section"]]
        return {"reset": True, **loaded} if options.get("reset") else loaded
    return _load_config(node.value)


_ConfigLoader.add_constructor("!load_yaml", _load_yaml)


def _read_config(path):
    path = Path(path)
    checkpoint_dir(path.parent)
    with path.open() as f:
        if path.suffix == ".json":
            return json.load(f)
        if path.suffix in (".yaml", ".yml"):
            return yaml.load(f, Loader=_ConfigLoader)
        raise ValueError("Only YAML and JSON files are supported")


def _load_config(config_path):
    config = _read_config(config_path)
    final_config = {}
    for path in config.pop("LOAD", []):
        # if LOAD : _path_ -> load the file (recursively)
        loaded_config = _load_config(path)
        final_config = recursive_update(final_config, loaded_config)
    # Current config has precedence over loaded elements:
    final_config = recursive_update(
        final_config, config
    )
    return final_config

def resolve_value(value, root, constants, active=()):
    """Resolve typed references after stage composition, rejecting cyclic references."""
    if isinstance(value, Config):
        return Config(**{key: resolve_value(item, root, constants, active) for key, item in value.items()})
    if isinstance(value, list):
        return [resolve_value(item, root, constants, active) for item in value]
    if not isinstance(value, str) or "${" not in value:
        return value

    secret = isinstance(value, _SecretReference)

    def lookup(match):
        nonlocal secret
        key = match.group(1)
        if key in active:
            raise ValueError(f"Cyclic configuration reference: {key}")
        try:
            item = reduce(lambda obj, name: obj[name], key.split("."), root)
        except (KeyError, AttributeError):
            if key not in constants:
                raise ValueError(f"Key not found: {key}") from None
            item = constants[key]
        resolved = resolve_value(item, root, constants, (*active, key))
        parent, _, name = key.rpartition(".")
        # A whole-section alias loses its original parent name (e.g. wandb.key).
        if isinstance(resolved, Config):
            for field, child in resolved.items():
                if _sensitive(field, name) and isinstance(child, str):
                    resolved[field] = _SecretReference(child)
        if _sensitive(name, parent.split(".")[-1]) or isinstance(resolved, _SecretReference):
            secret = True
        return resolved

    match = REFERENCE.fullmatch(value)
    resolved = lookup(match) if match else REFERENCE.sub(lambda m: str(lookup(m)), value)
    return _SecretReference(resolved) if secret and isinstance(resolved, str) else resolved


def load_config(config_path, CONSTANTS=None, *, resolve=True):
    """
    Load the config file
    """
    config = _load_config(config_path)
    config = Config.from_dict(config)
    return resolve_config(config, CONSTANTS) if resolve else config


def resolve_config(config, constants=None):
    return resolve_value(config, config, {"slurm_job_id": "0", **(constants or {})})


def compose_config(base, overlay, constants=None):
    """Merge before resolving references, using the same rules as LOAD."""
    values = recursive_update(base.to_dict(), overlay.to_dict())
    return resolve_config(Config.from_dict(values), constants)


def recursive_update(state, u):
    """
    Args:
    - state: the dictionary to update
    - u: the dictionary to update from
    Precedence: u over d
    """
    assert isinstance(state, dict) and isinstance(u, dict), "Both d and u must be dictionaries"
    if u.get("reset") is True:
        state = {}
    for k, v in u.items():
        value = state.get(k, None)
        if k == "reset" and v is True:
            continue
        elif isinstance(v, dict):
            state[k] = recursive_update(value or {}, v)
        elif isinstance(v, list):
            if not v:
                state[k] = []
            else:
                state[k] = (value or []) + v if v[0] is not None else v[1:]
        else:
            state[k] = v
    return state


_MISSING_ENV = object()


def apply_env_overrides(env_vars):
    previous = {}
    for key, value in env_vars.items():
        if value is None:
            continue
        previous[key] = os.environ.get(key, _MISSING_ENV)
        if value == "" and previous[key] not in (_MISSING_ENV, ""):
            continue
        os.environ[key] = str(value)
    return previous


def restore_env_overrides(previous):
    for key, value in previous.items():
        if value is _MISSING_ENV:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
