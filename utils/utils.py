from contextlib import contextmanager
import random
import os

import numpy
import torch
from huggingface_hub.utils import validate_repo_id

import time
from huggingface_hub.utils import HfHubHTTPError
import requests
from utils.logging import logger

@contextmanager
def preserve_rng():
    """Prevent evaluation libraries from reseeding the training process."""
    python_state = random.getstate()
    numpy_state = numpy.random.get_state()
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        try:
            yield
        finally:
            random.setstate(python_state)
            numpy.random.set_state(numpy_state)


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    numpy.random.seed(seed)
    random.seed(seed)

def nested_dict_to_table(data):
    # Function to flatten the dictionary
    def flatten_dict(d, parent_key='', sep='.'):
        if not isinstance(d, dict):
            return [(parent_key, d)]
        
        items = []
        for k, v in d.items():
            # Construct the new key
            new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
            if isinstance(v, dict):
                # Recursively flatten the dictionary
                items.extend(flatten_dict(v, new_key, sep=sep))
            else:
                # Add the key-value pair to the items list
                items.append((new_key, v))
        return items

    # Flatten the dictionary
    flat_items = flatten_dict(data)

    # Determine column widths for formatting
    key_width = max(len(str(k)) for k, _ in flat_items + [('Key', '')])
    value_width = max(len(str(v)) for _, v in flat_items + [('', 'Value')])

    # Print the table header
    text = ""
    text += f"{'Key'.ljust(key_width)} | {'Value'.ljust(value_width)}\n"
    text += '-' * (key_width + value_width + 3) + "\n"

    # Print each key-value pair
    for key, value in flat_items:
        text += f"{key.ljust(key_width)} | {str(value).ljust(value_width)}\n"

    return text

def is_valid_hf_model_name(model_name: str) -> bool:
    """
    Check if a model name is valid for Hugging Face.

    Example usage
    model_name = "bert-base-uncased"
    assert is_valid_model_name(model_name), f"{model_name} is not a valid Hugging Face model name."
    """
    if not isinstance(model_name, str) or not model_name:
        return False
    if model_name.startswith(("/", "./", "../", "~")):
        return False
    if os.path.exists(model_name):
        return False
    try:
        validate_repo_id(model_name)
    except Exception:
        return False
    return True


def retry_http(fn, *, retries=10, delay=5):
    """Retry the operation itself, never a generator-based context manager."""
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except (HfHubHTTPError, requests.exceptions.HTTPError):
            if attempt == retries:
                raise
            logger.warning(f"HTTP request failed on attempt {attempt}, retrying in {delay}s")
            time.sleep(delay)
