import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import argparse
import os
import sys
import textwrap
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) in sys.path:
    sys.path.remove(str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT))


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Visualize attention, recurrent transfer matrices, or hidden-state similarity for Mohawk and Hugging Face models."
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="meta-llama/Llama-3.2-3B-Instruct",
        help="Model ID or local checkpoint directory.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory for generated PNGs. Defaults to VISUALIZE_OUTPUT_DIR or the current directory.",
    )
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help="Only use locally cached Hugging Face model/tokenizer files.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run on. Defaults to cuda when available, otherwise cpu.",
    )
    parser.add_argument(
        "--heads",
        type=str,
        default=None,
        help="Comma-separated layer:head pairs. Defaults to valid heads selected from the loaded model.",
    )
    parser.add_argument(
        "--mode",
        choices=["attention", "hidden_similarity"],
        default="attention",
        help="Visualize attention heads or token-to-token cosine similarity from selected hidden states.",
    )
    parser.add_argument(
        "--layers",
        type=str,
        default=None,
        help="Comma-separated hidden-state indices for --mode hidden_similarity. Defaults to first, middle, and last.",
    )
    parser.add_argument(
        "--model-registration-module",
        action="append",
        default=[],
        metavar="MODULE",
        help="Import MODULE before model loading so it can register a custom Transformers model type. Repeat as needed.",
    )
    return parser


if any(arg in {"-h", "--help"} for arg in sys.argv[1:]):
    build_arg_parser().print_help()
    raise SystemExit(0)


import torch
import numpy as np
from collections import Counter
from hashlib import sha256
from utils.build_model import build_n_load_model, get_tokenizer, import_model_registration_modules

def uniform_hash(s, mod=10**12):
    return str(int(sha256(s.encode()).hexdigest(), 16) % mod)


example = {'question': "Memorize the following dictionary: A:1, E:5, Q:17, W:23, D:4, H:8, L:12, R:18, X:24, M:13, S:19, N:14, T:20\nThe value of the key 'Q' is", 'subject': 'python', 'choices': ['17', '23', '4', '8'], 'answer': 0}

def normalize(matrix, norm_type="minmax_overall"):
    values = torch.as_tensor(matrix, dtype=torch.float32).nan_to_num().clamp(-1e6, 1e6)
    if norm_type in ("minmax", "minmax_overall", "minmax_per_row"):
        dim = -1 if norm_type == "minmax_per_row" else None
        values = values - values.amin(dim=dim, keepdim=True)
        scale = values.amax(dim=dim, keepdim=True)
        values = values / scale.masked_fill(scale == 0, 1)
    elif norm_type == "softmax":
        values = values.softmax(-1)
    elif norm_type == "sigmoid":
        values = values.sigmoid()
    elif norm_type == "tanh":
        values = values.tanh()
    else:
        raise ValueError(f"Unknown norm type: {norm_type}")
    return values.detach().cpu().numpy()


def visualize_attention_heads(
    matrices,
    file_name,
    pred,
    example_important_heads,
    model_name,
    layer_count,
    num_heads,
    answer,
    tokens,
    norm_type="minmax_overall",
    matrix_kind="attention",
):
    from PIL import Image, ImageDraw

    stats = Counter(layer_idx for layer_idx, head_idx in matrices.keys())
    layers_to_plot = sorted(stats.keys())
    max_heads_per_layer = max(stats.values())
    cell_size = 256
    label_height = 28
    grid_width = max_heads_per_layer * cell_size
    width = max(grid_width, 512)

    title = f"{model_name} | correct: {answer} | predicted: {pred} | {norm_type}"
    if matrix_kind != "attention":
        title = f"{title} | hidden-state cosine similarity"
    title += " | Tokens in axis order: " + " ".join(tokens)
    title_lines = textwrap.wrap(title, width=max(32, width // 7)) or [title]
    title_height = max(54, 16 + len(title_lines) * 14)
    height = title_height + len(layers_to_plot) * (cell_size + label_height)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    for line_idx, line in enumerate(title_lines):
        draw.text((8, 8 + line_idx * 14), line, fill="black")

    grid_offset = (width - grid_width) // 2

    for (layer_idx, head_idx), matrix in matrices.items():
        heads_lst = sorted([x[1] for x in matrices.keys() if x[0] == layer_idx])
        row_idx = layers_to_plot.index(layer_idx)
        col_idx = heads_lst.index(head_idx)

        matrix = normalize(matrix, norm_type=norm_type)
        values = np.clip(matrix, 0, 1)
        heatmap = np.stack(
            [
                (255 * values).astype(np.uint8),
                (255 * np.sqrt(values)).astype(np.uint8),
                (255 * (1 - values)).astype(np.uint8),
            ],
            axis=-1,
        )
        image = Image.fromarray(heatmap, mode="RGB").resize(
            (cell_size, cell_size),
            resample=Image.Resampling.NEAREST,
        )
        x = grid_offset + col_idx * cell_size
        y = title_height + row_idx * (cell_size + label_height)
        canvas.paste(image, (x, y))
        label = f"Layer {layer_idx}/{layer_count - 1}"
        if matrix_kind == "attention":
            label += f" Head {head_idx}/{num_heads - 1}"
        draw.text((x + 8, y + cell_size + 6), label, fill="black")
        if (layer_idx, head_idx) in example_important_heads:
            draw.rectangle((x, y, x + cell_size - 1, y + cell_size - 1), outline="red", width=3)

    canvas.save(file_name)


def parse_heads(heads_arg):
    selected = []
    for item in heads_arg.split(","):
        layer, head = item.split(":", 1)
        selected.append((int(layer), int(head)))
    return selected


def parse_layers(layers_arg):
    selected = [int(item.strip()) for item in layers_arg.split(",") if item.strip()]
    if not selected:
        raise ValueError("At least one hidden-state index must be provided.")
    return selected


def select_valid_heads(attentions, requested_heads=None):
    layer_count = len(attentions)
    num_heads = attentions[0].shape[1]
    if requested_heads is None:
        layers = sorted({0, layer_count // 2, layer_count - 1})
        return [(layer_idx, 0) for layer_idx in layers]

    invalid = [
        (layer_idx, head_idx)
        for layer_idx, head_idx in requested_heads
        if layer_idx < 0 or layer_idx >= layer_count or head_idx < 0 or head_idx >= num_heads
    ]
    if invalid:
        raise ValueError(
            f"Requested heads are outside the loaded model shape "
            f"(layers={layer_count}, heads={num_heads}): {invalid}"
        )
    return requested_heads


def select_valid_layers(hidden_states, requested_layers=None):
    layer_count = len(hidden_states)
    if requested_layers is None:
        return sorted({0, layer_count // 2, layer_count - 1})

    invalid = [
        layer_idx
        for layer_idx in requested_layers
        if layer_idx < 0 or layer_idx >= layer_count
    ]
    if invalid:
        raise ValueError(
            f"Requested hidden-state indices are outside the loaded model shape "
            f"(states={layer_count}): {invalid}"
        )
    return requested_layers


def hidden_state_similarity_matrices(hidden_states, selected_layers):
    matrices = {}
    for layer_idx in selected_layers:
        hidden = hidden_states[layer_idx][0].to(torch.float32)
        hidden = torch.nn.functional.normalize(hidden, p=2, dim=-1)
        matrices[(layer_idx, 0)] = hidden @ hidden.transpose(0, 1)
    return matrices


if __name__ == "__main__":
    # Parse the command-line arguments
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.mode == "attention" and args.layers is not None:
        parser.error("--layers requires --mode hidden_similarity.")
    if args.mode == "hidden_similarity" and args.heads is not None:
        parser.error("--heads is only valid with --mode attention.")
    import_model_registration_modules(args.model_registration_module)

    model_name = args.model_name
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = build_n_load_model(
        model_name, device=device, local_files_only=args.local_files_only,
        model_dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
    ).model.eval()
    tokenizer = get_tokenizer(model_name, local_files_only=args.local_files_only)
    input_text = example["question"]
    choices = example["choices"]
    input_ids = tokenizer(input_text, return_tensors="pt")["input_ids"].to(device)
    tokens = [tokenizer.decode(i) for i in input_ids[0]]
    tokens = [t if t != '\n' else '\\n' for t in tokens]
    
    # Forward pass through the model
    with torch.inference_mode():
        output = model(
            input_ids,
            output_attentions=args.mode == "attention",
            output_hidden_states=args.mode == "hidden_similarity",
        )
        attentions = getattr(output, "attentions", getattr(output, "all_transfer_matrices", None))
        hidden_states = getattr(output, "hidden_states", getattr(output, "all_hidden_states", None))
        if args.mode == "attention":
            if not attentions or any(x is None for x in attentions):
                raise RuntimeError("The loaded model did not return attention tensors.")
            requested_heads = parse_heads(args.heads) if args.heads is not None else None
            heads_to_visualize = select_valid_heads(
                attentions, requested_heads=requested_heads
            )
            layer_count = len(attentions)
            num_heads = attentions[0].shape[1]
            matrices = {
                (i, j): attentions[i][0, j]
                for i, j in heads_to_visualize
            }
        else:
            if hidden_states is None:
                raise RuntimeError("The loaded model did not return hidden states.")
            requested_layers = parse_layers(args.layers) if args.layers is not None else None
            selected_layers = select_valid_layers(
                hidden_states, requested_layers=requested_layers
            )
            matrices = hidden_state_similarity_matrices(
                hidden_states, selected_layers
            )
            heads_to_visualize = []
            layer_count = len(hidden_states)
            num_heads = 1
        choice_ids = [tokenizer.encode(ch, add_special_tokens=False)[0] for ch in choices]
        pred_index = int(output.logits[0, -1, choice_ids].argmax())
        pred = choices[pred_index]
        is_correct = (example['answer'] == pred_index)

    # Visualize the attention heads
    # Use VISUALIZE_OUTPUT_DIR environment variable or default to current directory
    base_dir = args.output_dir or os.environ.get("VISUALIZE_OUTPUT_DIR", ".")
    path_parts = [base_dir, model_name.replace("/", "_")]
    if args.mode != "attention":
        path_parts.append(args.mode)
    path_parts.append('correct' if is_correct else 'wrong')
    path = os.path.join(*path_parts)
    os.makedirs(path, exist_ok=True)
    file = uniform_hash(example["question"]) + ".png"
    file_name = os.path.join(path, file)
    visualization_name = (
        "attention" if args.mode == "attention" else "hidden-state similarity"
    )
    try:
        visualize_attention_heads(
            matrices,
            file_name,
            pred,
            heads_to_visualize,
            model_name=model_name,
            layer_count=layer_count,
            num_heads=num_heads,
            answer=choices[example["answer"]],
            tokens=tokens,
            matrix_kind=args.mode,
        )
        print(f"Saved {visualization_name} visualization to {file_name}")
    except Exception as e:
        print(f"Failed to save {visualization_name} visualization:\n{e}", file=sys.stderr)
        raise
