"""List, configure and load the released models."""
import json
from pathlib import Path

import torch
from safetensors import safe_open

from .data import evaluation_transform, load_index, plain
from .modeling import StandModel

CONFIGS = Path(__file__).parent / "configs"
RELEASE = "https://github.com/jjunsss/STAND/releases/download/v1.1/"


def list_models():
    """All released models as {benchmark: [backbone, ...]}, the two names that load_model takes."""
    models = {}
    for config in _configs():
        models.setdefault(config["benchmark"], []).append(config["backbone"]["name"])
    return models


def load_config(benchmark, backbone):
    """Load input preprocessing, key training settings and session 0 accuracy for each seed."""
    for config in _configs():
        if (plain(config["benchmark"]), plain(config["backbone"]["name"])) == (plain(benchmark), plain(backbone)):
            return config
    for name, backbones in list_models().items():
        if plain(name) == plain(benchmark):
            raise ValueError(f"{name} has no backbone {backbone!r}; choose from {', '.join(backbones)}")
    raise ValueError(f"unknown benchmark {benchmark!r}; choose from {', '.join(list_models())}")


def load_model(benchmark, backbone, seed=None, weights=None):
    """Load a released base model with the prototypes of its base classes, frozen and in eval mode, on the CPU.

    benchmark, backbone: names as in list_models(), for example "aircraft" and "ViT-B/16". Case and punctuation do not
        matter: "vitb16" is the same backbone.
    seed: which training seed to load; None takes config["default_seed"].
    weights: path of a .safetensors file that you downloaded yourself. None downloads the file once and keeps it in the
        torch.hub folder.

    The model has the attributes config, classes (names of the base classes), feature_dim, head and transform. transform
    turns a PIL image into the input tensor of the model.
    """
    config = load_config(benchmark, backbone)
    name = config["name"]
    seed = config["default_seed"] if seed is None else seed
    if seed not in config["seeds"]:
        raise ValueError(f"{name} has seeds {config['seeds']}, not {seed!r}")
    if weights is None:
        weights = _download(**config["weights"][str(seed)])

    with safe_open(weights, framework="pt") as file:
        content = file.metadata() or {}
        if (content.get("model"), content.get("seed")) != (name, str(seed)):
            raise ValueError(f"{weights} holds {content.get('model')} seed {content.get('seed')}, "
                             f"not {name} seed {seed}")
        tensors = {key: file.get_tensor(key) for key in file.keys()}

    model = StandModel(config)
    model.load_state_dict(tensors, strict=True)
    model.transform = evaluation_transform(**config["input"]["evaluation"])
    model.classes = load_index(config["benchmark"]).classes[:len(model.head)]
    return model.eval().requires_grad_(False)


def _configs():
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(CONFIGS.glob("*.json"))]


def _download(file, sha256):
    path = Path(torch.hub.get_dir()) / "checkpoints" / f"{sha256[:12]}-{file}"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(RELEASE + file, str(path), hash_prefix=sha256)
    return path
