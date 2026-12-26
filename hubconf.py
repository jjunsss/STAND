"""torch.hub entry points: torch.hub.load("jjunsss/STAND", "load_model", "aircraft", "ResNet12")"""
import os
import sys

# torch.hub takes this folder off sys.path after loading; the worker processes of a DataLoader still need it
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from stand_fscil import list_models, load_index, load_model  # noqa: E402

dependencies = ["torch", "torchvision", "numpy", "PIL", "safetensors"]
