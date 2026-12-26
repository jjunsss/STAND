# Using a base checkpoint

[Session 0 accuracy](#session-0-accuracy) | [Images and features](#images-and-features) | [Benchmark protocol](#benchmark-protocol) | [Base-session settings](training.md)

Choose a benchmark, backbone and seed from the [model zoo](../README.md#model-zoo). Keep all three fixed when comparing methods. The seed selects a checkpoint. The benchmark fixes the class order, training images and test images for every session.

## Session 0 accuracy

See the [session 0 scores (CSV)](session_0.csv) for the accuracy and split sizes of every checkpoint. You can also look up a score without downloading any weights or images.

```python
from stand_fscil import load_config

config = load_config("aircraft", "ResNet12")
print(config["session_0_accuracy"]["1"])  # seed 1, 85.83%
```

To [evaluate the checkpoint](training.md#quick-evaluation), use `base_accuracy`. It fits the classifier on the base training images and scores it on the base test images.

### Choose another checkpoint

`list_models()` maps each benchmark name, such as `aircraft`, `cars` or `dogs`, to its available backbones. Each call to `load_model` downloads the requested checkpoint once and caches it in Torch Hub.

```python
from stand_fscil import list_models, load_model

print(list_models())
model = load_model("aircraft", "ViT-B/16")
model = load_model("cub", "ResNet12")
model = load_model("aircraft", "ResNet12", seed=2)
```

Without `seed`, the loader selects the first available seed for that model. To use a file you downloaded yourself, pass its path.

```python
model = load_model("aircraft", "ResNet12", seed=1,
                   weights="aircraft-resnet12-84-seed1.safetensors")
```

### PyTorch Hub

With PyTorch, torchvision and safetensors installed, you can load a model directly from GitHub.

```python
import torch

model = torch.hub.load("jjunsss/STAND:v1.1", "load_model", "aircraft", "ResNet12",
                       seed=1, trust_repo=True)
```

## Images and features

Use `model.transform` to prepare a photo for the chosen checkpoint.

```python
from PIL import Image
from stand_fscil import load_model

model = load_model("aircraft", "ResNet12", seed=1)
with Image.open("photo.jpg") as photo:
    images = model.transform(photo)[None]    # [1, 3, 84, 84]

features = model(images)                    # [1, 640]
labels = model.predict(images)              # predictions among the 60 base classes
print(model.classes[labels[0]])
```

| Call | What you get |
|---|---|
| `model.config["input"]["evaluation"]` | Exact preprocessing parameters |
| `model(images)` | One feature vector per image |
| `model.head(features)` | Cosine similarities to the stored base prototypes |
| `model.head.prototypes` | One row per base class |
| `model.classes` | Base class names in label order |

## Benchmark protocol

Each benchmark provides fixed lists of image paths and labels. Use the same benchmark as the checkpoint. The [Aircraft splits](../class_index/README.md) share the same class order and test images. Use `aircraft` for 60 base classes or `aircraft50` for 50.

```python
from stand_fscil import load_index, load_model

model = load_model("aircraft", "ResNet12", seed=1)
index = load_index("aircraft", root="fgvc-aircraft-2013b", transform=model.transform)
session = index.session(1)
print(session.classes)                       # [60, 61, 62, 63, 64]
print(len(session.train), len(session.test)) # 25 3250
image, label = session.train[0]               # already preprocessed
```

Use `session.train` for the new classes and `session.test` for all classes seen so far.

To score your predictions, call `stand_fscil.evaluate(predictions, index)` with one sequence of integer labels per session, starting at session 0. Each sequence follows the order of `session.test`. The function returns per-session accuracy, its average (`AA`), final accuracy (`Last`) and final accuracy on the base and new classes (`Base` and `Inc`). The last two use the fraction of correct predictions in each subset. All scores are percentages.
