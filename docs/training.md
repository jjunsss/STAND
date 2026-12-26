# Base-session training

We include key parts of the base-session training recipe for each model. Select a backbone to view its settings.

[Quick evaluation](#quick-evaluation) | [Model zoo](../README.md#model-zoo)

LR is the learning rate. The MLP is the small network added after the backbone.

<!-- settings:start -->
## aircraft

<table>
<tr><th nowrap align="left" width="190">Backbone</th><th nowrap align="left" width="115">Optimizer</th><th nowrap align="right" width="135">Backbone LR</th><th nowrap align="right" width="105">MLP LR</th><th nowrap align="right" width="100">Epochs</th><th nowrap align="left" width="155">Schedule</th></tr>
<tr><td nowrap><a href="../stand_fscil/configs/aircraft-resnet12-84.json"><samp>ResNet12</samp></a></td><td nowrap align="left">SGD</td><td nowrap align="right">0.3</td><td nowrap align="right">0.3</td><td nowrap align="right">400</td><td nowrap align="left">cosine</td></tr>
<tr><td nowrap><a href="../stand_fscil/configs/aircraft-resnet18-224.json"><samp>ResNet18</samp></a></td><td nowrap align="left">SGD</td><td nowrap align="right">0.004</td><td nowrap align="right">0.02</td><td nowrap align="right">60</td><td nowrap align="left">cosine</td></tr>
<tr><td nowrap><a href="../stand_fscil/configs/aircraft-resnet50-224.json"><samp>ResNet50</samp></a></td><td nowrap align="left">SGD</td><td nowrap align="right">0.002</td><td nowrap align="right">0.02</td><td nowrap align="right">50 of 60</td><td nowrap align="left">cosine</td></tr>
<tr><td nowrap><a href="../stand_fscil/configs/aircraft-vitb16-224.json"><samp>ViT-B/16</samp></a></td><td nowrap align="left">AdamW</td><td nowrap align="right">0.0001</td><td nowrap align="right">0.001</td><td nowrap align="right">30</td><td nowrap align="left">cosine</td></tr>
</table>

## cars

<table>
<tr><th nowrap align="left" width="190">Backbone</th><th nowrap align="left" width="115">Optimizer</th><th nowrap align="right" width="135">Backbone LR</th><th nowrap align="right" width="105">MLP LR</th><th nowrap align="right" width="100">Epochs</th><th nowrap align="left" width="155">Schedule</th></tr>
<tr><td nowrap><a href="../stand_fscil/configs/cars-resnet12-84.json"><samp>ResNet12</samp></a></td><td nowrap align="left">SGD</td><td nowrap align="right">0.3</td><td nowrap align="right">0.3</td><td nowrap align="right">400</td><td nowrap align="left">cosine</td></tr>
<tr><td nowrap><a href="../stand_fscil/configs/cars-vitb16-224.json"><samp>ViT-B/16</samp></a></td><td nowrap align="left">AdamW</td><td nowrap align="right">0.0001</td><td nowrap align="right">0.001</td><td nowrap align="right">30</td><td nowrap align="left">cosine</td></tr>
</table>

## dogs

<table>
<tr><th nowrap align="left" width="190">Backbone</th><th nowrap align="left" width="115">Optimizer</th><th nowrap align="right" width="135">Backbone LR</th><th nowrap align="right" width="105">MLP LR</th><th nowrap align="right" width="100">Epochs</th><th nowrap align="left" width="155">Schedule</th></tr>
<tr><td nowrap><a href="../stand_fscil/configs/dogs-resnet12-84.json"><samp>ResNet12</samp></a></td><td nowrap align="left">SGD</td><td nowrap align="right">0.3</td><td nowrap align="right">0.3</td><td nowrap align="right">400</td><td nowrap align="left">cosine</td></tr>
<tr><td nowrap><a href="../stand_fscil/configs/dogs-vitb16-224.json"><samp>ViT-B/16</samp></a></td><td nowrap align="left">AdamW</td><td nowrap align="right">0.0001</td><td nowrap align="right">0.001</td><td nowrap align="right">30</td><td nowrap align="left">cosine</td></tr>
</table>

## cub

<table>
<tr><th nowrap align="left" width="190">Backbone</th><th nowrap align="left" width="115">Optimizer</th><th nowrap align="right" width="135">Backbone LR</th><th nowrap align="right" width="105">MLP LR</th><th nowrap align="right" width="100">Epochs</th><th nowrap align="left" width="155">Schedule</th></tr>
<tr><td nowrap><a href="../stand_fscil/configs/cub-resnet12-224.json"><samp>ResNet12</samp></a></td><td nowrap align="left">SGD</td><td nowrap align="right">0.3</td><td nowrap align="right">0.3</td><td nowrap align="right">400</td><td nowrap align="left">cosine</td></tr>
<tr><td nowrap><a href="../stand_fscil/configs/cub-resnet18-224.json"><samp>ResNet18</samp></a></td><td nowrap align="left">SGD</td><td nowrap align="right">0.002</td><td nowrap align="right">0.02</td><td nowrap align="right">40 of 60</td><td nowrap align="left">cosine</td></tr>
<tr><td nowrap><a href="../stand_fscil/configs/cub-resnet18-scratch-224.json"><samp>ResNet18-scratch</samp></a></td><td nowrap align="left">SGD</td><td nowrap align="right">0.1</td><td nowrap align="right">0.1</td><td nowrap align="right">400</td><td nowrap align="left">warm-up, cosine</td></tr>
<tr><td nowrap><a href="../stand_fscil/configs/cub-resnet50-224.json"><samp>ResNet50</samp></a></td><td nowrap align="left">SGD</td><td nowrap align="right">0.002</td><td nowrap align="right">0.02</td><td nowrap align="right">40 of 60</td><td nowrap align="left">cosine</td></tr>
<tr><td nowrap><a href="../stand_fscil/configs/cub-mobilenetv2-224.json"><samp>MobileNetV2</samp></a></td><td nowrap align="left">SGD</td><td nowrap align="right">0.002</td><td nowrap align="right">0.02</td><td nowrap align="right">40 of 60</td><td nowrap align="left">cosine</td></tr>
<tr><td nowrap><a href="../stand_fscil/configs/cub-mobilenetv2-scratch-224.json"><samp>MobileNetV2-scratch</samp></a></td><td nowrap align="left">AdamW</td><td nowrap align="right">0.001</td><td nowrap align="right">0.001</td><td nowrap align="right">400</td><td nowrap align="left">warm-up, cosine</td></tr>
<tr><td nowrap><a href="../stand_fscil/configs/cub-vitb16-224.json"><samp>ViT-B/16</samp></a></td><td nowrap align="left">AdamW</td><td nowrap align="right">0.0001</td><td nowrap align="right">0.001</td><td nowrap align="right">40 of 60</td><td nowrap align="left">cosine</td></tr>
</table>

## miniimagenet

<table>
<tr><th nowrap align="left" width="190">Backbone</th><th nowrap align="left" width="115">Optimizer</th><th nowrap align="right" width="135">Backbone LR</th><th nowrap align="right" width="105">MLP LR</th><th nowrap align="right" width="100">Epochs</th><th nowrap align="left" width="155">Schedule</th></tr>
<tr><td nowrap><a href="../stand_fscil/configs/miniimagenet-resnet12-84.json"><samp>ResNet12</samp></a></td><td nowrap align="left">SGD</td><td nowrap align="right">0.3</td><td nowrap align="right">0.3</td><td nowrap align="right">400</td><td nowrap align="left">cosine</td></tr>
<tr><td nowrap><a href="../stand_fscil/configs/miniimagenet-vitb16-224.json"><samp>ViT-B/16</samp></a></td><td nowrap align="left">AdamW</td><td nowrap align="right">0.00002</td><td nowrap align="right">0.0002</td><td nowrap align="right">1</td><td nowrap align="left">constant</td></tr>
</table>

## emds7

<table>
<tr><th nowrap align="left" width="190">Backbone</th><th nowrap align="left" width="115">Optimizer</th><th nowrap align="right" width="135">Backbone LR</th><th nowrap align="right" width="105">MLP LR</th><th nowrap align="right" width="100">Epochs</th><th nowrap align="left" width="155">Schedule</th></tr>
<tr><td nowrap><a href="../stand_fscil/configs/emds7-resnet12-224.json"><samp>ResNet12</samp></a></td><td nowrap align="left">SGD</td><td nowrap align="right">0.3</td><td nowrap align="right">0.3</td><td nowrap align="right">400</td><td nowrap align="left">cosine</td></tr>
<tr><td nowrap><a href="../stand_fscil/configs/emds7-resnet18-224.json"><samp>ResNet18</samp></a></td><td nowrap align="left">SGD</td><td nowrap align="right">0.002</td><td nowrap align="right">0.02</td><td nowrap align="right">60</td><td nowrap align="left">cosine</td></tr>
</table>

## aircraft50

<table>
<tr><th nowrap align="left" width="190">Backbone</th><th nowrap align="left" width="115">Optimizer</th><th nowrap align="right" width="135">Backbone LR</th><th nowrap align="right" width="105">MLP LR</th><th nowrap align="right" width="100">Epochs</th><th nowrap align="left" width="155">Schedule</th></tr>
<tr><td nowrap><a href="../stand_fscil/configs/aircraft50-resnet18-224.json"><samp>ResNet18</samp></a></td><td nowrap align="left">SGD</td><td nowrap align="right">0.002</td><td nowrap align="right">0.02</td><td nowrap align="right">60</td><td nowrap align="left">cosine</td></tr>
<tr><td nowrap><a href="../stand_fscil/configs/aircraft50-resnet50-224.json"><samp>ResNet50</samp></a></td><td nowrap align="left">SGD</td><td nowrap align="right">0.002</td><td nowrap align="right">0.02</td><td nowrap align="right">50 of 60</td><td nowrap align="left">cosine</td></tr>
<tr><td nowrap><a href="../stand_fscil/configs/aircraft50-vitb16-224.json"><samp>ViT-B/16</samp></a></td><td nowrap align="left">AdamW</td><td nowrap align="right">0.0001</td><td nowrap align="right">0.001</td><td nowrap align="right">30</td><td nowrap align="left">cosine</td></tr>
</table>

## aircraft50_stand

<table>
<tr><th nowrap align="left" width="190">Backbone</th><th nowrap align="left" width="115">Optimizer</th><th nowrap align="right" width="135">Backbone LR</th><th nowrap align="right" width="105">MLP LR</th><th nowrap align="right" width="100">Epochs</th><th nowrap align="left" width="155">Schedule</th></tr>
<tr><td nowrap><a href="../stand_fscil/configs/aircraft50_stand-resnet12-84.json"><samp>ResNet12</samp></a></td><td nowrap align="left">SGD</td><td nowrap align="right">0.3</td><td nowrap align="right">0.3</td><td nowrap align="right">400</td><td nowrap align="left">cosine</td></tr>
<tr><td nowrap><a href="../stand_fscil/configs/aircraft50_stand-resnet12-224.json"><samp>ResNet12-224</samp></a></td><td nowrap align="left">SGD</td><td nowrap align="right">0.3</td><td nowrap align="right">0.3</td><td nowrap align="right">400</td><td nowrap align="left">cosine</td></tr>
</table>
<!-- settings:end -->

## Quick evaluation

Use the **Benchmark** name from either [model zoo](../README.md#model-zoo) table. Pick a backbone and seed with a listed score, then set `root` to your [dataset folder](../class_index/README.md#photos).

```python
from stand_fscil import base_accuracy, load_index, load_model

benchmark, root = "aircraft", "fgvc-aircraft-2013b"  # contains data/images/
# benchmark, root = "cars", "stanford_cars"          # cars_train/ and cars_test/
# benchmark, root = "dogs", "stanford_dogs"          # Images/
# benchmark, root = "cub", "birds"                   # CUB_200_2011/

backbone, seed = "ResNet12", 1      # trained from scratch
# backbone, seed = "ViT-B/16", 2    # pretrained on ImageNet

model = load_model(benchmark, backbone, seed=seed)
index = load_index(benchmark, root=root)
print(f"{base_accuracy(model, index):.2f}%")  # 85.83% for aircraft, ResNet12, seed 1
```
