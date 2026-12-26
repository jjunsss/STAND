# Third-party notices

What this repository takes from other work, where it comes from, and under which license. The code of this repository is under the MIT license in [LICENSE](LICENSE).

## Weight files

Built with DINOv3. All weight files were trained with a frozen [DINOv3](https://github.com/facebookresearch/dinov3) ViT-L/16 as the teacher. They contain no DINOv3 weights. They are distributed under the [DINOv3 License](licenses/DINOv3_LICENSE.md). Terms of the training photos and of the starting weights may apply in addition, see below.

## Network definitions

| Part | Origin | License |
|---|---|---|
| ResNet-12 in `stand_fscil/modeling.py` | [MetaOptNet](https://github.com/kjunelee/MetaOptNet), `models/ResNet12_embedding.py`, by way of [MEL](https://github.com/Legenddddd/MEL), `models/resnet12_encoder.py`. Changes: rewritten, without DropBlock and dropout | [Apache 2.0](licenses/APACHE-2.0.txt) (MetaOptNet), MIT (MEL), text below |
| MLP after the backbone in `stand_fscil/modeling.py` | [MEL](https://github.com/Legenddddd/MEL), `models/mel/Network.py`, rewritten | MIT, text below |
| ResNet-18, ResNet-50, MobileNetV2, ViT-B/16 | [torchvision](https://github.com/pytorch/vision), used as a library | [BSD 3-Clause](https://github.com/pytorch/vision/blob/main/LICENSE) |

## Pretrained weights

Some models started from public weights and were trained further on the base classes of a benchmark. The config of each model names its starting weights under `backbone.initialization`.

| Starting weights | Origin | Terms |
|---|---|---|
| `IMAGENET1K_V1` weights of ResNet-18, ResNet-50 and MobileNetV2 | [torchvision](https://github.com/pytorch/vision#pre-trained-model-license) | torchvision states no separate license for them and points to possible terms of the training data (ImageNet) |
| `vit_base_patch16_224.augreg_in21k_ft_in1k` | [timm](https://huggingface.co/timm/vit_base_patch16_224.augreg_in21k_ft_in1k), originally [google-research/vision_transformer](https://github.com/google-research/vision_transformer) | [Apache 2.0](licenses/APACHE-2.0.txt). Changes: tensors renamed to the torchvision layout, then trained further |

## Class and photo lists

The CSV files in [class_index](class_index/README.md) list each class number, name and first session. The files in `stand_fscil/benchmarks` also include the image paths and labels for each split.

| Benchmark | Origin of the list | License of the origin |
|---|---|---|
| `aircraft`, `cars`, `dogs` | [PFR](https://github.com/zichengpan/PFR). Changes: Aircraft test labels are assigned by class name; in Cars, two file names that each stood for two photos were resolved (four test rows) | no license stated in the repository. The same lists are part of [MEL](https://github.com/Legenddddd/MEL) (MIT) |
| `cub` | [CEC](https://github.com/icoz69/CEC-CVPR2021), with the official test photos | MIT (CEC), text below |
| `miniimagenet` | [CEC](https://github.com/icoz69/CEC-CVPR2021) | MIT, text below |
| `emds7` | made for STAND | own list |
| `aircraft50` | [CLIP-M3](https://github.com/tldoan/CLIP-M3), with the official test photos | no license stated in the repository. The same training photos are listed in [LGSP-Prompt](https://github.com/Jywsuperman/LGSP) and [EXP2](https://github.com/Legenddddd/EXP2) (both MIT) |
| `aircraft50_stand` | made for STAND from the list of `aircraft` | as `aircraft` |

CEC follows the lists of [FSCIL](https://github.com/xyutao/fscil), whose repository states no license.

## Photos

The photos are not included. Each dataset has its own terms, to be read at its source:

| Dataset | Terms |
|---|---|
| FGVC-Aircraft | [non-commercial research only](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/); the photographers keep the copyright |
| EMDS-7 | [described by its authors](https://arxiv.org/abs/2110.07723) as published for non-commercial purposes |
| CUB-200-2011 | [non-commercial research and education only](https://www.vision.caltech.edu/datasets/cub_200_2011/); the authors do not own the photos. The [download record](https://data.caltech.edu/records/65de6-vp158) lists CC BY |
| Stanford Dogs | no license stated on the download page; built from ImageNet photos |
| Stanford Cars, miniImageNet | not verified for this package, because the original pages could not be read; miniImageNet is built from ImageNet photos |

## MIT license of MEL and CEC

```text
Copyright (c) 2025 Li-Jun Zhao (MEL)
Copyright (c) 2021 icoz69 (CEC)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
