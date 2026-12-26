# Credits and licenses

- We adapted ResNet-12 from [MetaOptNet](https://github.com/kjunelee/MetaOptNet) ([Apache 2.0](APACHE-2.0.txt)) via [MEL](https://github.com/Legenddddd/MEL), omitting DropBlock and dropout. We also adapted the MLP from MEL.
- The CUB and miniImageNet splits follow [CEC](https://github.com/icoz69/CEC-CVPR2021). The fine-grained splits draw on [PFR](https://github.com/zichengpan/PFR) and [CLIP-M3](https://github.com/tldoan/CLIP-M3). We matched Aircraft labels by class name and resolved two ambiguous Cars filenames.
- The pretrained backbones use [torchvision](https://github.com/pytorch/vision) or [timm](https://huggingface.co/timm/vit_base_patch16_224.augreg_in21k_ft_in1k) weights. For ViT-B/16 we renamed the tensors to match torchvision and fine-tuned the model ([Apache 2.0](APACHE-2.0.txt)).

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
