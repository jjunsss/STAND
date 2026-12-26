<div align="center">

<h1>Teaching Students to Stand on Their Own</h1>

<h3>Distilling Vision Foundation Models for <br>Fine-Grained Few-Shot Class-Incremental Learning</h3>

**Junsu Kim** &nbsp;&middot;&nbsp; **Seungryul Baek**<br>
<sub>Ulsan National Institute of Science and Technology (UNIST)</sub>

[Paper](https://arxiv.org/abs/2611.33749) &nbsp;&middot;&nbsp; [Model zoo](#model-zoo) &nbsp;&middot;&nbsp; [Benchmarks](#benchmarks) &nbsp;&middot;&nbsp; [Results](#results) &nbsp;&middot;&nbsp; [Usage](docs/README.md) &nbsp;&middot;&nbsp; [Citation](#citation)

<br>

<a href="#results"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.png">
  <img src="assets/results-light.png" width="100%" alt="Accuracy after the last session in the paper, STAND against the second best FSCIL method with the same backbone: FGVC-Aircraft ResNet-12 69.23 against 50.06, Stanford Cars ResNet-12 78.26 against 57.61, CUB-200 ResNet-12 65.57 against 54.46, Stanford Dogs ResNet-12 52.76 against 44.06, EMDS-7 ResNet-12 68.39 against 56.92, CIFAR-100 ResNet-12 62.48 against 56.54, miniImageNet ResNet-12 63.37 against 58.47, CUB-200 ResNet-18 (scratch) 48.0 against 43.0, CUB-200 MobileNetV2 69.0 against 61.3, CUB-200 ResNet-50 73.4 against 64.9, CUB-200 ViT-B/16 85.4 against 81.7, FGVC-Aircraft ResNet-50 69.4 against 63.1, FGVC-Aircraft ViT-B/16 71.4 against 67.8, EMDS-7 ResNet-18 76.97 against 71.72">
</picture></a>

</div>

<br>

**STAND** studies fine-grained few-shot class-incremental learning (FSCIL). How can a model learn to recognize new aircraft variants or bird species from just a few photos while retaining what it already knows?

Learning new classes without forgetting the old ones is a long-standing problem. We want to solve it for the networks in real use, from practical ResNets to the ViTs of today.

We share **40 base-session checkpoints** across **8 benchmarks** so researchers can compare incremental methods from the same starting point. Choose a [checkpoint and seed](#model-zoo), [verify its accuracy](docs/README.md#session-0-accuracy) and use the same images, class order and preprocessing for each method.

<br>

## Load a model and its class index

```bash
pip install git+https://github.com/jjunsss/STAND
```

```python
from stand_fscil import load_index, load_model

model = load_model("aircraft", "ResNet12", seed=1)
index = load_index("aircraft", transform=model.transform)
print(index)
```

For FGVC-Aircraft, all methods start with the same 60 classes. Each later session adds five classes with five training images per class.

<!-- print:start -->
```text
aircraft: FGVC-Aircraft, 60 + 8 x (5-way 5-shot)
session  classes  train   test  new classes
      0  0-59      3000   3000  F/A-18, E-195, A340-500, 737-400, A300B4, ...
      1  60-64       25   3250  ATR-72, Tu-134, 767-300, DR-400, F-16A/B
      2  65-69       25   3500  MD-90, DC-3, A330-300, A318, DC-6
      3  70-74       25   3750  777-300, EMB-120, Model B200, ERJ 145, DHC-1
      4  75-79       25   4000  DC-10, A310, A321, A340-200, BAE 146-200
      5  80-84       25   4250  Boeing 717, Fokker 50, BAE-125, Spitfire, ERJ 135
      6  85-89       25   4500  Challenger 600, 737-600, 747-200, DHC-6, Metroliner
      7  90-94       25   4750  A319, Cessna 560, Gulfstream IV, DC-9-30, 747-100
      8  95-99       25   5000  777-200, DHC-8-100, Cessna 172, Cessna 525, 747-300
```
<!-- print:end -->

```python
index.classes[60]                 # "ATR-72"
index.session(1).classes          # [60, 61, 62, 63, 64]
index.session(1).train_items      # the same 25 (path, label) pairs for each method
```

See [Usage](docs/README.md) for loading other backbones, reading images and checking your setup.

<br>

## Model zoo

**Session 0 accuracy (%)** measures how the checkpoint classifies the base test images. Use the number for your seed to [check your setup](docs/training.md#quick-evaluation).

**Click a score to download the weights.** [All 40 session 0 scores (CSV)](docs/session_0.csv)

<!-- models:start -->
### Trained from scratch

<table>
<tr><th nowrap align="left" width="210">Benchmark</th><th nowrap align="left" width="200">Backbone</th><th nowrap align="center" width="85">Seed 1</th><th nowrap align="center" width="85">Seed 2</th><th nowrap align="center" width="85">Seed 3</th><th nowrap align="center" width="80">Input</th><th nowrap align="right" width="85">Size</th></tr>
<tr><td nowrap>&#9992;&#65039;&nbsp; <code>aircraft</code></td><td nowrap><samp>ResNet12</samp></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/aircraft-resnet12-84-seed1.safetensors">85.83</a></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/aircraft-resnet12-84-seed2.safetensors">85.27</a></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/aircraft-resnet12-84-seed3.safetensors">85.13</a></td><td nowrap align="center">84 px</td><td nowrap align="right">52 MB</td></tr>
<tr><td nowrap>&#128663;&nbsp; <code>cars</code></td><td nowrap><samp>ResNet12</samp></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/cars-resnet12-84-seed1.safetensors">95.54</a></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/cars-resnet12-84-seed2.safetensors">95.85</a></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/cars-resnet12-84-seed3.safetensors">95.67</a></td><td nowrap align="center">84 px</td><td nowrap align="right">52 MB</td></tr>
<tr><td nowrap>&#128021;&nbsp; <code>dogs</code></td><td nowrap><samp>ResNet12</samp></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/dogs-resnet12-84-seed1.safetensors">75.08</a></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/dogs-resnet12-84-seed2.safetensors">74.60</a></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/dogs-resnet12-84-seed3.safetensors">74.79</a></td><td nowrap align="center">84 px</td><td nowrap align="right">52 MB</td></tr>
<tr><td nowrap>&#128038;&nbsp; <code>cub</code></td><td nowrap><samp>ResNet12</samp></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/cub-resnet12-224-seed1.safetensors">83.77</a></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/cub-resnet12-224-seed2.safetensors">84.14</a></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/cub-resnet12-224-seed3.safetensors">83.33</a></td><td nowrap align="center">224 px</td><td nowrap align="right">52 MB</td></tr>
<tr><td nowrap>&#128038;&nbsp; <code>cub</code></td><td nowrap><samp>ResNet18-scratch</samp></td><td nowrap align="center"></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/cub-resnet18-scratch-224-seed2.safetensors">73.71</a></td><td nowrap align="center"></td><td nowrap align="center">224 px</td><td nowrap align="right">46 MB</td></tr>
<tr><td nowrap>&#128038;&nbsp; <code>cub</code></td><td nowrap><samp>MobileNetV2-scratch</samp></td><td nowrap align="center"></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/cub-mobilenetv2-scratch-224-seed2.safetensors">72.39</a></td><td nowrap align="center"></td><td nowrap align="center">224 px</td><td nowrap align="right">16 MB</td></tr>
<tr><td nowrap>&#128444;&#65039;&nbsp; <code>miniimagenet</code></td><td nowrap><samp>ResNet12</samp></td><td nowrap align="center"></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/miniimagenet-resnet12-84-seed2.safetensors">86.08</a></td><td nowrap align="center"></td><td nowrap align="center">84 px</td><td nowrap align="right">52 MB</td></tr>
<tr><td nowrap>&#129440;&nbsp; <code>emds7</code></td><td nowrap><samp>ResNet12</samp></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/emds7-resnet12-224-seed1.safetensors">85.79</a></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/emds7-resnet12-224-seed2.safetensors">85.83</a></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/emds7-resnet12-224-seed3.safetensors">85.98</a></td><td nowrap align="center">224 px</td><td nowrap align="right">51 MB</td></tr>
<tr><td nowrap>&#9992;&#65039;&nbsp; <code>aircraft50_stand</code></td><td nowrap><samp>ResNet12</samp></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/aircraft50_stand-resnet12-84-seed1.safetensors">83.24</a></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/aircraft50_stand-resnet12-84-seed2.safetensors">83.40</a></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/aircraft50_stand-resnet12-84-seed3.safetensors">83.28</a></td><td nowrap align="center">84 px</td><td nowrap align="right">52 MB</td></tr>
<tr><td nowrap>&#9992;&#65039;&nbsp; <code>aircraft50_stand</code></td><td nowrap><samp>ResNet12-224</samp></td><td nowrap align="center"></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/aircraft50_stand-resnet12-224-seed2.safetensors">90.08</a></td><td nowrap align="center"></td><td nowrap align="center">224 px</td><td nowrap align="right">52 MB</td></tr>
</table>

### Pretrained on ImageNet

All inputs are 224 px. A single score is for seed 2. Groups of three show seeds 1, 2 and 3 in order.

<table>
<tr><th nowrap align="left" width="210">Benchmark</th><th nowrap align="center" width="150"><samp>ResNet18</samp><br><sub>ImageNet-1k<br>46 MB</sub></th><th nowrap align="center" width="150"><samp>ResNet50</samp><br><sub>ImageNet-1k<br>112 MB</sub></th><th nowrap align="center" width="150"><samp>MobileNetV2</samp><br><sub>ImageNet-1k<br>16 MB</sub></th><th nowrap align="center" width="150"><samp>ViT-B/16</samp><br><sub>ImageNet-21k + 1k<br>346 MB</sub></th></tr>
<tr><td nowrap>&#9992;&#65039;&nbsp; <code>aircraft</code></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/aircraft-resnet18-224-seed2.safetensors">81.33</a></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/aircraft-resnet50-224-seed2.safetensors">85.60</a></td><td nowrap align="center"></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/aircraft-vitb16-224-seed2.safetensors">86.33</a></td></tr>
<tr><td nowrap>&#128663;&nbsp; <code>cars</code></td><td nowrap align="center"></td><td nowrap align="center"></td><td nowrap align="center"></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/cars-vitb16-224-seed2.safetensors">95.74</a></td></tr>
<tr><td nowrap>&#128021;&nbsp; <code>dogs</code></td><td nowrap align="center"></td><td nowrap align="center"></td><td nowrap align="center"></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/dogs-vitb16-224-seed2.safetensors">91.16</a></td></tr>
<tr><td nowrap>&#128038;&nbsp; <code>cub</code></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/cub-resnet18-224-seed2.safetensors">82.49</a></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/cub-resnet50-224-seed2.safetensors">86.31</a></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/cub-mobilenetv2-224-seed2.safetensors">83.68</a></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/cub-vitb16-224-seed2.safetensors">90.34</a></td></tr>
<tr><td nowrap>&#128444;&#65039;&nbsp; <code>miniimagenet</code></td><td nowrap align="center"></td><td nowrap align="center"></td><td nowrap align="center"></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/miniimagenet-vitb16-224-seed2.safetensors">97.95</a></td></tr>
<tr><td nowrap>&#129440;&nbsp; <code>emds7</code></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/emds7-resnet18-224-seed2.safetensors">91.12</a></td><td nowrap align="center"></td><td nowrap align="center"></td><td nowrap align="center"></td></tr>
<tr><td nowrap>&#9992;&#65039;&nbsp; <code>aircraft50</code></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/aircraft50-resnet18-224-seed1.safetensors">61.02</a> / <a href="https://github.com/jjunsss/STAND/releases/download/v1.0/aircraft50-resnet18-224-seed2.safetensors">61.11</a> / <a href="https://github.com/jjunsss/STAND/releases/download/v1.0/aircraft50-resnet18-224-seed3.safetensors">61.73</a></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/aircraft50-resnet50-224-seed2.safetensors">68.09</a></td><td nowrap align="center"></td><td nowrap align="center"><a href="https://github.com/jjunsss/STAND/releases/download/v1.0/aircraft50-vitb16-224-seed1.safetensors">69.26</a> / <a href="https://github.com/jjunsss/STAND/releases/download/v1.0/aircraft50-vitb16-224-seed2.safetensors">69.11</a> / <a href="https://github.com/jjunsss/STAND/releases/download/v1.0/aircraft50-vitb16-224-seed3.safetensors">69.29</a></td></tr>
</table>
<!-- models:end -->

<br>

## Benchmarks

[Dataset downloads](class_index/README.md#photos) &nbsp;&middot;&nbsp; [Training settings](docs/training.md)

<!-- index:start -->
<table>
<tr><th nowrap align="left" width="210">Benchmark</th><th nowrap align="left" width="140">Dataset</th><th nowrap align="left" width="200">Sessions</th><th nowrap align="left" width="110">Class index</th><th nowrap align="left" width="100">Training</th></tr>
<tr><td nowrap>&#9992;&#65039;&nbsp; <code>aircraft</code></td><td nowrap>FGVC-Aircraft</td><td nowrap>60 + 8 &times; (5-way 5-shot)</td><td nowrap><a href="class_index/aircraft.csv">classes</a></td><td nowrap><a href="docs/training.md#aircraft">settings</a></td></tr>
<tr><td nowrap>&#128663;&nbsp; <code>cars</code></td><td nowrap>Stanford Cars</td><td nowrap>106 + 9 &times; (10-way 5-shot)</td><td nowrap><a href="class_index/cars.csv">classes</a></td><td nowrap><a href="docs/training.md#cars">settings</a></td></tr>
<tr><td nowrap>&#128021;&nbsp; <code>dogs</code></td><td nowrap>Stanford Dogs</td><td nowrap>80 + 8 &times; (5-way 5-shot)</td><td nowrap><a href="class_index/dogs.csv">classes</a></td><td nowrap><a href="docs/training.md#dogs">settings</a></td></tr>
<tr><td nowrap>&#128038;&nbsp; <code>cub</code></td><td nowrap>CUB-200-2011</td><td nowrap>100 + 10 &times; (10-way 5-shot)</td><td nowrap><a href="class_index/cub.csv">classes</a></td><td nowrap><a href="docs/training.md#cub">settings</a></td></tr>
<tr><td nowrap>&#128444;&#65039;&nbsp; <code>miniimagenet</code></td><td nowrap>miniImageNet</td><td nowrap>60 + 8 &times; (5-way 5-shot)</td><td nowrap><a href="class_index/miniimagenet.csv">classes</a></td><td nowrap><a href="docs/training.md#miniimagenet">settings</a></td></tr>
<tr><td nowrap>&#129440;&nbsp; <code>emds7</code></td><td nowrap>EMDS-7</td><td nowrap>19 + 5 &times; (3-way 3-shot)</td><td nowrap><a href="class_index/emds7.csv">classes</a></td><td nowrap><a href="docs/training.md#emds7">settings</a></td></tr>
<tr><td nowrap>&#9992;&#65039;&nbsp; <code>aircraft50</code></td><td nowrap>FGVC-Aircraft</td><td nowrap>50 + 10 &times; (5-way 5-shot)</td><td nowrap><a href="class_index/aircraft50.csv">classes</a></td><td nowrap><a href="docs/training.md#aircraft50">settings</a></td></tr>
<tr><td nowrap>&#9992;&#65039;&nbsp; <code>aircraft50_stand</code></td><td nowrap>FGVC-Aircraft</td><td nowrap>50 + 10 &times; (5-way 5-shot)</td><td nowrap><a href="class_index/aircraft50_stand.csv">classes</a></td><td nowrap><a href="docs/training.md#aircraft50_stand">settings</a></td></tr>
</table>
<!-- index:end -->

<br>

## Results

Accuracy across sessions from the [paper](https://arxiv.org/abs/2611.33749).

<!-- figure4:start -->
<p align="center">
<img src="assets/paper/figure4_sessions.png" width="100%" alt="Figure 4 of the paper: accuracy after every session with ResNet-12 on FGVC-Aircraft, Stanford Cars, CUB-200 and Stanford Dogs. STAND is above CLOSER, FACT, DPCL, PFR, PE-Net, MEL and LGF in every session. The paper has no PE-Net result on CUB-200."><br>
<sub><a href="https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/06497.pdf">CLOSER</a>&nbsp;(ECCV&rsquo;24) &middot; <a href="https://doi.org/10.1109/CVPR52688.2022.00884">FACT</a>&nbsp;(CVPR&rsquo;22) &middot; <a href="https://doi.org/10.1109/CVPRF71909.2026.00750">DPCL</a>&nbsp;(CVPR&nbsp;Findings&rsquo;26) &middot; <a href="https://doi.org/10.1016/j.patcog.2024.110686">PFR</a>&nbsp;(PR&rsquo;24) &middot; <a href="https://link.springer.com/chapter/10.1007/978-981-95-4094-5_2">PE-Net</a>&nbsp;(ICONIP&rsquo;25) &middot; <a href="https://papers.neurips.cc/paper_files/paper/2025/hash/376b1b131609e764f687afca832e62b3-Abstract-Conference.html">MEL</a>&nbsp;(NeurIPS&rsquo;25) &middot; <a href="https://link.springer.com/article/10.1007/s13735-026-00409-8">LGF</a>&nbsp;(IJMIR&rsquo;26)</sub>
</p>
<!-- figure4:end -->

Average accuracy (AA, %) with ResNet-12. Expand a dataset to see the comparison.

<!-- paper:start -->
<details><summary><b>FGVC-Aircraft</b>: 76.60</summary>
<br>
<img src="assets/paper/table_s3_aircraft.png" width="100%" alt="Table S3 of the paper: accuracy (%) after every session on FGVC-Aircraft. STAND reaches 69.23 after the last session and 76.60 on average.">
</details>

<details><summary><b>Stanford Cars</b>: 85.57</summary>
<br>
<img src="assets/paper/table_s5_cars.png" width="100%" alt="Table S5 of the paper: accuracy (%) after every session on Stanford Cars. STAND reaches 78.26 after the last session and 85.57 on average.">
</details>

<details><summary><b>CUB-200</b>: 72.44</summary>
<br>
<img src="assets/paper/table_s4_cub.png" width="100%" alt="Table S4 of the paper: accuracy (%) after every session on CUB-200. STAND reaches 65.57 after the last session and 72.44 on average.">
</details>

<details><summary><b>Stanford Dogs</b>: 61.74</summary>
<br>
<img src="assets/paper/table_s6_dogs.png" width="100%" alt="Table S6 of the paper: accuracy (%) after every session on Stanford Dogs. STAND reaches 52.76 after the last session and 61.74 on average.">
</details>

<details><summary><b>EMDS-7</b>: 77.99, <b>CIFAR-100</b>: 72.08, <b>miniImageNet</b>: 72.54</summary>
<br>
<p align="center">
<img src="assets/paper/table7_emds7.png" width="660" alt="Table 7 of the paper: EMDS-7. STAND with ResNet-12 reaches 68.39 after the last session and 77.99 on average."><br>
<sub><a href="https://doi.org/10.1016/j.patcog.2024.110686">PFR</a>&nbsp;(PR&rsquo;24) &middot; <a href="https://papers.neurips.cc/paper_files/paper/2025/hash/376b1b131609e764f687afca832e62b3-Abstract-Conference.html">MEL</a>&nbsp;(NeurIPS&rsquo;25) &middot; <a href="https://link.springer.com/article/10.1007/s13735-026-00409-8">LGF</a>&nbsp;(IJMIR&rsquo;26) &middot; <a href="https://doi.org/10.1109/CVPR52688.2022.00884">FACT</a>&nbsp;(CVPR&rsquo;22) &middot; <a href="https://doi.org/10.1109/CVPR52729.2023.02316">SAVC</a>&nbsp;(CVPR&rsquo;23) &middot; <a href="https://doi.org/10.1609/aaai.v39i17.34020">ADBS</a>&nbsp;(AAAI&rsquo;25)</sub>
</p>
<p align="center">
<img src="assets/paper/table6_standard.png" width="660" alt="Table 6 of the paper: CIFAR-100 and miniImageNet with ResNet-12. STAND reaches 62.48 and 63.37 after the last session, 72.08 and 72.54 on average."><br>
<sub><a href="https://doi.org/10.1609/aaai.v39i17.34020">ADBS</a>&nbsp;(AAAI&rsquo;25) &middot; <a href="https://doi.org/10.1109/CVPRF71909.2026.00750">DPCL</a>&nbsp;(CVPR&nbsp;Findings&rsquo;26) &middot; <a href="https://doi.org/10.1016/j.patcog.2024.110686">PFR</a>&nbsp;(PR&rsquo;24) &middot; <a href="https://papers.neurips.cc/paper_files/paper/2025/hash/376b1b131609e764f687afca832e62b3-Abstract-Conference.html">MEL</a>&nbsp;(NeurIPS&rsquo;25)</sub>
</p>
</details>

<details><summary><b>Other backbones</b>: ResNet-18, MobileNetV2, ResNet-50, ViT-B/16</summary>
<br>
<p align="center">
<img src="assets/paper/figure5_backbones.png" width="100%" alt="Figure 5 of the paper: accuracy after the last session and average accuracy with ResNet-18, MobileNetV2, ResNet-50 and ViT-B/16 on CUB-200, and with ResNet-50 and ViT-B/16 on FGVC-Aircraft. STAND is the highest with every backbone."><br>
<sub><a href="https://doi.org/10.1016/j.patcog.2024.110686">PFR</a>&nbsp;(PR&rsquo;24) &middot; <a href="https://doi.org/10.1609/aaai.v39i17.34020">ADBS</a>&nbsp;(AAAI&rsquo;25) &middot; <a href="https://papers.neurips.cc/paper_files/paper/2025/hash/376b1b131609e764f687afca832e62b3-Abstract-Conference.html">MEL</a>&nbsp;(NeurIPS&rsquo;25) &middot; <a href="https://link.springer.com/article/10.1007/s13735-026-00409-8">LGF</a>&nbsp;(IJMIR&rsquo;26) &middot; <a href="https://doi.org/10.1109/CVPR52729.2023.02316">SAVC</a>&nbsp;(CVPR&rsquo;23) &middot; <a href="https://doi.org/10.1109/CVPR52733.2024.02254">PriViLege</a>&nbsp;(CVPR&rsquo;24)</sub>
</p>
</details>
<!-- paper:end -->

<sub>AA averages accuracy over all sessions. Acc., Base and Inc. report final-session accuracy on all classes, base classes and new classes, respectively.</sub>

<br>

## Citation

```bibtex
@misc{kim2026teachingstudentsstandown,
  title={Teaching Students to Stand on Their Own: Distilling Vision Foundation Models
         for Fine-Grained Few-Shot Class-Incremental Learning},
  author={Junsu Kim and Seungryul Baek},
  year={2026},
  eprint={2611.33749},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2611.33749},
}
```

<br>

## Acknowledgements

We thank the authors of [DINOv3](https://github.com/facebookresearch/dinov3), [MEL](https://github.com/Legenddddd/MEL), [MetaOptNet](https://github.com/kjunelee/MetaOptNet), [CEC](https://github.com/icoz69/CEC-CVPR2021), [PFR](https://github.com/zichengpan/PFR), [CLIP-M3](https://github.com/tldoan/CLIP-M3), [torchvision](https://github.com/pytorch/vision) and [timm](https://github.com/huggingface/pytorch-image-models). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
