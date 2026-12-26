# Class index

Each CSV lists class labels, names and first sessions. Use [`load_index`](../docs/README.md#benchmark-protocol) for the training and test images in each session.

<!-- benchmarks:start -->
<table>
<tr><th nowrap align="left">Class index</th><th nowrap align="left">Dataset</th><th nowrap align="left">Sessions</th><th nowrap align="right">Base photos</th><th nowrap align="right">Test photos</th></tr>
<tr><td nowrap><a href="aircraft.csv"><code>aircraft</code></a></td><td nowrap>FGVC-Aircraft</td><td nowrap>60 + 8 &times; (5-way 5-shot)</td><td nowrap align="right">3000</td><td nowrap align="right">5000</td></tr>
<tr><td nowrap><a href="cars.csv"><code>cars</code></a></td><td nowrap>Stanford Cars</td><td nowrap>106 + 9 &times; (10-way 5-shot)</td><td nowrap align="right">4240</td><td nowrap align="right">11495</td></tr>
<tr><td nowrap><a href="dogs.csv"><code>dogs</code></a></td><td nowrap>Stanford Dogs</td><td nowrap>80 + 8 &times; (5-way 5-shot)</td><td nowrap align="right">8000</td><td nowrap align="right">12380</td></tr>
<tr><td nowrap><a href="cub.csv"><code>cub</code></a></td><td nowrap>CUB-200-2011</td><td nowrap>100 + 10 &times; (10-way 5-shot)</td><td nowrap align="right">3000</td><td nowrap align="right">5794</td></tr>
<tr><td nowrap><a href="miniimagenet.csv"><code>miniimagenet</code></a></td><td nowrap>miniImageNet</td><td nowrap>60 + 8 &times; (5-way 5-shot)</td><td nowrap align="right">30000</td><td nowrap align="right">10000</td></tr>
<tr><td nowrap><a href="emds7.csv"><code>emds7</code></a></td><td nowrap>EMDS-7</td><td nowrap>19 + 5 &times; (3-way 3-shot)</td><td nowrap align="right">380</td><td nowrap align="right">965</td></tr>
<tr><td nowrap><a href="aircraft50.csv"><code>aircraft50</code></a></td><td nowrap>FGVC-Aircraft</td><td nowrap>50 + 10 &times; (5-way 5-shot)</td><td nowrap align="right">1667</td><td nowrap align="right">3333</td></tr>
<tr><td nowrap><a href="aircraft50_stand.csv"><code>aircraft50_stand</code></a></td><td nowrap>FGVC-Aircraft</td><td nowrap>50 + 10 &times; (5-way 5-shot)</td><td nowrap align="right">2500</td><td nowrap align="right">5000</td></tr>
</table>
<!-- benchmarks:end -->

**Aircraft splits.** Match the checkpoint to its split. Some training images in `aircraft` are test images in `aircraft50` and vice versa. The `aircraft50_stand` split keeps the class order and test images of `aircraft` and starts with 50 classes.

## Photos

Set `root` to the folder containing the paths below.

<table>
<tr><th nowrap align="left">Download</th><th nowrap align="left"><samp>root</samp> is the folder that holds</th></tr>
<tr><td nowrap><a href="https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/">FGVC-Aircraft</a></td><td nowrap><samp>data/images/</samp></td></tr>
<tr><td nowrap><a href="https://github.com/jhpohovey/StanfordCars-Dataset">Stanford Cars</a><br><sub>a copy, the original page is offline</sub></td><td nowrap><samp>cars_train/</samp> and <samp>cars_test/</samp></td></tr>
<tr><td nowrap><a href="http://vision.stanford.edu/aditya86/ImageNetDogs/">Stanford Dogs</a></td><td nowrap><samp>Images/</samp></td></tr>
<tr><td nowrap><a href="https://data.caltech.edu/records/65de6-vp158">CUB-200-2011</a></td><td nowrap><samp>CUB_200_2011/</samp></td></tr>
<tr><td nowrap><a href="https://github.com/icoz69/CEC-CVPR2021">miniImageNet</a><br><sub>linked in the README of CEC</sub></td><td nowrap><samp>miniimagenet/</samp></td></tr>
<tr><td nowrap><a href="https://figshare.com/articles/dataset/EMDS-7_DataSet/16869571">EMDS-7</a></td><td nowrap><samp>EMDS7/</samp></td></tr>
</table>

The FGVC-Aircraft scores use the original images, including the bottom banner.
