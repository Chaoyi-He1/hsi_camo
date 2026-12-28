# Segmentation IoU versus number of voltage channels

Data for plotting how well camouflaged objects are segmented from 1, 3, 4, 7, 10, 15 and 20 simulated electrochromic
voltage channels, on the 70 test images (71 objects) of HyperCOD.

| Channels | IoU, predicted boxes | IoU, ground-truth boxes |
|---:|:---:|:---:|
| 1  | 0.457 ± 0.024 | 0.749 ± 0.008 |
| 3  | 0.664 ± 0.032 | 0.826 ± 0.003 |
| 4  | 0.619 ± 0.054 | 0.820 ± 0.003 |
| 7  | 0.657 ± 0.033 | 0.807 ± 0.007 |
| 10 | 0.703 ± 0.007 | 0.813 ± 0.009 |
| 15 | 0.665 ± 0.040 | 0.799 ± 0.013 |
| 20 | 0.668 ± 0.005 | 0.779 ± 0.021 |

Mean ± sample standard deviation over three independently trained detectors, each with its own segmenter.

## Files

| File | Use | Content |
|---|---|---|
| `iou_vs_channels.csv` | **the curve with error bars** | the table above, 4 decimals: `channels`, mean and `sd` of both IoUs |
| `iou_per_detector.csv` | individual points on top of the curve | the three values behind each mean, plus how many of the 71 objects the detector found (box IoU > 0.5) and how many images got no box |
| `iou_per_image.csv` | box / violin plots, other statistics | IoU of every test image for every channel count and detector (1470 rows) |
| `voltages.csv` | which voltages were used | the greedy selection order; **K channels = the first K rows** |

## How the numbers were made

- **Predicted boxes:** the whole pipeline. A YOLO26s detector finds the object, then SAM2.1 (LoRA fine-tuned, box prompt)
  segments it inside the box. An image without any box has IoU 0.
- **Ground-truth boxes:** the same segmenter, given the true box. This isolates segmentation from detection.
- **IoU** is computed per full image at a mask threshold of 0.5, then averaged over the 70 images.
- The detector and the segmenter were retrained for every channel count with identical settings. Only the voltages and the
  number of channels change. The channel readings are simulated from the hyperspectral cubes, without read noise.
- The voltages come from one greedy selection, so every set contains the smaller ones.

## Reading the curve

Difference "10 channels minus K channels", with a 95 % bootstrap interval over test images and detectors:

| K | Predicted boxes | Ground-truth boxes |
|---:|:---:|:---:|
| 1  | +0.245 [+0.150, +0.338] | +0.063 [+0.017, +0.108] |
| 3  | +0.039 [−0.032, +0.114] | −0.013 [−0.038, +0.007] |
| 4  | +0.083 [+0.003, +0.170] | −0.007 [−0.030, +0.012] |
| 7  | +0.046 [−0.009, +0.105] | +0.005 [−0.021, +0.029] |
| 15 | +0.037 [−0.022, +0.103] | +0.013 [−0.013, +0.040] |
| 20 | +0.035 [−0.015, +0.087] | +0.033 [+0.001, +0.072] |

- One channel is clearly not enough. From 3 channels on, IoU is close to a plateau.
- With predicted boxes, 10 channels has the highest mean, but its lead over 3, 7, 15 and 20 channels is within the
  uncertainty, so it should not be called significantly better.
- The training settings were developed at 10 channels and not re-tuned for the other channel counts.

The 10-channel IoU of 0.715 elsewhere in this repository is a different average: one detector with three segmenter seeds. Do
not mix it with the values here.

## Caption draft

> Segmentation IoU of the detection and segmentation pipeline (YOLO26s + SAM2.1) versus the number of greedily selected
> voltage channels, using predicted and ground-truth bounding boxes. Values are mean ± s.d. over three independently trained
> detectors, on 70 HyperCOD test images.
