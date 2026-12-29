# RGB versus three voltage channels (ECHE-3)

Detection AP50 and segmentation IoU of the same pipeline with two different three-channel inputs, on the 70 test images (71
objects) of HyperCOD:

- **RGB:** the camera images that come with the dataset (`RGB/<id>.jpg`), used for **both** detection and segmentation.
- **ECHE-3:** three simulated electrochromic voltage channels at 1.75, −0.44 and 1.36 V, the first three of the greedy selection.

| Input | Detection AP50 | IoU, predicted boxes | IoU, ground-truth boxes |
|---|:---:|:---:|:---:|
| RGB    | 0.518 ± 0.028 | 0.557 ± 0.019 | 0.781 ± 0.010 |
| ECHE-3 | 0.656 ± 0.087 | 0.664 ± 0.032 | 0.826 ± 0.003 |

Mean ± sample standard deviation over three independently trained detectors (training seeds 42, 1, 2), each with its own
segmenter. All three columns come from the same detectors, trained with the final recipe (below).

## Detection AP50 at 3 and 10 channels

| Input | Channels | Detection AP50 |
|---|:---:|:---:|
| RGB     | 3  | 0.518 ± 0.028 |
| ECHE-3  | 3  | 0.656 ± 0.087 |
| PCA-10  | 10 | 0.567 ± 0.059 |
| ECHE-10 | 10 | 0.742 ± 0.013 |

All four use the final recipe and three detectors (seeds 42, 1, 2), so they can share one plot. PCA-10 is the hyperspectral
image (133 bands) reduced to its first ten principal components. ECHE-10 is the first ten voltages of the greedy selection;
these are the detectors behind the 10-channel point of `../channel_count`.

ECHE-10 − PCA-10, with a 95 % interval over test images: seed 42 +0.157 [+0.057, +0.260]; seed 1 +0.227 [+0.116, +0.343];
seed 2 +0.139 [+0.054, +0.221].

The older single-seed values 0.519 (PCA-10) and 0.739 (ECHE-10) come from the reference recipe. The three ECHE-10 seeds of that
recipe average 0.711 ± 0.027. Do not mix them with the table above.

## Files

| File | Content |
|---|---|
| `summary.csv` | the first table (RGB and ECHE-3), 4 decimals |
| `ap50_summary.csv` | the four AP50 values at 3 and 10 channels, 4 decimals |
| `ap50_per_checkpoint.csv` | AP50 at epochs 59, 69, 79, 89 and 99 and their mean, for every detector and both training recipes |
| `iou_per_detector.csv` | IoU of each detector, plus how many of the 71 objects it found (box IoU > 0.5) and how many images got no box |
| `iou_per_image.csv` | IoU of every test image for each input and detector (420 rows). The ECHE-3 rows are the 3-channel rows of `../channel_count/iou_per_image.csv` |

## Two training recipes for the detector

Compare inputs only within one recipe.

| Recipe | Seed | RGB AP50 | ECHE-3 AP50 | ECHE-3 − RGB, 95 % interval over test images |
|---|:---:|:---:|:---:|:---:|
| reference | 42 | 0.497 | 0.567 | +0.070 [−0.040, +0.168] |
| final | 42 | 0.502 | 0.556 | +0.053 [−0.064, +0.168] |
| final | 1  | 0.502 | 0.707 | +0.205 [+0.088, +0.317] |
| final | 2  | 0.551 | 0.707 | +0.156 [+0.036, +0.268] |

- **Reference recipe:** no scale, gain or tilt augmentation and no weight averaging. It gave the RGB AP50 of 0.497 reported
  elsewhere in this repository. Re-evaluated here it is 0.4974; the earlier evaluation gave 0.4971.
- **Final recipe:** adds scale, gain and tilt augmentation and an exponential moving average of the weights. All IoU values
  here use these detectors.
- With seed 42 alone the AP50 difference is within the uncertainty in both recipes, and ECHE-3 varies by 0.15 between seeds.
  The three-seed mean is the safer number to plot.

## How the numbers were made

- **AP50** (YOLO26s detector) is the mean over the five checkpoints. No checkpoint is picked.
- **Predicted boxes:** the whole pipeline. The detector (epoch 99) finds the object, then SAM2.1 (LoRA fine-tuned, box prompt)
  segments it inside the box. An image without any box has IoU 0.
- **Ground-truth boxes:** the same segmenter, given the true box.
- **IoU** is computed per full image at a mask threshold of 0.5, then averaged over the 70 images.
- Detector and segmenter were trained with identical settings for both inputs. Only the input images differ. The ECHE-3
  readings are simulated from the hyperspectral cubes, without read noise. The final recipe was developed on 10 voltage
  channels and not re-tuned for the other inputs.
- IoU difference, ECHE-3 − RGB, with a 95 % bootstrap interval over test images and detectors: predicted boxes +0.107
  [+0.013, +0.199]; ground-truth boxes +0.045 [+0.014, +0.077].
