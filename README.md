# CSJSCC

This repository contains part of the code for the paper
“Computation-Scalable Deep Joint Source–Channel Coding With Joint Model
Complexity Selection and Resource Allocation for Heterogeneous Users.”
The full code will be released after the paper is accepted for publication.

Computation-scalable deep joint source–channel coding for image transmission.
The Swin Transformer encoder and decoder share weights across width settings
within each component. Their widths can be selected independently from
`0.25, 0.5, 0.75, 1.0`, yielding four symmetric and twelve asymmetric
combinations. All combinations for a checkpoint use the same channel bottleneck
dimension `C`.

This repository covers the image codec and its three-stage training and
evaluation.

## Data

Download the [DIV2K training images](https://data.vision.ee.ethz.ch/cvl/DIV2K/)
and the [Kodak test images](https://r0k.us/graphics/kodak/). Put `dataset/`
next to the CSJSCC directory and run the commands from inside CSJSCC.

```text
├── CSJSCC/
│   └── main.py
└── dataset/
    ├── DIV2K_train_HR/
    │   └── 0001.png
    └── kodak_test/
        └── kodim01.png
```

The loader reads `.png` and `.jpg` directly inside each folder. Training
uses random 128 × 128 crops. Evaluation center-crops each image to dimensions
divisible by 128. The dataset loader initializes both folders during evaluation,
so provide the DIV2K training images, the Kodak test images, and a checkpoint.

## Three-stage training

The commands below use the base model, MSE, AWGN and `C=64` (CBR 1/24).
Each stage runs for 4,000 epochs with a batch size of 16.

**Stage 1.** Train jointly on the four symmetric width pairs at 13 dB.

```bash
python main.py --training --model_size base \
  --model SwinJSCC_w/o_SA --channel-type awgn --C 64 --multiple-snr 13 \
  --width-pairs 0.25:0.25,0.5:0.5,0.75:0.75,1.0:1.0 --preload-train-images
```

**Stage 2.** Load the first-stage checkpoint and train at 13 dB using all 16
width pairs. Each batch samples one symmetric and three asymmetric pairs.

```bash
python main.py --training --model_size base \
  --model SwinJSCC_w/o_SA --channel-type awgn --C 64 --multiple-snr 13 \
  --width-pairs all --preload-train-images --pretrained path/to/stage1.model
```

**Stage 3.** Load the second-stage checkpoint, enable the SNR-conditioned
Channel ModNet and train across five SNRs.

```bash
python main.py --training --model_size base \
  --model SwinJSCC_w/_SA --channel-type awgn --C 64 --multiple-snr 1,4,7,10,13 \
  --width-pairs all --preload-train-images --pretrained path/to/stage2.model
```

Replace the example checkpoint paths with files from `history/<run>/models/`.
DIV2K training saves a checkpoint every 100 epochs.
Each stage loads model weights and starts a new optimizer. Keep the same
`C` and backbone size across stages. Omit `--preload-train-images` to load
images on demand and reduce host memory usage.

For DIV2K, the channel bandwidth ratio (complex channel uses per input color
sample) is `C / 1536`. Run all three stages separately at each desired
bottleneck setting. Values `32, 48, 64, 80, 96` correspond to CBRs
`1/48, 1/32, 1/24, 5/96, 1/16`, respectively.

## Evaluation

```bash
python main.py --model_size base \
  --model SwinJSCC_w/_SA --channel-type awgn --C 64 --multiple-snr 1,4,7,10,13 \
  --width-pairs all --pretrained path/to/stage3.model
```

The evaluation log under `history/<run>/` reports CBR, PSNR and MS-SSIM per
width pair and SNR. To evaluate just two asymmetric combinations, use
`--width-pairs 0.25:1.0,1.0:0.25`. The dataset images and trained checkpoints
are supplied separately by the user.

Run `python main.py --help` for all options.
