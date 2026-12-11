# PulmoGen: synthetic chest X-rays for lung segmentation (bachelor's thesis)

Bachelor's thesis, National Polytechnic University of Armenia, 2026: *Design of a software tool for generating synthetic data for semantic segmentation using generative adversarial networks.* Graded 100/100.

This repository presents the results. The source code is kept private (see [Code availability](#code-availability)).

**Result:** a U-Net trained **only on synthetic X-rays** reaches **99.6 %** of the IoU of a U-Net trained on real X-rays, measured on the same held-out real images.

![Real-trained vs synthetic-trained U-Net](assets/comparison_chart.png)

## Problem
Medical segmentation models need many images with pixel-level masks, and those masks are slow and expensive to draw. The thesis asks whether a generative model can produce a synthetic training set good enough to replace the real one: if a segmentation network trained only on generated data does as well on real X-rays as one trained on real data, synthetic data can stand in where annotated data is scarce.

## Data
- [Chest X-ray Masks and Labels](https://www.kaggle.com/datasets/nikhilpandey360/chest-xray-masks-and-labels): the public Montgomery County and Shenzhen tuberculosis sets, **704 X-ray and lung-mask pairs**, two classes (normal / tuberculosis).
- Images resized to 256×256. Split with a fixed seed: 85 % for training, 15 % (**106 images**) for testing. Both U-Nets are tested on the same 106 real images.

## Approach

```mermaid
flowchart TD
    A[Real X-rays + lung masks<br/>704 pairs] --> B[Train cGAN<br/>noise + class label → X-ray]
    A --> C[Train U-Net A<br/>on real data]
    B --> D[Generate 1,000 synthetic X-rays<br/>500 normal + 500 abnormal]
    C --> E[Auto-annotate:<br/>U-Net A predicts masks]
    D --> E
    E --> F[Quality filter<br/>lung area 3–60 % of image]
    F --> G[Train U-Net B<br/>on synthetic data only]
    C --> H[Evaluate both on the<br/>same real test set]
    G --> H
```

1. A **conditional GAN** learns to generate chest X-rays from noise and a class label. In parallel, **U-Net A** is trained on the real X-ray and mask pairs.
2. The GAN generates X-rays, U-Net A predicts a lung mask for each one, and a filter discards samples whose mask covers less than 3 % or more than 60 % of the image. This gives **1,000 synthetic pairs** (500 per class).
3. **U-Net B** is trained from scratch on the synthetic pairs only. Both U-Nets are scored on the same real test images.

| Model | Architecture | Parameters |
|---|---|---|
| X-ray generator | Label embedding, projection to 512×4×4, six upsample + convolution blocks, `tanh` output | 5.5 M |
| Discriminator | PatchGAN with spectral normalization (30×30 patch scores) | 2.8 M |
| U-Net (A and B) | Four-level encoder/decoder (64 → 1024 channels) with skip connections | ~31 M |

**Training.** The cGAN uses an LSGAN loss with feature matching and a diversity term, two learning rates (generator 2e-4, discriminator 1e-4), spectral normalization and mixed precision; 100 epochs. Both U-Nets use the same settings: BCE + Dice loss, Adam with cosine annealing, 80 epochs. Everything was built in PyTorch and trained from scratch on one NVIDIA RTX 3060 (6 GB).

An earlier version generated masks instead of X-rays and used an L1 reconstruction loss, which caused mode collapse (batch diversity about 0.07). Replacing L1 with feature matching and adding a diversity term raised diversity to about 0.58 and kept it stable for the whole run.

A FastAPI web application was also built to generate new X-rays and segment uploaded ones with the trained models.

## Results

| Metric | Real-trained U-Net | Synthetic-trained U-Net | % of real |
|---|---|---|---|
| IoU | 0.9325 ± 0.0136 | 0.9287 ± 0.0148 | 99.6 % |
| Dice | 0.9650 ± 0.0073 | 0.9630 ± 0.0079 | 99.8 % |
| Pixel accuracy | 0.9822 ± 0.0042 | 0.9812 ± 0.0043 | 99.9 % |

Mean ± standard deviation across test batches of 8, on the 106 real test images.

Segmentation examples (X-ray, ground truth, real-trained prediction, synthetic-trained prediction):

![Segmentation examples](assets/visual_examples.png)

Training curves. The real-trained U-Net converged in about 25 epochs; the synthetic-trained one reached IoU 0.92 after 5 epochs and peaked at 0.9287.

![cGAN training curves](assets/gan_training_curves.png)

![U-Net IoU curves](assets/unet_iou_curves.png)

**Slides** (Armenian): [PulmoGen_slides_Lilit_Mnatsakanyan.pdf](PulmoGen_slides_Lilit_Mnatsakanyan.pdf)

## Limitations
- **The synthetic masks come from the real-trained U-Net.** U-Net B learns U-Net A's behaviour through generated images, a form of knowledge distillation, so it cannot be expected to beat U-Net A, and the pipeline still needs real annotated data to start.
- **Small dataset and low resolution:** 704 images from two public sources, at 256×256.
- **Generator quality** was judged by batch diversity, visual inspection and downstream segmentation; FID and Inception Score were not computed.
- **No cross-domain test** on X-rays from other hospitals.
- Research prototype, not a medical device.

## Next steps
- Measure generator quality with FID alongside the segmentation results.
- Test both U-Nets on an external chest X-ray collection to check how well they generalize.
- Generate masks and images jointly, so the synthetic set no longer depends on a real-trained annotator.
- Train at higher resolution.

## Code availability
This is a graded bachelor's thesis, so the code is not public, to keep it from being reused as someone else's thesis. I am happy to walk through it in an interview or share it on request: [LinkedIn](https://linkedin.com/in/lilithmnatsakanian).

## Author
- **Lilit Mnatsakanyan**
- **Supervisor:** Tigran Khachatryan, Ph.D.

## License
© 2026 Lilit Mnatsakanyan. All rights reserved. The text, figures and slides in this repository may not be copied, reused or submitted as another person's work without written permission.
