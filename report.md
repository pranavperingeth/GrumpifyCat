# GrumpifyCat | CycleGAN experiment

## Research question

Can an image translator change coat colour and facial markings while keeping the source pose? The two cat collections lack matched photographs. A pixel loss between arbitrary cats would penalize differences in pose and background that the model should often preserve.

## Data and architecture

The archive contains trainA (Russian Blue) and trainB (Grumpy Cat). The pipeline sorts paths and reserves 10% from each domain independently with split seed 42. Each training sample combines an indexed A image with a randomly sampled B image. Sampling B with replacement means an epoch can repeat or omit individual B images.

Training converts to RGB, resizes to 143 × 143, crops a random 128 × 128 region and flips horizontally with probability 0.5. Per-channel normalization maps pixels into [−1, 1]. Evaluation uses a deterministic 128 × 128 resize.

```mermaid
flowchart TD
  A[Russian Blue] -->|G_AB| B[Generated Grumpy Cat]
  B -->|G_BA| C[Reconstructed Russian Blue]
  B --> DB[Patch discriminator B]
  Y[Grumpy Cat] --> DB
  Y -->|G_BA| X[Generated Russian Blue]
  X -->|G_AB| Z[Reconstructed Grumpy Cat]
  X --> DA[Patch discriminator A]
  A --> DA
```

Each generator starts with a reflection-padded 7 × 7 convolution. Two stride-2 convolutions reduce 128 × 128 pixels to 256 feature maps of size 32 × 32. Six residual blocks learn additive changes. Two transposed convolutions restore resolution and a final convolution with Tanh returns RGB. Instance normalization computes channel statistics separately for each image.

Each discriminator uses five 4 × 4 convolutions with strides 2, 2, 2, 1 and 1. The result is a 14 × 14 grid of raw scores with nominal 70 × 70 receptive fields. Overlap encourages local texture consistency, although plausible local fur can coexist with distorted facial geometry.

## Optimization

| Loss | Computation | Purpose |
|---|---|---|
| Adversarial | Mean squared distance of each translated patch score from 1 | Make both translations resemble their target domains |
| Cycle | Mean absolute error after each round trip against the source | Retain information needed for reconstruction |
| Identity | Mean absolute change when each generator receives a real target-domain image | Discourage unnecessary colour shifts |

The joint generator objective adds the two directional adversarial losses, 10 times the summed cycle loss and 5 times the summed identity loss. Each discriminator averages real-to-one and fake-to-zero squared errors. Discriminator parameters are frozen during generator updates. The discriminator step uses detached images from separate 50-image replay pools, mixing older and current examples to reduce oscillation.

The run used batch size 1 and Adam with learning rate 0.0002 and betas (0.5, 0.999). One optimizer updates both generators and each discriminator has its own. Checkpoints retain optimizer state, split, replay pools and epoch history to recover from Colab runtime resets.

## Results

| Measurement | Generator | D_A | D_B | Adversarial | Cycle | Identity |
|---|---:|---:|---:|---:|---:|---:|
| First training batch | 22.8371 | 1.8957 | 1.9198 | 4.3919 | 1.2431 | 1.2028 |
| Epoch 50 mean, 192 batches | 4.9653 | 0.1531 | 0.1327 | 1.0150 | 0.2794 | 0.2313 |

The last three columns are unweighted. The initial batch and final epoch average have different sample sizes. These observations alone cannot establish convergence.

![Fixed training images at epoch 50](preview.jpg)

In the top row the translated face gains a dark eye mask, white muzzle and pink nose while retaining the general head orientation. The eyes are uneven and the reconstructed grey fur is blurred. In the bottom row the reverse translation darkens the face enough to obscure the eyes. The second round trip recovers the broad colour pattern despite this loss of detail.

## Evaluation limits and next experiment

These are fixed training examples. Held-out scores and a second training run remain unverified. The evaluation notebook visits each held-out image once per source domain and records round-trip mean absolute error on a 0–1 pixel scale. An identity mapping could score well on that metric while failing to translate. Inspect the middle column for meaningful changes, pose drift and repeated faces.

For a controlled comparison, train with identity weights 5 and 0 from the same initialization and sampling sequence. Compare colour changes, facial structure and reconstruction error at matched update counts.

## References

- [Zhu et al., Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks, ICCV 2017](https://openaccess.thecvf.com/content_ICCV_2017/papers/Zhu_Unpaired_Image-To-Image_Translation_ICCV_2017_paper.pdf)
- [Authors’ PyTorch implementation](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix)
