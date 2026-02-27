# DINOv3 Loss Designs During Training

DINOv3 training uses a composite loss function that combines four distinct loss components,
each targeting a different aspect of the learned representations. The losses are orchestrated
by the `SSLMetaArch` class (`dinov3/train/ssl_meta_arch.py`) and implemented as modular
`nn.Module` subclasses in `dinov3/loss/`.

The total training loss has the form:

```
L_total = w_dino * s_global * L_dino_global
        + w_dino * s_local * w_local * L_dino_local
        + w_koleo * s_koleo * L_koleo
        + w_ibot * L_ibot
        + w_gram * L_gram            (optional, stage-dependent)
```

---

## 1. DINO Loss (CLS-token self-distillation)

**File:** `dinov3/loss/dino_clstoken_loss.py` — class `DINOLoss`

The core self-supervised objective. A student network and an exponential moving average
(EMA) teacher network both produce CLS token representations which are projected through
a shared-architecture projection head into a high-dimensional prototype space (e.g. 262144
prototypes for ViT-7B).

### Mechanism

- **Teacher output centering:** Teacher logits are centered and sharpened using
  **Sinkhorn-Knopp normalization** (iterative row/column normalization of the
  exponentiated logit matrix, producing a soft assignment). This replaces the simpler
  mean-centering approach from DINOv1 and avoids representation collapse.
- **Student output:** Student logits are sharpened with a fixed low temperature
  (`student_temp = 0.1`) via softmax.
- **Loss:** Standard cross-entropy between the teacher's soft assignment (target) and
  the student's log-softmax output:

  ```
  L = -sum_over(teacher_prob * log_softmax(student_logit / student_temp))
  ```

### Multi-crop strategy

The loss is computed over **two types of crop pairs**:

1. **Global-to-global (DINO global loss):** Student global crops vs. teacher global crops.
   When `global_ignore_diagonal=true` (default), the self-pairs (crop A predicting itself)
   are excluded, leaving `n_global * (n_global - 1)` terms.

2. **Local-to-global (DINO local loss):** Student local crops (8 by default, at 96-112px)
   vs. teacher global crops (2 crops at 224-256px), yielding `n_global * n_local` terms.

### Loss scaling

The global and local components are weighted so their contributions are proportional to
the number of cross-entropy terms:

```python
dino_global_scale = dino_global_terms / (dino_global_terms + dino_local_terms)
dino_local_scale  = dino_local_terms  / (dino_global_terms + dino_local_terms)
```

This ensures that adding more local crops doesn't dominate the loss. An optional
**local loss reweighting schedule** (`reweight_dino_local_loss`) can further modulate
the local loss weight over training (used in gram anchoring and high-res adaptation
stages to reduce local crop influence).

### Default weight

- `dino.loss_weight = 1.0`

---

## 2. iBOT Patch Loss (Masked Image Modeling)

**File:** `dinov3/loss/ibot_patch_loss.py` — class `iBOTPatchLoss`

A patch-level masked prediction loss inspired by iBOT (image BERT pre-training with
online tokenizer). This complements the global CLS-token DINO loss with dense,
spatially-localized learning signal.

### Mechanism

- Random patches of the global crops are **masked** for the student (10-50% of patches,
  with 50% probability of masking per image).
- The student sees the masked input and must predict the patch-level representations that
  the teacher (which sees the full, unmasked image) produces.
- Both student and teacher patch tokens are projected through a **separate iBOT head**
  (a DINOHead with its own prototype space, e.g. 98304 prototypes for ViT-7B).
- The teacher's patch-level outputs are centered via **Sinkhorn-Knopp normalization**
  (adapted to handle variable numbers of masked patches across the batch).
- Loss is cross-entropy computed **only on masked patches**:

  ```
  L_ibot = -mean_over_images(
      sum_over_masked_patches(teacher_prob * log_softmax(student_logit / student_temp))
      / n_masked_patches_per_image
  )
  ```

- A `masks_weight` tensor normalizes the per-patch contribution so each image contributes
  equally regardless of how many patches were masked.

### Default weight

- `ibot.loss_weight = 1.0`

---

## 3. KoLeo Loss (Entropic Regularization)

**File:** `dinov3/loss/koleo_loss.py` — classes `KoLeoLoss` and `KoLeoLossDistributed`

A regularization loss based on the **Kozachenko-Leonenko entropy estimator**
(Sablayrolles et al., 2018). It encourages the student's CLS token representations
to be uniformly distributed in the embedding space, preventing collapse to a small
number of modes.

### Mechanism

1. L2-normalize the student CLS token embeddings (pre-head, i.e. backbone output).
2. For each sample, find its **nearest neighbor** in the batch (using inner product
   as a proxy for distance on the unit sphere).
3. Compute the pairwise L2 distance to that nearest neighbor.
4. Loss is the negative log of these distances, averaged over the batch:

   ```
   L_koleo = -mean(log(d_nearest_neighbor + eps))
   ```

   Minimizing this loss maximizes the distances to nearest neighbors, which is equivalent
   to maximizing a non-parametric entropy estimate of the embedding distribution.

### Distributed variant

`KoLeoLossDistributed` gathers representations across all GPUs before computing nearest
neighbors, giving a more accurate entropy estimate at large scale. It supports:
- **Top-k nearest neighbors** (`koleo_topk`) to compute distances to multiple neighbors.
- **Loss group size** (`koleo_distributed_loss_group_size`) to partition the global batch
  into groups and restrict nearest-neighbor search to a manageable subset.

### Scaling and default weight

- The KoLeo loss is scaled by `n_global_crops` (since it is computed per global crop
  and averaged).
- `dino.koleo_loss_weight = 0.1` (an order of magnitude lower than the primary losses).

---

## 4. Gram Loss (Structural Similarity Preservation)

**File:** `dinov3/loss/gram_loss.py` — class `GramLoss`

A novel loss in DINOv3 that preserves the **pairwise structural relationships** between
patch tokens. It is **not enabled during initial pretraining** but is activated in later
training stages (gram anchoring and high-resolution adaptation).

### Mechanism

The Gram loss computes the Gram matrix (matrix of pairwise cosine similarities) of patch
tokens and matches it between the student and a reference "Gram teacher":

1. L2-normalize patch token features for both student and teacher (`apply_norm=true`).
2. Compute the Gram matrix: `G = F @ F^T` where `F` is `[B, N, D]` (image-level) or
   `[B*N, D]` (batch-level).
3. Optionally zero out negative similarities (`remove_neg` or `remove_only_teacher_neg`).
4. Compute MSE between the student and teacher Gram matrices:

   ```
   L_gram = MSE(G_student, G_teacher)
   ```

### Gram teacher

The Gram teacher is distinct from the EMA teacher used for DINO/iBOT. It can be:
- A **frozen checkpoint** from a previous training stage (`gram.ckpt`), periodically
  updated from the current EMA teacher at configurable intervals (`rep_update`,
  `update_frequency`).
- The **EMA teacher itself** (`gram.ema_teacher=true`), which provides a continuously
  evolving target.

When using a separate Gram teacher, it can process images at **higher resolution** than
the student (e.g. 512px or up to 1152px gram teacher crops vs. 256px student crops),
with the teacher's patch features downsampled via bicubic interpolation to match the
student's spatial resolution.

### Token selection

The loss can be computed over different subsets of patches via `gram.tokens_used`:
- `"all"`: All patch tokens (default).
- `"masked"`: Only masked patches.
- `"unmasked"`: Only unmasked patches.

### Weight scheduling

The Gram loss weight can follow a schedule (`gram.loss_weight_schedule`). In the gram
anchoring stage for ViT-7B, it ramps from 0 to 2.0 over the training run, gradually
introducing structural constraints while the DINO local loss weight simultaneously
decays from 1.0 to 0.5.

### Default weight

- `gram.loss_weight = 1.0` (when enabled)
- Disabled by default (`gram.use_loss = false`) during initial pretraining.

---

## Multi-Stage Training Pipeline

The loss configuration changes across DINOv3's training stages:

### Stage 1: Pretraining (`dinov3_vit7b16_pretrain.yaml`)

| Loss | Weight | Notes |
|------|--------|-------|
| DINO (global + local) | 1.0 | 262144 prototypes, Sinkhorn-Knopp centering |
| iBOT | 1.0 | 98304 prototypes, 10-50% masking |
| KoLeo | 0.1 | Non-distributed |
| Gram | **disabled** | `use_loss: false` |

Standard self-supervised pretraining at 256px global / 112px local crops for 1000 epochs.

### Stage 2: Gram Anchoring (`dinov3_vit7b16_gram_anchor.yaml`)

| Loss | Weight | Notes |
|------|--------|-------|
| DINO (global + local) | 1.0 | Local loss reweighted: decays 1.0 -> 0.5 |
| iBOT | 1.0 | Same as pretraining |
| KoLeo | 0.1 | Non-distributed |
| Gram | **0 -> 2.0** (scheduled) | Frozen teacher from pretraining, 512px teacher crops, updated 3 times |

The Gram loss is introduced with a schedule that ramps its weight from 0 to 2.0,
while the DINO local loss weight decays. The Gram teacher processes higher-resolution
(512px) crops. This stage runs for 1200 epochs and anchors the structural relationships
learned during pretraining.

### Stage 3: High-Resolution Adaptation (`dinov3_vit7b16_high_res_adapt.yaml`)

| Loss | Weight | Notes |
|------|--------|-------|
| DINO (global + local) | 1.0 | Local loss fixed at 0.5 |
| iBOT | 1.0 | Same as pretraining |
| KoLeo | 0.1 | **Distributed** with group size 16 |
| Gram | **1.5** (constant) | Frozen teacher, up to 1152px teacher crops |

Multi-resolution training at much higher resolutions (512-768px global, 112-336px local)
for 30 epochs. The Gram teacher processes up to 1152px crops. KoLeo switches to the
distributed variant. The Gram loss weight is constant at 1.5.

---

## Loss Combination in Code

The final loss assembly happens in `SSLMetaArch.compute_losses()`:

```624:665:dinov3/train/ssl_meta_arch.py
        loss_accumulator += self.dino_loss_weight * dino_local_scale * local_weight * dino_local_crops_loss

        # DINO global loss: compare post-head CLS tokens: student(global crops) vs. teacher(global crops)
        dino_global_crops_loss = self.dino_loss(
            student_logits=student_global["cls_after_head"],
            teacher_probs=teacher_global["cls_centered"],
            ignore_diagonal=self.dino_global_ignore_diagonal,
        )
        loss_dict["dino_global_crops_loss"] = dino_global_crops_loss
        loss_accumulator += self.dino_loss_weight * dino_global_scale * dino_global_crops_loss

        # Koleo: regularize pre-head CLS tokens of student(global crops)
        koleo_loss = sum(self.koleo_loss(x) for x in student_global["cls_pre_head"]) / n_global_crops
        loss_dict["koleo_loss"] = koleo_loss
        loss_accumulator += self.dino_koleo_loss_weight * koleo_scale * koleo_loss

        # IBOT loss
        ibot_patch_loss = self.ibot_patch_loss.forward_masked(
            student_global["masked_patch_after_head"],
            teacher_global["masked_patch_centered"],
            student_masks_flat=masks,
            n_masked_patches=mask_indices_list.shape[0],
            masks_weight=masks_weight,
        )
        loss_dict["ibot_loss"] = ibot_patch_loss
        loss_accumulator += self.ibot_loss_weight * ibot_patch_loss

        # Gram loss
        if self.gram_use_loss:
            gram_loss = self.gram_loss(
                gram_global["student_patches"],
                gram_global["teacher_patches"],
                img_level=self.gram_img_level,
            )

            if self.gram_loss_schedule is not None:
                gram_loss_weight = self.gram_loss_schedule[iteration]
            else:
                gram_loss_weight = self.gram_loss_weight

            loss_dict["gram_loss_weight"] = gram_loss_weight
            loss_accumulator += gram_loss * gram_loss_weight
```

All losses are combined additively, backpropagated through the student network only,
and the teacher is updated via EMA after each optimization step.
