# CarVision — Role 4: Advanced Architecture (EfficientNet-B0, transfer learning)

بناء وتدريب المعمارية المتقدمة.

The brand classifier: what a car's photograph says about its make, learned from
3,902 images over 18 classes by fine-tuning an ImageNet-pretrained
EfficientNet-B0. This is the one place in the project where pretrained weights are
used, and the one model whose job is pure computer vision.

---

## ملخص سريع

- الموديل: **EfficientNet-B0** من ImageNet، والـhead بقى `Linear(1280, 18)` بدل 1000 كلاس. **4,030,606 parameter** للـ18 كلاس، والـcheckpoint **15.7 MB**. (رقم 5,288,548 اللي في المستندات القديمة هو موديل ImageNet بالـ1000 كلاس قبل استبدال الـhead.)
- التدريب على مرحلتين: أول epochين الـbackbone متجمّد والـhead بس (lr 1e-3)، وبعدين الـbackbone بيتفتح (1e-4 للـfeatures و5e-4 للـclassifier).
- النتيجة: **74.44% car-level accuracy** على الفاليديشن في epoch 19، **macro F1 = 0.6984**، و**80.9% على التست (72 من 89 عربية)**.
- الـoverfitting حقيقي: 99.28% دقة صور على الترين مقابل 63.22% على الفاليديشن في نفس الـepoch.
- 18 ماركة بس. أي ماركة برّه الـ18 مش هيقدر يطلعها، والربط بموديل السعر بيحصل بالاسم مش بالـindex.

---

## 1. Who owns this part

| Owns | Does not own |
|---|---|
| the brand classifier: architecture, transfer learning, freeze/unfreeze, fine-tuning schedule | the price model (role 3) |
| `src/training/train_brand.py` end to end | the transforms and the augmentation policy (role 2) |
| the checkpoint `models/best_effnet_b0.pth` | the data, the split, and the class list (role 1) |
| why each architectural choice was made | the hyper-parameter justification and any claim of tuning (role 5) |
| | the metrics and the error analysis (role 6) |

The boundary with role 3 is the one to keep straight: **this role produces a
brand; role 3 consumes it as an input.** The price model is a separate network
with its own two arms, and the comparison between those arms is role 3's, not
this role's.

## 2. What is in this repository

| File | What it is |
|---|---|
| `README.md` | this document |
| `RELATION.md` | how the classifier connects to the other seven roles |
| `PUSH.md` | how to publish this repository |
| `src/training/train_brand.py` | the whole brand pipeline — 729 lines |
| `src/core/paths.py` | path resolution |
| `docs/ARCHITECTURE.md` | the 20-section architecture document, 11 diagrams; §8 (CNN), §9 (EfficientNet-B0), §11 (feature extraction) are yours |
| `reference/train_brand_from_scratch.py` | the earlier from-scratch brand CNN (548 lines) that transfer learning replaced |
| `requirements.txt` | pinned dependencies |

## 3. Construction

```python
weights = models.EfficientNet_B0_Weights.DEFAULT
model = models.efficientnet_b0(weights=weights)
input_features = model.classifier[1].in_features                 # 1280
model.classifier[1] = nn.Linear(input_features, num_classes)     # 1280 -> 18
```

| | |
|---|---|
| Task | 18-class classification |
| Parameters | **4,030,606** for the 18-class model |
| Input | 224×224 RGB, ImageNet normalisation |
| Output | 18 logits → softmax → brand + confidence |
| Checkpoint | `models/best_effnet_b0.pth`, **15.7 MB** |

The head is **replaced**, not added. The ImageNet 1000-way classifier is discarded
and a 1280→18 layer takes its place; the backbone keeps every pretrained weight.

### 3.1 Two parameter counts, and which one is the model

| Model | Parameters |
|---|---|
| `efficientnet_b0` as shipped by `torchvision`, with its 1000-class head | 5,288,548 |
| **the model trained and saved here**, head replaced by 1280→18 | **4,030,606** |
| of which: the backbone (`features` + pooling) | 4,007,548 |
| of which: the new classifier | 23,058 |

5,288,548 is the figure in the project's earlier documents and in most EfficientNet
write-ups. It is the pretrained network *before* the head was replaced, so it is not
the size of the model in the checkpoint. Count it yourself:

```python
net = models.efficientnet_b0(weights=None)
net.classifier[1] = nn.Linear(1280, 18)
print(sum(p.numel() for p in net.parameters()))   # 4,030,606
```

If an examiner quotes 5,288,548 at you, this table is the answer: same backbone,
different head, 1,257,942 fewer parameters. Getting this right is cheap and it
signals that the number was measured rather than copied.

## 4. Two-stage fine-tuning

| Stage | Epochs | What trains | Learning rate |
|---|---|---|---|
| head warm-up | 1–2 | `classifier` only; `features` has `requires_grad=False` and stays in `eval()` | 1e-3, AdamW, weight decay 1e-4 |
| fine-tune | 3–30 | everything | 1e-4 for `features`, 5e-4 for `classifier`, weight decay 1e-4 |

`model.features.eval()` during the warm-up is load-bearing: a frozen backbone left
in `train()` mode still updates its BatchNorm running statistics, so the "frozen"
features would drift. From epoch 3 a
`ReduceLROnPlateau(mode="max", factor=0.5, patience=2)` watches car-level
validation accuracy.

Other facts of the loop:

- batch 24, up to 30 epochs, early stop after 7 epochs without improvement
- `WeightedRandomSampler` with weight `1/count` per class — the 26.5 % Mercedes
  dominance is compensated at sampling time, not in the loss
- mixed precision: `torch.amp.autocast` + `GradScaler`, enabled only on CUDA
- selection: higher car-level accuracy wins, macro F1 breaks a tie
- `train_brand.py` refuses to start if `models/best_effnet_b0.pth` exists, so a run
  can never silently overwrite the graded checkpoint

## 5. The recorded run

`results/training_history.csv` is not in this repository (it is role 6's file), but
these are its numbers:

| Epoch | train image acc | val image acc | val car acc | val macro F1 |
|---|---|---|---|---|
| 1 | 0.2910 | 0.2212 | 0.2556 | 0.1848 |
| 6 (lowest val loss) | 0.8865 | 0.5721 | 0.7111 | 0.6618 |
| 13 | 0.9837 | 0.6082 | 0.7444 | 0.6695 |
| **19 (selected)** | **0.9928** | **0.6322** | **0.7444** | **0.6984** |
| 26 (last) | 0.9935 | 0.6154 | 0.7000 | 0.6539 |

26 epochs were run; patience 7 after epoch 19 is what stopped it. Validation loss
bottomed at epoch 6 and then rose while car accuracy kept improving — which is
exactly why the selection metric is car accuracy and not loss.

Test result: **72 of 89 cars correct, 80.9 %**.

## 6. How to run

```bash
pip install -r requirements.txt
python src/training/train_brand.py      # needs datasets/brand_exterior_v2/ and the 3,902 images
```

To inspect the trained classifier without training anything, with the checkpoint in
`models/`:

```python
import torch, torch.nn as nn
from torchvision import models
ck = torch.load("models/best_effnet_b0.pth", map_location="cpu", weights_only=False)
print(ck["model_name"], ck["num_classes"], ck["image_size"])    # efficientnet_b0 18 224
print("best epoch", ck["best_epoch"], "val car acc", ck["val_car_accuracy"])
net = models.efficientnet_b0(weights=None)
net.classifier[1] = nn.Linear(net.classifier[1].in_features, len(ck["classes"]))
net.load_state_dict(ck["model_state_dict"])
print("parameters:", sum(p.numel() for p in net.parameters()))  # 4,030,606
```

## 7. Concepts you must be able to explain

- convolution: kernel, stride, padding, weight sharing, receptive field
- pooling, and why the last block uses `AdaptiveAvgPool2d(1)` rather than a flatten
- batch normalisation: what it normalises, and why a frozen backbone stays in
  `eval()`
- the MBConv block: expansion, depthwise convolution, squeeze-and-excite,
  projection, residual connection
- depthwise separable convolution, and why it is cheaper than a full 3×3
- compound scaling: one coefficient for depth, width and resolution, and why B0 is
  the smallest variant
- transfer learning: what ImageNet gives, what freezing protects, why the head must
  be replaced
- differential learning rates: why the pretrained part moves slower than the new
  head
- mixed precision: what `autocast` and `GradScaler` each do
- class imbalance handled by sampling rather than by loss weighting

## 8. Questions you will probably be asked

**Q: What did you actually train?**
The head for two epochs with the backbone frozen, then the whole network for 24
more with differential learning rates. 26 epochs in total, best at 19.

**Q: Why freeze the backbone first?**
A randomly initialised head produces large, meaningless gradients. If the backbone
were trainable from step one, those gradients would damage pretrained features
before the head had learned anything.

**Q: Why keep a frozen backbone in eval mode?**
BatchNorm keeps updating running statistics in train mode even with gradients off.
Freezing the weights but letting the statistics move is not freezing.

**Q: Why EfficientNet-B0 and not B3 or ResNet-50?**
3,902 images over 18 classes. Larger backbones have more capacity than this data
can constrain, and B0 is the smallest variant `torchvision` ships with pretrained
weights.

**Q: How big is it?**
4,030,606 parameters for the 18-class model — 4,007,548 backbone plus 23,058 of new head. The 5,288,548 figure is the pretrained model with its 1000-class head. The checkpoint is 15.7 MB.

**Q: Is it overfitting?**
Yes, at image level: 99.28 % training against 63.22 % validation at the selected
epoch. The headline figure is car-level accuracy (74.44 % validation, 80.9 % test)
because averaging a car's photographs cancels individual mistakes — but the gap is
real and it is stated, not hidden.

**Q: Why aggregate per car?**
A car has several photographs. Counting images rewards getting the easy angles
right and counts the same car repeatedly. Per-car aggregation answers the question
a user asks.

**Q: Why 18 classes?**
That is the set of brands with enough photographs to train on. A brand outside
those 18 cannot be produced by this model, and the price model's 57-brand
vocabulary is joined to it by a normalised string match — a brand in one but not
the other fails at the API.

**Q: Does the brand model feed the price model?**
Its output is offered to the price model as the `brand` input, and the user can
correct it. A wrong classification is visible in the form rather than silently
corrupting the price.

**Q: What is the from-scratch CNN in `reference/`?**
The earlier brand model this one replaced: 548 lines, no pretrained weights, its
own checkpoint (`legacy/checkpoints/best_brand.pth`, 1.63 MB) whose recorded
`val_accuracy` lives inside that file. It is not part of the delivered pipeline,
and its accuracy is not quoted in the project's documents — so do not claim it was
worse. Say that the pretrained path replaced it and that its own record is in its
checkpoint.

## 9. What is not in this repository, and how to obtain it

| Missing | Why | How |
|---|---|---|
| `models/best_effnet_b0.pth` (15.7 MB) | trained weights are never committed | the project's model release, or the lead's copy |
| the 3,902 brand images (~400 MB) | too large for git | `scripts/restore_images.py` in role 1 or role 6, against the original archive |
| `results/training_history.csv` | it is role 6's result file | role 6's repository |

## 10. Known limitations

1. **Overfitting at image level** (99.28 % against 63.22 %). Car-level aggregation
   hides part of it, not all of it.
2. **A single backbone at a single resolution.** No ensemble, no multi-scale input,
   no test-time augmentation.
3. **No pretrained-versus-scratch ablation is recorded**, so the value of transfer
   learning here is argued from the literature rather than measured on this dataset.
4. **18 classes only**, and a string-match bridge to the price vocabulary that can
   fail with HTTP 500.
5. **Confidence is raw softmax**, never calibrated — a wrong brand can come back at
   0.79.

## 11. Future work

- Run the pretrained-versus-scratch comparison on the same split and record it.
- Try a second resolution or a light test-time augmentation.
- Calibrate the softmax, or stop presenting it as a confidence.
- Grow the four brands that have two test cars before adding new classes.

## 12. How to publish this repository

See `PUSH.md`. The repository name is
`carvision-role-4-advanced-architecture`.
