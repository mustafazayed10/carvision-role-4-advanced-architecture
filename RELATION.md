# How this part relates to the other seven

## Where it sits

```
role 2 (transforms)  →  [ THIS REPOSITORY ]  →  role 6 (metrics)
                          the brand classifier        |
                          best_effnet_b0.pth          v
                                               74.44 % val / 80.9 % test
                              │
                              └── brand string ──→ role 7 serves it, role 3 uses it as an input
```

## What it depends on

- **Role 1** for the brand split and `classes.csv`. The 18 classes are fixed there,
  and the zero-overlap split rule is what makes the test figure mean anything.
- **Role 2** for the train and evaluation transforms. This repository defines none
  of its own.
- **`src/core/paths.py`**, which decides where the dataset and the checkpoint are.

## What depends on it

- **Role 7** loads this architecture in `app.py` as
  `efficientnet_b0(weights=None)` with `Linear(1280, 18)`, filled from the
  checkpoint. `brand_transform` there duplicates this model's evaluation transform.
- **Role 3** receives the brand as an *input* to the price model. The two models
  are separate networks; the brand is the only thing that crosses.
- **Role 6** reports the accuracy of what this repository produces.

## Boundaries

- **With role 3.** They own the price model and both of its arms, including the
  question of whether images help a price. Do not claim the price model, and do not
  claim its arm-to-arm comparison: this role produces a brand, it does not price a
  car.
- **With role 5.** They own the argument for every learning rate, patience and
  weight decay in `train_brand.py`. If asked "why 1e-4 for the backbone", the honest
  answer is that it is a chosen value with a stated reason and no sweep behind it.
- **With role 6.** They decide what the numbers mean. This role explains how the
  model works; the interpretation of 80.9 % on 89 cars is theirs.
- **With role 2.** If the transform changes, this model's accuracy changes with it.
  Nothing in the project catches that automatically.

## The gap this role must state

There is **no recorded ablation of pretrained versus from-scratch weights**. The
archive contains the earlier from-scratch CNN in `reference/`, with its own
checkpoint and its own `val_accuracy` field, but no comparison table. The value of
transfer learning here is therefore argued from the literature and from the size of
the dataset, not measured. Say that, rather than implying a comparison that was
never run.
