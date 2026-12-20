# Reproduction and model comparison findings (fork notes)

Non-commercial research notes from this fork. All numbers are on the RoadBEV test split
(371 frames of RSRD-dense, half resolution 960x540), scored against the authors' LiDAR
elevation maps inside their region of interest. Lower is better unless noted.

RSRD's LiDAR labels are themselves only good to about 1.2 cm (authors' figure), so
differences well below that are within label noise.

## Which model is which

| Name here | What it is | Input | Trained on RSRD? | Weights licence |
|---|---|---|---|---|
| RoadBEV-stereo | This repo's stereo model (left/right features compared per height bin) | stereo pair | yes (authors) | authors' release; RSRD is CC BY-NC |
| RoadBEV-mono | This repo's single-image model | 1 frame | yes (authors, and our 3 reruns) | same |
| DA3 Base | Depth Anything 3 Base (0.12B params), general depth + pose model | 1 to N images | no (zero-shot) or our short fine-tune | Apache-2.0 |
| DA3 Small | Depth Anything 3 Small (0.08B) | 1 to N images | no | Apache-2.0 |
| DA3 Metric-Large | Depth Anything 3 metric-depth model (0.35B) | 1 frame | no | Apache-2.0 |
| VGGT | VGGT-1B multi-view geometry model | 1 to N images | no | non-commercial |
| Flat road | Predict zero elevation everywhere | none | n/a | n/a |

Input modes for the general models: `1 frame` = the scored left image only; `6 frames` =
the scored left image plus the 5 nearest left frames in time (within 1.2 s) from the same
drive; `stereo pair` = left + right image of the same instant (12 cm baseline);
`stereo + video` = left + right for several timestamps.

General models predict depth up to scale. Unless stated, scale is set so the fitted road
plane sits at the nominal camera height (1.1 m). "Scale from LiDAR" uses ground truth and
is an upper bound, not a usable method. Fine-tuned models are scored with their own
learned metric scale.

## Metrics

- **Abs err**: mean absolute elevation error, cm (the paper's metric).
- **Offset removed**: same, after subtracting each frame's mean error. Shows shape error
  without the frame's overall up/down float.
- **Plane removed**: same, after removing a best-fit plane from prediction and label.
  Shows fine relief only (bumps, dips).
- **Relief corr**: median per-frame correlation between predicted and LiDAR relief.

## 1. Reproduction of the paper

| Model | Abs err | RMSE | >0.5 cm | Paper |
|---|---|---|---|---|
| RoadBEV-stereo, authors' checkpoint | 0.499 | 0.605 | 36.9% | 0.503 / 0.609 / 37.0% |
| RoadBEV-mono, authors' checkpoint | 1.844 | 2.080 | 78.6% | 1.83 / 2.07 / 78.6% |
| RoadBEV-mono, retrained, seed 307 | 1.911 | 2.149 | 80.0% | |
| RoadBEV-mono, retrained, seed 1 | 1.925 | 2.163 | 79.3% | |
| RoadBEV-mono, retrained, seed 2 | 1.838 | 2.086 | 78.0% | |

Both released checkpoints reproduce. Retraining mono from scratch (50 epochs, final
checkpoint) lands within about 0.1 cm of the paper depending on seed. Regenerating the
test labels from raw data matches the authors' labels (29 of 3.89M cells differ).

## 2. Zero-shot general models

| Model | Input | Abs err | Offset removed | Plane removed | Relief corr |
|---|---|---|---|---|---|
| RoadBEV-stereo | stereo pair | 0.50 | 0.35 | 0.31 | 0.60 |
| RoadBEV-mono | 1 frame | 1.84 | 0.87 | 0.56 | 0.19 |
| DA3 Base, scale from LiDAR | 6 frames | 1.97 | 1.98 | 0.71 | -0.07 |
| Flat road | none | 3.03 | 1.11 | 0.47 | n/a |
| DA3 Base | stereo + video (10 images) | 3.20 | 1.92 | 0.69 | -0.04 |
| DA3 Base | 6 frames | 3.22 | 1.96 | 0.71 | -0.07 |
| DA3 Metric-Large (952 px) | 1 frame | 3.30 | 2.39 | 0.72 | 0.04 |
| VGGT | 6 frames | 3.54 | 2.98 | 0.56 | 0.15 |
| DA3 Small | 6 frames | 4.49 | 3.41 | 0.64 | 0.02 |
| DA3 Base | 1 frame | 4.58 | 3.93 | 0.71 | -0.08 |
| VGGT | 1 frame | 4.88 | | | |
| DA3 Base | stereo pair | 5.42 | 4.56 | 0.66 | -0.10 |
| DA3 Base | stereo pair, baseline given | 7.28 | 6.31 | 0.61 | 0.02 |

- Untuned, no general model beats a flat-road guess.
- Untuned DA3 does not use a 12 cm stereo pair: the pair alone is worse than one frame,
  and scaling from the known baseline fails (13 cm or worse). Motion between video frames
  helps it; the stereo pair does not.

## 3. Short fine-tune of DA3 Base on RSRD

Fine-tuned on the RoadBEV training frames (about 16 epochs, full network unless noted),
scored on the same 371 test frames. Final-epoch checkpoints, single runs unless a second
seed is listed. See `da3_tune/` for code.

| Model | Input | Abs err | Offset removed | Plane removed | Relief corr |
|---|---|---|---|---|---|
| RoadBEV-stereo (reference) | stereo pair | 0.50 | 0.35 | 0.31 | 0.60 |
| DA3 Base tuned, seed 1 | 6 frames | 1.80 | 0.57 | 0.40 | 0.31 |
| DA3 Base tuned | 6 frames | 1.83 | 0.59 | 0.40 | 0.31 |
| RoadBEV-mono (reference) | 1 frame | 1.84 | 0.87 | 0.56 | 0.19 |
| DA3 Base tuned, 952 px, relief loss | stereo pair | 2.13 | 0.67 | 0.38 | 0.36 |
| DA3 Base tuned | stereo + video | 2.15 | 0.60 | 0.39 | 0.31 |
| DA3 Base tuned, seed 1 | stereo pair | 2.17 | 0.76 | 0.43 | 0.29 |
| DA3 Base tuned, 32 epochs | stereo pair | 2.18 | 0.72 | 0.41 | 0.30 |
| DA3 Base tuned | stereo pair | 2.21 | 0.76 | 0.43 | 0.27 |
| DA3 Base tuned | stereo pair, no baseline given | 2.27 | 0.74 | 0.42 | 0.26 |
| DA3 Base tuned | 1 frame | 2.46 | 0.80 | 0.44 | 0.23 |
| DA3 Base tuned, relief loss | 1 frame | 2.47 | 0.78 | 0.41 | 0.29 |
| DA3 Base tuned, seed 1 | 1 frame | 2.49 | 0.78 | 0.44 | 0.23 |
| DA3 Base tuned, 952 px | 1 frame | 2.50 | 0.79 | 0.44 | 0.25 |
| DA3 Base tuned, head only | 1 frame | 2.66 | 0.95 | 0.61 | 0.12 |
| Flat road | none | 3.03 | 1.11 | 0.47 | n/a |

- A short fine-tune fixes road shape: tuned DA3 Base beats RoadBEV-mono with the offset
  removed (0.57 to 0.80 vs 0.87) and beats a flat road on fine relief.
- It does not fix absolute height. Each frame still floats by about +/-3 cm (1 frame,
  stereo pair) or +/-2.5 cm (6 frames); RoadBEV-stereo holds +/-0.5 cm.
- Six video frames is the best tuned input (1.80 to 1.83), matching RoadBEV-mono overall.
- The tuned model still gains little from the stereo pair. Explicit left/right matching
  (RoadBEV-stereo) remains almost 4x better than anything tuned here.
- Fine-tuning the whole network matters; head-only tuning leaves relief worse than flat.
- Second seeds and a doubled schedule moved results by 0.05 cm or less.

Still running when this was written: 6-frame variants at 952 px, 32 epochs, and with the
relief loss.

## 4. Speed (A100, forward pass only)

| Model | Input | ms per frame |
|---|---|---|
| RoadBEV-mono | 1 frame | 32 |
| RoadBEV-stereo | stereo pair | 64 |
| DA3 Base, 504 px | 1 frame | 31 |
| DA3 Base, 504 px | 6 frames | 47 |
| DA3 Base, 952 px | 6 frames | 134 |
| DA3 Metric-Large | 1 frame | 22 (504 px), 38 (952 px) |
| VGGT | 1 / 6 frames | 88 / 182 |

## 5. Takeaways

1. Stereo with explicit matching is the only approach here that reaches sub-centimetre
   error, and the only one that recovers real relief.
2. A general depth model needs fine-tuning to be useful on road surfaces, and after a
   short tune it is good at shape but not at absolute height.
3. RSRD cannot certify a 1 cm model: its labels are about 1.2 cm. Better ground truth
   (a few mm) is needed before finer comparisons mean anything.

## Weights stored in this repo (`weights/`)

| File | What | Test abs err |
|---|---|---|
| `RoadBEV-stereo_authors.ckpt` | Authors' released RoadBEV-stereo checkpoint, unmodified (the best model here) | 0.499 cm |
| `RoadBEV-mono_repro_seed2.ckpt.gz` | Our best from-scratch RoadBEV-mono rerun (seed 2, epoch 50). Gzipped to fit GitHub's file limit; `gunzip` before use | 1.838 cm |

Both were trained on RSRD (CC BY-NC 4.0): research and non-commercial use only. Credit
for RoadBEV and its released checkpoint belongs to the original authors (see README).

    python test.py --loadckpt weights/RoadBEV-stereo_authors.ckpt   # with the stereo model selected

## Code added in this fork

- `test.py`, `dataset.py`: configurable data paths (`RSRD_CALIB`, `RSRD_DATA`, `RSRD_GT`), headless use, `--pred_dir`.
- `vggt_eval/`: zero-shot VGGT and DA3 runs (`run_vggt_*.py`, `run_da3_rsrd.py`, `run_da3_stereo.py`) and scoring (`score_all.py`). Paths are hard-coded to our machine.
- `da3_tune/`: DA3 Base fine-tuning and evaluation.
