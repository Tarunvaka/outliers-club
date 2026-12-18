# I made my face invisible to AI

Can you hide from a face detector? 30 faces, 4 detectors, and a scoreboard that counts how many faces each one still finds.

All 31 faces (30 test faces + the "me" face) are **AI-generated**: nobody real. Everything is digital: nothing was printed.

## The detectors

| Name in the video | Detector | Year | Cutoff |
|---|---|---|---|
| old | Haar cascade (Viola & Jones), OpenCV | 2001 | OpenCV defaults, minNeighbors 5 |
| phone | YuNet, OpenCV Zoo | 2023 | 0.9 (OpenCV's default) |
| the boss | SCRFD-10G, InsightFace `buffalo_l` | 2021 | 0.5 |
| the one I kept back | MTCNN, facenet-pytorch | 2016 | 0.9 |

A face counts as "found" if the detector puts a box on it that overlaps the real face (IoU ≥ 0.3).

## Results (faces found, out of 30)

| Try | Haar | YuNet | SCRFD | MTCNN |
|---|---|---|---|---|
| Nothing | 30 | 30 | 30 | 30 |
| Sunglasses | 30 | 30 | 30 | 30 |
| Cap | 13 | 30 | 30 | 29 |
| Face mask | 1 | 10 | 30 | 28 |
| Cap + mask + sunglasses | 0 | 0 | 0 | 0 |
| CV Dazzle-style face paint | 0 | 21 | 30 | 7 |
| Random-noise glasses (control) | 27 | 30 | 30 | 30 |
| Glasses v1, trained against YuNet | 23 | **0** | 30 | 30 |
| Glasses v2, trained against YuNet + SCRFD | 22 | **0** | **0** | **30** |

Training used faces 1–20 plus the "me" face. Faces 21–30 were never seen in training, and both glasses still score 0/10 on them against the detectors they were trained on.

Stress tests for glasses v2 (YuNet / SCRFD): head tilted 10° 0 / 0, saved as JPEG (quality 50) 0 / 22, slight blur 0 / 30, face 60% smaller 6 / 30. With YuNet's cutoff lowered from 0.9 to 0.5, it finds 2.

Every number is in `results/` (`ALL.json` has them all in one place).

## How the glasses are trained

The pattern lives on a pair of thick glasses frames (the lenses stay clear). Each round it's drawn onto the faces using their eye positions, the detector says how sure it is that there's a face, and every pixel of the pattern is nudged in whichever direction makes it less sure. The glasses are jiggled, tilted, resized and re-lit every round so the pattern can't rely on a perfect fit. `code/try3_train.py` is the whole thing: the ONNX detectors are converted to PyTorch with `onnx2torch` so we can get gradients through them.

## Run it

```bash
pip install -r requirements.txt
cd code
python get_models.py                     # downloads YuNet + SCRFD (not stored in the repo)
python baseline.py                       # 30/30 for everyone
python try1_props.py                     # sunglasses, cap, mask, all three
python try2_dazzle.py                    # CV Dazzle-style paint
python try3_train.py --steps 0 --tag control && python evaluate.py out/try3_control control   # random-noise control
PYTORCH_ENABLE_MPS_FALLBACK=1 python try3_train.py --steps 1500 --tag v1
PYTORCH_ENABLE_MPS_FALLBACK=1 python try3_train.py --steps 2500 --tag v2both --targets yunet,scrfd
python evaluate.py out/try3_v2both v2both
python stress.py out/try3_v2both v2both
```

Try the trained glasses on your own photo:

```bash
python wear_glasses.py my_photo.jpg
```

The two trained patterns are in `results/patterns/`.

## Credits and notes

- Faces and props (sunglasses, mask, cap) generated with Figma AI. Not real people.
- CV Dazzle is an art project by Adam Harvey (2010). The paint design here is my own, in that style.
- Adversarial glasses in the real world: Sharif, Bhagavatula, Bauer & Reiter, *Accessorize to a Crime*, ACM CCS 2016.
- YuNet: Wu et al. 2023 (OpenCV Zoo, MIT). SCRFD: Guo et al. 2021 (InsightFace; their pretrained models are for non-commercial research use). MTCNN: Zhang et al. 2016. Haar cascades: Viola & Jones 2001.
- This is face **detection** (is there a face?), not recognition (whose face?). Phone face unlock wasn't tested.
