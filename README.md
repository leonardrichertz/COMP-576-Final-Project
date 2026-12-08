# Distracted Driver Detection (COMP 576)

CNN classifier for the State Farm Distracted Driver dataset, evaluated on drivers the model
never saw during training, plus a live webcam alert demo.

| File | What it does |
|---|---|
| `preprocess.py` | Resizes the 640x480 images once to 320x240 (much faster training) |
| `make_splits.py` | Builds `splits.csv`: 5 driver-grouped folds + 5 random folds, with leakage checks |
| `dataset.py` | Class names, transforms (train augmentation / eval), split loading, `Dataset` |
| `models.py` | `SimpleCNN` baseline (from scratch) and pretrained ResNet-18 |
| `train.py` | Trains one model on one split/fold, keeps the best-validation-F1 checkpoint |
| `evaluate.py` | 10-class + binary metrics, tunes the alert threshold on validation, confusion matrix |
| `demo.py` | Webcam (or video file) demo with smoothing and an audible alert; logs every session |
| `demo_stats.py` | Statistics of logged demo sessions: FPS, alerts, and with labels accuracy and false alerts |
| `distracted_driver_colab.ipynb` | The whole pipeline in one Colab notebook (see below) |

## Running everything on Google Colab

`distracted_driver_colab.ipynb` contains the code above plus the full experiment grid and every analysis for the
poster and report. It needs no local setup:

1. Upload it to Colab and pick **Runtime → Change runtime type → T4 GPU**.
2. Create an API token on kaggle.com → Settings → API and add it as the Colab secret `KAGGLE_API_TOKEN`
   (key icon in the left sidebar). Accept the competition rules on Kaggle once; nothing is ever submitted.
3. **Runtime → Run all.**

It downloads and prepares the data, rebuilds the same `splits.csv` (and checks that it matches), trains 9 setups on
5 folds, and saves runs, figures and tables to `MyDrive/comp576/`. Re-running skips finished work. Besides the
models above, it adds a ResNet-18 trained from scratch (to separate ImageNet pretraining from architecture),
driver-focused cropping with a person detector, a near-duplicate leakage analysis, Grad-CAM, and per-driver results.
The best model trained on the driver split is copied to `MyDrive/comp576/export/` for `demo.py --run`.

## 1. Setup (Windows, NVIDIA GPU)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line must print `True`. If it prints `False`, update the NVIDIA driver and reinstall torch.
If `Activate.ps1` is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once,
or call `.venv\Scripts\python.exe` directly instead of `python`.

## 2. Get the data (~4 GB)

1. On https://www.kaggle.com/competitions/state-farm-distracted-driver-detection click **Join / I Understand and Accept** on the Rules tab (required before downloading).
2. Either download the zip from the Data tab in your browser, or use the Kaggle CLI (needs your API token in `%USERPROFILE%\.kaggle\kaggle.json`):
   ```powershell
   kaggle competitions download -c state-farm-distracted-driver-detection
   ```
3. Unzip into `state-farm/` so you have `state-farm/imgs/train/c0 ... c9/` and `state-farm/driver_imgs_list.csv`.

`imgs/test` has no labels. Ignore it: all train/val/test sets come from `imgs/train`.

## 3. Prepare (once)

```powershell
python preprocess.py --src state-farm/imgs/train --dst data/train_320
python make_splits.py --csv state-farm/driver_imgs_list.csv --img-root data/train_320
```

Commit `splits.csv` so everyone uses identical splits. `make_splits.py` prints the train/val/test
sizes, drivers and class balance for every fold and stops if any driver is in more than one
set of the driver split. `load_split` runs the same check every time training or evaluation loads a split.

## 4. First milestone: the generalization gap

```powershell
python train.py --model resnet18 --split driver --fold 0
python train.py --model resnet18 --split random --fold 0
python evaluate.py --run runs/resnet18_noaug_driver_f0_s0
python evaluate.py --run runs/resnet18_noaug_random_f0_s0
```

Compare the two rows in `runs/summary.csv`. The random split will look much better because
near-identical frames of the same driver land in both train and test.

## 5. Experiment grid

Vary `--model {simple,resnet18}`, `--augment` / `--augment robust`, `--split {driver,random}`, `--fold 0..4`, `--seed`.
Run folders are named from the settings, e.g. `runs/simple_aug_driver_f3_s0`.

- Choose models and settings using **validation** results only.
- For final numbers, run all 5 folds and report mean ± std, then `evaluate.py --run ... --test`.

## 6. Webcam demo

```powershell
python demo.py --run runs/resnet18_aug_driver_f0_s0          # press q to quit
python demo.py --run runs/resnet18_aug_driver_f0_s0 --source recording.mp4
python demo.py                                                # untrained placeholder model
```

The trained model is the one in `--run` (its `best.pt`); without `--run` the model is untrained.
The alert threshold is read from the run's `metrics.json` (run `evaluate.py` first).

**Camera placement is the biggest factor.** The model only knows the dataset's view: camera high on the passenger
side, about 45° to the driver, steering wheel visible. A different angle, a much closer or farther camera, or a
mirrored view makes it flag safe driving as distracted. The window shows exactly what the model sees:
- press **g** to overlay a dataset image and move the camera until the person lines up with it;
- frames are centre-cropped to 4:3 like the training images (`--no-aspect-crop` turns this off);
- camera on the driver's **left**? Add `--mirror`: frames are flipped to match the dataset and left/right
  predictions are swapped back, so they still name the real hand.

Every session is saved to `demo_logs/<time>_<run>/`: `frames.csv` has one row per frame (time, speed, all 10
probabilities, smoothed score, alert state) and `summary.json` has the settings and statistics, which are also
printed when the demo stops. While the window is open, press **0-9** to record what the person is actually doing
(the dataset's classes c0-c9, listed at start-up) and **u** when unknown. Labeled frames add accuracy, per-frame
recall and false-alarm rate, false alerts per minute of safe driving, and alert delay to the statistics.

```powershell
python demo_stats.py                       # statistics of every session, plus all of them pooled
python demo_stats.py demo_logs/<session>   # one session
```

## Gotchas

- **No plain horizontal flips**: flipping turns "texting - right" into "texting - left". `--augment robust`
  mirrors images only together with that label swap (`DriverDataset(mirror_p=...)`).
- **OpenCV frames are BGR**: `demo.py` converts them to RGB before the model sees them.
- The GTX 1650 has 4 GB of memory: batch size 32 at 224x224 fits. If you get out-of-memory errors, use `--batch-size 16`.
