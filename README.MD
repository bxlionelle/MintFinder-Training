# MintFinder Training Pipeline

Python pipeline for training the hybrid MobileNetV2 + Hu Moments/Canny leaf
classifier used by the MintFinder app.

## Dataset setup (required before training)

Dataset images are **not included in this repo** (kept out via `.gitignore`
to avoid bloating the repository with thousands of photos). Before running
`train_model.py`, you need to set up the dataset folder yourself:

1. Create a folder named exactly `Model Training` inside this project
   directory (same level as `train_model.py`).
2. Inside it, create 4 subfolders, one per class:

```
Model Training/
├── cat_whiskers/
├── lemon_basil/
├── mojito_mint/
└── unknown/
```

3. Paste your leaf images into the matching subfolder. Supported formats:
   `.jpg`, `.jpeg`, `.png`, `.heic`, `.heif` (HEIC/HEIF from iPhones is
   automatically converted during training - see `pillow-heif` in
   `requirements.txt`).

Folder name matching is **case-insensitive and ignores spaces/underscores**,
so `CAT WHISKERS`, `Cat_Whiskers`, and `cat_whiskers` all work the same -
you don't need to rename anything if your folders came out differently.

4. Open `train_model.py` and check the `DATASET_DIR` line near the top -
   update it to match wherever your `Model Training` folder actually lives
   on your machine:

```python
DATASET_DIR = r"C:\path\to\your\Model Training"
```

## Setup

```
setup_env.bat        # creates venv, installs requirements.txt
```

or manually:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Training

```
python train_model.py
```

This will:
- Normalize all dataset images to clean RGB JPEG (fixes PNG/HEIC/CMYK
  issues that can crash training)
- Extract classical features (CLAHE + Otsu + Hu Moments + Canny)
- Train in two phases (frozen backbone, then fine-tuning)
- Export everything to `output/`: `model.tflite`, `scaler.json`,
  `label_map.json`, evaluation plots, and the classification report

## Predicting

```
python predict.py path\to\image.jpg
python predict_webcam.py     # live webcam classification
```

Both require `output/` to already exist (i.e., training must be run at
least once first).