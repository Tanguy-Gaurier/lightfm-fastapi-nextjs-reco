# Colab Full Training Guide (CPU)

LightFM is CPU-bound. Use Colab **CPU** runtime; GPU/TPU won't help.

Notebook version: `backend/colab_reco_train.ipynb`

## 1) Runtime
In Colab: `Runtime` -> `Change runtime type` -> `Hardware accelerator: None (CPU)`.
If you see a **High-RAM** option, pick it.

## 2) Get the dataset from your PC
Option A (quick upload)
```
from google.colab import files
files.upload()  # Upload ecommerce-dataset.zip from your computer
```

Option B (Google Drive)
```
from google.colab import drive
drive.mount('/content/drive')
# Then copy ecommerce-dataset.zip into /content from Drive
!cp /content/drive/MyDrive/ecommerce-dataset.zip /content/
```

## 3) Clone the repo
```
!git clone <your_repo_url> reco-engine
%cd reco-engine/backend
```

## 4) Install deps
```
!pip install -r requirements.txt
```

## 5) Prepare data
```
!python scripts/prepare_data.py --zip /content/ecommerce-dataset.zip --out ./data
```

## 6) Full training (recommended baseline)
```
!python scripts/train.py \
  --events ./data/events_prepared.csv \
  --properties ./data/item_properties_prepared.csv \
  --categories ./data/category_tree_prepared.csv \
  --out ./artifacts \
  --metrics-out ../metrics/latest.json \
  --loss warp \
  --components 64 \
  --epochs 20 \
  --learning-rate 0.05 \
  --user-alpha 1e-6 \
  --item-alpha 1e-6 \
  --threads 8 \
  --evaluation-k 10
```

If it runs out of RAM, retry with:
```
  --max-events 2_000_000 \
  --max-users 200000 \
  --max-items 50000
```

## 7) Export artifacts (optional)
```
!tar -czf artifacts.tar.gz artifacts
```

## 8) Commit metrics after you pull back locally
`backend/metrics/latest.json` will be created in the repo.
