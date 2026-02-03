# Reco Engine (RetailRocket)

Mini-projet moteur de recommandation hybride (LightFM + item features) avec API FastAPI et démo Next simple.

## Dataset
- RetailRocket events.csv (Kaggle)
- Placez `events.csv`, `item_properties.csv`, `category_tree.csv` dans `backend/data/`

Si vous avez le zip Kaggle, utilisez le script de préparation :
```
python scripts/prepare_data.py --zip ./data/ecommerce-dataset.zip --out ./data --max-events 2000000
```
Ce script crée :
- `events_prepared.csv`
- `item_properties_prepared.csv`
- `category_tree_prepared.csv`

Si vous avez déjà le dossier extrait (ex: `retailrocket recommender system dataset`) :
```
python scripts/prepare_data.py --raw-dir "./data/retailrocket recommender system dataset" --out ./data --max-events 2000000
```

## Installation (backend)
```
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Entraînement
```
python scripts/train.py \
  --events ./data/events_prepared.csv \
  --properties ./data/item_properties_prepared.csv \
  --categories ./data/category_tree_prepared.csv \
  --out ./artifacts
```

Pour suivre les métriques dans le repo, ajoutez :
```
  --metrics-out ../metrics/latest.json
```

Guide complet Colab: `backend/COLAB_RUN.md`  
Model card: `backend/metrics/MODEL_CARD.md`
Notebook Colab: `backend/colab_reco_train.ipynb`

Options rapides (pour itérer vite) :
```
python scripts/train.py \
  --events ./data/events_prepared.csv \
  --properties ./data/item_properties_prepared.csv \
  --categories ./data/category_tree_prepared.csv \
  --out ./artifacts \
  --max-users 20000 \
  --max-items 5000 \
  --epochs 10
```

## Entraînement “fast‑ok” (démo locale)
```
python scripts/train.py \
  --events ./data/events_prepared.csv \
  --properties ./data/item_properties_prepared.csv \
  --categories ./data/category_tree_prepared.csv \
  --out ./artifacts \
  --max-users 60000 \
  --max-items 15000 \
  --epochs 6 \
  --components 32 \
  --threads 8
```

## Entraînement “large” (Colab / machine plus puissante)
Exemple minimal sur Google Colab :
```
# 1) Clone
!git clone <ton_repo_url> reco-engine
%cd reco-engine/backend

# 2) Dépendances
!pip install -r requirements.txt

# 3) Kaggle (uploader kaggle.json dans /root/.kaggle/)
!pip install kaggle
!mkdir -p /root/.kaggle
!cp /content/kaggle.json /root/.kaggle/
!chmod 600 /root/.kaggle/kaggle.json
!kaggle datasets download -d retailrocket/ecommerce-dataset -p ./data

# 4) Préparation
!python scripts/prepare_data.py --zip ./data/ecommerce-dataset.zip --out ./data

# 5) Training large
!python scripts/train.py \
  --events ./data/events_prepared.csv \
  --properties ./data/item_properties_prepared.csv \
  --categories ./data/category_tree_prepared.csv \
  --out ./artifacts \
  --max-users 200000 \
  --max-items 50000 \
  --epochs 10 \
  --components 64 \
  --threads 8

# 6) Export artefacts
!tar -czf artifacts.tar.gz artifacts
```

## Lancer l'API
```
RECO_ARTIFACT_DIR=./artifacts uvicorn app.main:app --reload --port 8001
```

## Tester
```
curl "http://localhost:8001/health"
curl "http://localhost:8001/popular?k=10"
curl -X POST "http://localhost:8001/recommend/user" \
  -H "Content-Type: application/json" \
  -d '{"user_id": 12345, "k": 10, "filter_seen": true, "include_features": true, "max_features": 5}'
curl "http://localhost:8001/metrics"
```

## Frontend
```
cd frontend
npm install
NEXT_PUBLIC_API_URL=http://localhost:8001 npm run dev
```
