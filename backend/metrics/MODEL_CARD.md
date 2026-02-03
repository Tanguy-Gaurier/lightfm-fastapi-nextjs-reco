# Model Card (RetailRocket Hybrid LightFM)

## Summary
- Model: LightFM hybrid (implicit feedback) with item features + WARP loss
- Goal: strong offline ranking metrics with a simple, reproducible training pipeline

## Data
- Dataset: RetailRocket (events + item properties + category tree)
- Sampling: full dataset (no max caps) unless stated below

## Training
- Date (UTC):
- Hardware:
- Runtime: Colab CPU / VM
- Command:

```
python scripts/train.py \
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

## Metrics (from backend/metrics/latest.json)
- precision@10:
- recall@10:
- AUC:
- MRR:
- n_users:
- n_items:
- n_interactions:

## Notes
- Any fallback caps used (max-events/max-users/max-items):
- Runtime duration:
