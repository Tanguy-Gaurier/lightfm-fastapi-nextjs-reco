# Metrics

Store tracked metrics from full training runs here.

Recommended output path when training on a VM or Colab:

```
python scripts/train.py \
  --events ./data/events_prepared.csv \
  --properties ./data/item_properties_prepared.csv \
  --categories ./data/category_tree_prepared.csv \
  --out ./artifacts \
  --metrics-out ../metrics/latest.json
```

Commit `backend/metrics/latest.json` after a successful full run.
