# Business-category topic classifier (Model 3)

## What it does
Assigns each post or review to one of seven business categories:
**Product Quality, Battery, Customer Service, Delivery, Pricing, Features, Design**.
Two candidates are trained on the same labelled data and compared on macro-F1:
TF-IDF + logistic regression (scikit-learn) and fine-tuned DistilBERT.

## Why there is no trained model yet
Training needs posts that **people** have labelled with these categories.
The project has none:

* Amazon/TweetEval labels are sentiment (positive/negative), not categories.
* BERTopic topics are discovered without supervision. They do not map
  one-to-one onto the seven categories (e.g. "Apple–Qualcomm legal
  settlement" fits none, "Galaxy S10 reviews & battery life" fits two), so
  using them as labels would invent ground truth.

No labels are generated automatically. All code is written and tested with
small test fixtures, so training works as soon as real labels exist.

## How to complete it (about 2–4 hours of labelling)
1. Create a worksheet of real posts (15 per discovered topic, ~600 posts):
   ```
   python scripts/export_for_labelling.py --per-topic 15
   ```
   This writes `raw_data/labelled/to_label.csv` with an empty `category` column.
2. Open it in Excel and type one category per row (exact spelling above);
   leave the cell empty when none fits. Aim for **at least 20 posts per
   category** (the script refuses fewer) — 50+ is better.
3. Save as `raw_data/labelled/topic_categories.csv` (CSV UTF-8).
4. Train and compare:
   ```
   python scripts/train_topic_classifier.py                # scikit-learn only (seconds)
   python scripts/train_topic_classifier.py --model both   # + DistilBERT (~250 MB download)
   ```
   Results: `models/topic_classifier/selection.json` (best by macro-F1).
5. Restart the API: `/analyze` then fills the `category` field.
