"""RoBERTa sentiment model (Model 1 of the original BrandParadigm design).

Brought over from the 14 July ``brandparadigm`` package and adapted to this
project: it trains on the same Amazon split as the baseline and MiniLM
(raw_data/processed/train.csv / test.csv), evaluates on TweetEval, records
run metadata, and works with transformers 5.

    labels.py   binary label scheme + TweetEval decoding
    text.py     cleaning (bparadigm.sentiment.clean_text + HTML stripping)
    data.py     load / sample the training and evaluation CSVs
    dataset.py  tokenised datasets for the Trainer
    model.py    load the base checkpoint or a fine-tuned one
    train.py    generic sequence-classifier trainer + RoBERTa entry point
    evaluate.py metrics, reports, batched inference
    predict.py  SentimentPredictor for inference

Nothing here downloads a model at import time. The base checkpoint
(cardiffnlp/twitter-roberta-base-sentiment, ~500 MB) is only downloaded when
scripts/train_roberta.py is run.
"""
