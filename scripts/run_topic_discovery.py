"""Discover discussion topics in Reddit posts with BERTopic (notebook 08 as a script).

    python scripts/run_topic_discovery.py
    python scripts/run_topic_discovery.py --input raw_data/processed/reddit_enriched.csv
    python scripts/run_topic_discovery.py --names my_topic_names.json --model-dir models/topic_model

Input : raw_data/reddit/reddit_sentiment.csv  (scripts/predict.py; needs a 'text' column)
        or any CSV with 'text' (e.g. reddit_enriched.csv = the notebook-08 corpus)
Output: models/topic_model/                    saved BERTopic (safetensors), topic_names.json,
                                               run_metadata.json
        raw_data/processed/topic_discovery/    reddit_brand.csv   filtered corpus
                                               reddit_topics.csv  corpus + topic, topic_name
                                               topic_info.csv     every topic: size, words, example
                                               topic_results.csv  dashboard contract (named topics)
                                               topic_names_template.json  edit, then rerun with --names

The research record raw_data/processed/topic_results.csv (from notebook 08) is
never overwritten: new runs go to raw_data/processed/topic_discovery/.

Needs requirements_ml.txt. The first run downloads the embedding model
all-MiniLM-L6-v2 (~90 MB) into the Hugging Face cache; fitting ~2,500 posts
takes a few minutes on a laptop CPU. BERTopic results differ slightly between
machines and runs, so topic ids/names must be reviewed for each new model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from bparadigm.paths import PROCESSED, REDDIT_RAW, TOPIC_DIR, TOPIC_RESULTS  # noqa: E402
from bparadigm.run_metadata import describe_dataset, record_training_run, utc_now  # noqa: E402
from bparadigm.topic_model import (  # noqa: E402
    MIN_CHARS,
    TopicModelConfig,
    apply_topic_names,
    build_corpus,
    default_topic_names,
    fit_topic_model,
    load_topic_names,
    save_topic_model,
    topic_info_frame,
    topic_results_frame,
    validate_topic_names,
)
from bparadigm.utils import read_yaml, set_seed  # noqa: E402

DEFAULT_OUT_DIR = PROCESSED / "topic_discovery"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "topic_model_config.yaml"


def run(df: pd.DataFrame, *, config: TopicModelConfig, out_dir: Path, model_dir: Path,
        names_path: Path | None = None, min_chars: int = MIN_CHARS,
        embedding_model=None, input_path: Path | None = None,
        save_embedding_model_name: str | None = None) -> dict:
    """Run the full topic-discovery step and write every output. Returns a summary.

    ``embedding_model`` overrides the Sentence-Transformers model (tests pass
    a small offline scikit-learn embedder).
    """
    if out_dir.resolve() == TOPIC_RESULTS.parent.resolve():
        raise SystemExit(f"--out-dir must not be {TOPIC_RESULTS.parent}: that would overwrite "
                         "the notebook-08 research record. Use a sub-folder.")
    started_at = utc_now()
    set_seed(config.random_state)

    corpus = build_corpus(df, min_chars=min_chars)
    if len(corpus) < config.min_topic_size * 2:
        raise SystemExit(f"Only {len(corpus)} documents after filtering; need at least "
                         f"{config.min_topic_size * 2} for min_topic_size={config.min_topic_size}.")

    model, topics = fit_topic_model(corpus["text"].astype(str).tolist(), config,
                                    embedding_model=embedding_model)
    info = topic_info_frame(model)

    if names_path is not None:
        names = load_topic_names(names_path)
        validate_topic_names(names, info)
        # Topics missing from the file keep their automatic name.
        names = {**default_topic_names(info), **names}
    else:
        names = default_topic_names(info)

    topics_df = apply_topic_names(corpus, topics, names)
    results = topic_results_frame(info, names)

    out_dir.mkdir(parents=True, exist_ok=True)
    corpus.to_csv(out_dir / "reddit_brand.csv", index=False)
    topics_df.to_csv(out_dir / "reddit_topics.csv", index=False)
    info.to_csv(out_dir / "topic_info.csv", index=False)
    results.to_csv(out_dir / "topic_results.csv", index=False)
    template = {"_note": "Edit names (null drops a topic) and rerun with --names. "
                         "Ids belong to the model saved in this run only."}
    template.update({str(k): v for k, v in default_topic_names(info).items()})
    (out_dir / "topic_names_template.json").write_text(json.dumps(template, indent=2),
                                                       encoding="utf-8")

    save_topic_model(model, model_dir, names=names,
                     embedding_model_name=save_embedding_model_name
                     if save_embedding_model_name is not None else config.embedding_model)

    n_topics = int((info["topic_id"] != -1).sum())
    n_outliers = int(sum(1 for t in topics if t == -1))
    summary = {
        "documents": int(len(corpus)),
        "topics": n_topics,
        "outliers": n_outliers,
        "outlier_share": round(n_outliers / len(corpus), 4),
        "named_topics_kept": int(len(results)),
    }
    record_training_run(
        model_name="topic-bertopic",
        model_type="bertopic",
        model_dir=model_dir,
        model_config=config.to_dict(),
        training_settings={"min_chars": min_chars,
                           "topic_names": str(names_path) if names_path else "automatic"},
        datasets=[describe_dataset(input_path, "input", len(df), corpus_documents=len(corpus))
                  if input_path else {"role": "input", "path": None, "rows_used": len(df)}],
        started_at=started_at,
        finished_at=utc_now(),
        metrics=summary,
    )
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="BERTopic topic discovery on Reddit posts.")
    parser.add_argument("--input", type=Path, default=REDDIT_RAW)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model-dir", type=Path, default=TOPIC_DIR)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="YAML with TopicModelConfig fields (default: notebook-08 settings)")
    parser.add_argument("--names", type=Path, default=None,
                        help="JSON {topic_id: name|null} written for THIS model")
    parser.add_argument("--min-chars", type=int, default=MIN_CHARS)
    args = parser.parse_args(argv)

    if not args.input.exists():
        raise SystemExit(
            f"Input not found: {args.input}\n"
            "Create it with scripts/run_preprocessing.py then scripts/predict.py, or pass "
            "--input raw_data/processed/reddit_enriched.csv to re-model the notebook-08 corpus."
        )
    config = TopicModelConfig.from_dict(read_yaml(args.config)) if args.config.exists() \
        else TopicModelConfig()

    df = pd.read_csv(args.input)
    print(f"Loaded {len(df):,} posts from {args.input}")
    print(f"Embedding model: {config.embedding_model} (downloaded on first use, ~90 MB)")
    summary = run(df, config=config, out_dir=args.out_dir, model_dir=args.model_dir,
                  names_path=args.names, min_chars=args.min_chars, input_path=args.input)
    print(json.dumps(summary, indent=2))
    print(f"\nOutputs: {args.out_dir}\nModel:   {args.model_dir}")
    print("Review topic_info.csv, name topics in topic_names_template.json, then rerun with --names.")


if __name__ == "__main__":
    main()
