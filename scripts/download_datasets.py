"""Download the public datasets the baseline model needs.

    python scripts/download_datasets.py            # both datasets
    python scripts/download_datasets.py --check    # only report what is present

Datasets (both small, public, no account needed):

1. Amazon reviews (training data), 13.1 MB
   Source: Hugging Face dataset "Data-Scientist-lucky/Amazon_Reviews"
   (Trustpilot reviews of Amazon; columns Reviewer Name, ..., Rating,
   Review Title, Review Text, Date of Experience)
   Saved to: raw_data/Amazon_Reviews.csv

2. TweetEval sentiment test split (evaluation only, never trained on), ~1.2 MB
   Source: github.com/cardiffnlp/tweeteval, datasets/sentiment/test_*.txt
   Saved to: raw_data/tweeteval/sentiment_test.csv  (columns text, label;
   0 = negative, 1 = neutral, 2 = positive)

Existing files are never overwritten. Each download is checked against the
row counts the project's notebooks recorded, so a different file is flagged.
"""

from __future__ import annotations

import argparse
import io
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx  # noqa: E402
import pandas as pd  # noqa: E402

from bparadigm.paths import AMAZON_RAW, TWEETEVAL_TEST  # noqa: E402

AMAZON_URL = (
    "https://huggingface.co/datasets/Data-Scientist-lucky/Amazon_Reviews/"
    "resolve/main/Amazon_Reviews.csv"
)
TWEETEVAL_BASE = (
    "https://raw.githubusercontent.com/cardiffnlp/tweeteval/"
    "4fbd22cd78421f05b1ecdb4fc5725bc7a7bd8f66/datasets/sentiment"
)
# Recorded by notebook 01 / notebook 05 on the original run.
AMAZON_EXPECTED_ROWS = 21214
TWEETEVAL_EXPECTED = {0: 3972, 1: 5937, 2: 2375}
MAX_BYTES = 100 * 1024 * 1024


def _get(url: str) -> bytes:
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response:
        response.raise_for_status()
        size = int(response.headers.get("content-length") or 0)
        if size > MAX_BYTES:
            raise SystemExit(f"Refusing {url}: {size / 1e6:.0f} MB is larger than expected.")
        if size:
            print(f"  downloading {size / 1e6:.1f} MB ...")
        data = b"".join(response.iter_bytes())
    return data


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".part") as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)


def check_amazon(path: Path = AMAZON_RAW) -> str:
    if not path.exists():
        return f"MISSING  {path}"
    from bparadigm.preprocessing import read_amazon_raw

    rows = len(read_amazon_raw(path))
    note = "matches the notebooks" if rows == AMAZON_EXPECTED_ROWS else (
        f"notebook 01 read {AMAZON_EXPECTED_ROWS:,} rows - this may be a different version"
    )
    return f"present  {path}  ({rows:,} rows; {note})"


def check_tweeteval(path: Path = TWEETEVAL_TEST) -> str:
    if not path.exists():
        return f"MISSING  {path}"
    counts = pd.read_csv(path, encoding="utf-8")["label"].value_counts().sort_index().to_dict()
    note = "matches the notebooks" if counts == TWEETEVAL_EXPECTED else (
        f"notebook 05 expected {TWEETEVAL_EXPECTED}"
    )
    return f"present  {path}  (labels {counts}; {note})"


def download_amazon(path: Path = AMAZON_RAW) -> None:
    if path.exists():
        print(f"Amazon reviews already present: {path}")
        return
    print(f"Amazon reviews <- {AMAZON_URL}")
    _write_atomic(path, _get(AMAZON_URL))
    print(" ", check_amazon(path))


def download_tweeteval(path: Path = TWEETEVAL_TEST) -> None:
    if path.exists():
        print(f"TweetEval already present: {path}")
        return
    print(f"TweetEval sentiment test <- {TWEETEVAL_BASE}")
    texts = _get(f"{TWEETEVAL_BASE}/test_text.txt").decode("utf-8").split("\n")
    labels = [int(x) for x in _get(f"{TWEETEVAL_BASE}/test_labels.txt").decode("utf-8").split() if x]
    # Strip the trailing space every line has in the raw .txt files.
    frame = pd.DataFrame({"text": [t.strip() for t in texts[: len(labels)]], "label": labels})
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    _write_atomic(path, buffer.getvalue().encode("utf-8"))
    print(" ", check_tweeteval(path))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="only report what is present")
    args = parser.parse_args(argv)
    if not args.check:
        for step in (download_amazon, download_tweeteval):
            try:
                step()
            except httpx.HTTPError as exc:
                print(f"  download failed: {exc}. See PROJECT_COMPLETION_GUIDE.md, section 7.")
    print("\nDataset status:")
    print(" ", check_amazon())
    print(" ", check_tweeteval())


if __name__ == "__main__":
    main()
