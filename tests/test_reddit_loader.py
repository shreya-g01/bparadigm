import importlib
import json

import pytest
import zstandard as zstd

from bparadigm import reddit_loader


def test_import_has_no_side_effects(capsys):
    # The module used to open ../raw_data/reddit/RS_2019-04.zst at import time.
    importlib.reload(reddit_loader)
    assert capsys.readouterr().out == ""


def _write_zst(path, lines: list[bytes], **compress_kwargs):
    path.write_bytes(zstd.ZstdCompressor(**compress_kwargs).compress(b"\n".join(lines) + b"\n"))
    return path


def _post(subreddit="apple", **extra):
    return json.dumps({"subreddit": subreddit, "title": "t", "selftext": "s",
                       "score": 3, "created_utc": 1554077368, **extra}).encode()


def test_stream_skips_malformed_lines(tmp_path):
    archive = _write_zst(tmp_path / "rs.zst", [
        _post(),
        b"{not json",
        b"",
        b"[1, 2, 3]",                     # valid JSON, not a submission
        b'{"subreddit": "apple", "title": "caf\xff"}',  # invalid UTF-8 byte
        _post("samsung"),
    ])
    records = list(reddit_loader.reddit_stream(archive))
    assert [r["subreddit"] for r in records] == ["apple", "apple", "samsung"]
    assert all(isinstance(r, dict) for r in records)


def test_stream_handles_long_window_archives(tmp_path):
    # Pushshift dumps use --long=31; default decompressor settings reject them.
    params = zstd.ZstdCompressionParameters.from_level(3, window_log=28)
    archive = tmp_path / "long.zst"
    archive.write_bytes(zstd.ZstdCompressor(compression_params=params).compress(_post() + b"\n"))
    assert len(list(reddit_loader.reddit_stream(archive))) == 1


@pytest.mark.parametrize(
    "post",
    [
        {"subreddit": None, "title": "x"},
        {"title": "x"},
        "not a dict",
        {"subreddit": "cooking", "title": "x"},
    ],
)
def test_filter_post_rejects_invalid(post):
    assert reddit_loader.filter_post(post, reddit_loader.TARGET_SUBREDDITS) is None


def test_filter_post_normalises_fields():
    row = reddit_loader.filter_post(
        {"subreddit": "Apple", "title": "  Title ", "selftext": None, "score": "7", "created_utc": 1},
        reddit_loader.TARGET_SUBREDDITS,
    )
    assert row == {"title": "Title", "selftext": "", "text": "Title",
                   "subreddit": "apple", "score": 7, "created_utc": 1}
    bad_score = reddit_loader.filter_post({"subreddit": "apple", "score": "n/a"}, {"apple"})
    assert bad_score["score"] == 0


def test_load_and_save_dataset(tmp_path):
    archive = _write_zst(tmp_path / "rs.zst", [_post(), _post("cooking"), _post("android"), _post()])
    df = reddit_loader.load_reddit_dataset(archive, sample_size=2)
    assert list(df.columns) == reddit_loader.OUTPUT_COLUMNS
    assert len(df) == 2
    assert list(df["subreddit"]) == ["apple", "android"]
    assert (df["text"] == "t s").all()

    out = tmp_path / "nested" / "reddit_raw.csv"
    reddit_loader.save_reddit_dataset(df, out)
    assert out.exists()
