import hashlib
import http.server
import threading

import pytest

from bparadigm import model_store
from bparadigm.model_store import ModelDownloadError, ensure_model_file

PAYLOAD = b"pretend-joblib-bytes" * 100
SHA = hashlib.sha256(PAYLOAD).hexdigest()


@pytest.fixture
def server():
    """Tiny local HTTP server; tests call it through an https URL rewrite."""
    seen = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            seen["auth"] = self.headers.get("Authorization")
            if self.path == "/model.joblib":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(PAYLOAD)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *args):
            pass

    httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"127.0.0.1:{httpd.server_port}", seen
    httpd.shutdown()


@pytest.fixture
def plain_http(monkeypatch):
    """Let the https-only code reach the local plain-HTTP test server."""
    real_stream = model_store.httpx.stream

    def stream(method, url, **kwargs):
        return real_stream(method, url.replace("https://", "http://", 1), **kwargs)

    monkeypatch.setattr(model_store.httpx, "stream", stream)


def test_missing_without_url(tmp_path):
    assert ensure_model_file(tmp_path / "m.joblib", None, None) == "missing"


def test_existing_file_is_used_and_verified(tmp_path):
    path = tmp_path / "m.joblib"
    path.write_bytes(PAYLOAD)
    assert ensure_model_file(path, None, SHA) == "local"
    with pytest.raises(ModelDownloadError, match="does not match"):
        ensure_model_file(path, None, "0" * 64)


def test_download_verifies_checksum_and_sends_token(tmp_path, server, plain_http):
    host, seen = server
    path = tmp_path / "models" / "baseline" / "model.joblib"
    source = ensure_model_file(path, f"https://{host}/model.joblib", SHA.upper(), token="hf_x")
    assert source == "downloaded"
    assert path.read_bytes() == PAYLOAD
    assert seen["auth"] == "Bearer hf_x"
    assert not list(path.parent.glob(".download-*"))  # temp file cleaned up


def test_checksum_mismatch_discards_download(tmp_path, server, plain_http):
    host, _ = server
    path = tmp_path / "model.joblib"
    with pytest.raises(ModelDownloadError, match="does not match"):
        ensure_model_file(path, f"https://{host}/model.joblib", "0" * 64)
    assert not path.exists()
    assert not list(tmp_path.glob(".download-*"))


def test_http_error_reported_without_query_string(tmp_path, server, plain_http):
    host, _ = server
    with pytest.raises(ModelDownloadError, match="HTTP 404") as info:
        ensure_model_file(tmp_path / "m.joblib", f"https://{host}/nope?sig=secret", SHA)
    assert "secret" not in str(info.value)


def test_requires_https_and_checksum(tmp_path):
    with pytest.raises(ModelDownloadError, match="https"):
        ensure_model_file(tmp_path / "m.joblib", "http://example.com/m.joblib", SHA)
    with pytest.raises(ModelDownloadError, match="SHA256"):
        ensure_model_file(tmp_path / "m.joblib", "https://example.com/m.joblib", None)


def test_unreachable_host(tmp_path, plain_http):
    with pytest.raises(ModelDownloadError, match="download failed"):
        ensure_model_file(tmp_path / "m.joblib", "https://127.0.0.1:9/m.joblib", SHA, timeout=2)
