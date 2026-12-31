import io
import json
import threading
import urllib.request
from hashlib import sha256
from http.server import ThreadingHTTPServer

import pytest

from verseboat import __main__ as cli
from verseboat import server


def test_checked_download(tmp_path, monkeypatch):
    blob = b"mock public checkpoint"
    (tmp_path / "weights.sha256").write_text(sha256(blob).hexdigest())
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    target = tmp_path / "models/test.npz"
    monkeypatch.setattr(urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(b"broken"))
    with pytest.raises(ValueError):
        cli.download(target)
    assert not target.exists()
    monkeypatch.setattr(urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(blob))
    cli.download(target)
    assert target.read_bytes() == blob
    target.write_bytes(b"existing")
    with pytest.raises(ValueError):
        cli.download(target)
    assert target.read_bytes() == b"existing"


def test_local_desk(monkeypatch):
    monkeypatch.setattr(server, "compose", lambda model, vocab, req: {"title": req.title})
    with ThreadingHTTPServer(("127.0.0.1", 0), server.handler(None, None)) as http:
        base = f"http://127.0.0.1:{http.server_port}"
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            for asset in ("/", "/style.css", "/ink.svg", "/app.js"):
                with urllib.request.urlopen(base + asset, timeout=4) as response:
                    assert response.read() and response.status == 200
            request = urllib.request.Request(
                base + "/compose",
                data=json.dumps({"title": "春江"}).encode(),
                headers={"Content-Type": "application/json", "Origin": base},
            )
            with urllib.request.urlopen(request, timeout=4) as response:
                assert json.load(response)["title"] == "春江"
            request.add_header("Origin", "https://example.org")
            with pytest.raises(urllib.error.HTTPError) as response:
                urllib.request.urlopen(request, timeout=4)
            assert response.value.code == 403
        finally:
            http.shutdown()
            thread.join(timeout=4)
