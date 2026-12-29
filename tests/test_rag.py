"""End-to-end tests against a fake LM Studio server"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from chromadb.api.shared_system_client import SharedSystemClient
from streamlit.testing.v1 import AppTest

import config
from rag_system import RAGSystem

ROOT = Path(__file__).resolve().parent.parent


def make_pdf(path, *pages):
    """Write a minimal PDF with one line of text per page"""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET"
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    Path(path).write_bytes(out.encode("latin-1"))
    return str(path)


def embed(text):
    """Letter frequencies: enough for similar texts to be close"""
    return [float(text.lower().count(chr(c))) + 0.01 for c in range(ord("a"), ord("z") + 1)]


@pytest.fixture
def server(tmp_path, monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.requests.append((self.path, body))
            if self.path == "/v1/embeddings":
                data = [{"object": "embedding", "index": i, "embedding": embed(text)}
                        for i, text in enumerate(body["input"])]
                # Reversed, so that the client must respect the index
                reply = {"object": "list", "model": "e", "data": data[::-1],
                         "usage": {"prompt_tokens": 1, "total_tokens": 1}}
            else:
                reply = {"id": "1", "object": "chat.completion", "created": 1, "model": "m",
                         "choices": [{"index": 0, "finish_reason": "stop", "message": {
                             "role": "assistant", "content": self.server.answer}}]}
            payload = json.dumps(reply).encode()
            self.send_response(self.server.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    fake = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    fake.requests, fake.status = [], 200
    fake.answer = "<think>hmm</think>\nParis."
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    monkeypatch.setattr(config, "API_BASE", f"http://127.0.0.1:{fake.server_port}/v1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.chdir(tmp_path)
    yield fake
    fake.shutdown()
    fake.server_close()


def test_query_returns_answer_and_uploaded_file_name(server, tmp_path):
    rag = RAGSystem()
    path = make_pdf(tmp_path / "tmp123.pdf",
                    "The capital of France is Paris.", "short",
                    "Zebras jump quickly over lazy boxes.")
    assert rag.add_pdf(path, source="france.pdf") == 2  # The short page is skipped

    result = rag.query("The capital of France is", k=1)
    assert result["answer"] == "Paris."
    assert result["sources"] == [{"file": "france.pdf", "page": 1, "chunk": 0}]


def test_index_survives_restart(server, tmp_path):
    RAGSystem().add_pdf(make_pdf(tmp_path / "a.pdf", "The capital of France is Paris."))
    SharedSystemClient.clear_system_cache()  # Forces a real reopen from disk
    assert RAGSystem().vector_store.count() == 1


def test_adding_again_replaces_old_chunks(server, tmp_path):
    rag = RAGSystem()
    path = tmp_path / "a.pdf"
    make_pdf(path, "The first page of the old version.", "The second page of the old version.")
    rag.add_pdf(str(path))
    rag.add_pdf(str(path))
    assert rag.vector_store.count() == 2

    make_pdf(path, "The only page of the new version.")
    rag.add_pdf(str(path))
    assert [d.page_content for d in rag.vector_store.similarity_search("page", k=5)] == [
        "The only page of the new version."]


def test_directory_continues_after_broken_file(server, tmp_path):
    folder = tmp_path / "pdfs"
    folder.mkdir()
    (folder / "a_broken.pdf").write_bytes(b"not a pdf")
    make_pdf(folder / "b_good.pdf", "The capital of France is Paris.")
    chunks, files, errors = RAGSystem().add_pdfs_from_directory(str(folder))
    assert (chunks, files, list(errors)) == (1, 1, ["a_broken.pdf"])


def test_many_chunks_are_embedded_in_batches(server, tmp_path):
    pages = [f"This is the text of page number {i}." for i in range(130)]
    rag = RAGSystem()
    assert rag.add_pdf(make_pdf(tmp_path / "big.pdf", *pages)) == 130
    sizes = [len(body["input"]) for url, body in server.requests if url == "/v1/embeddings"]
    assert sizes == [64, 64, 2]


def test_empty_index_needs_no_model(server):
    assert RAGSystem().query("Anything?")["context_used"] is False
    assert server.requests == []


def test_cut_off_reasoning_is_an_error(server, tmp_path):
    rag = RAGSystem()
    rag.add_pdf(make_pdf(tmp_path / "a.pdf", "The capital of France is Paris."))
    server.answer = "<think>still thinking"
    with pytest.raises(RuntimeError, match="MAX_TOKENS"):
        rag.query("What is the capital?")


def test_system_check_reports_failure(server):
    rag = RAGSystem()
    assert rag.test_system() == {
        "llm_connection": True, "embedding_model": True, "vector_store": "Connected - 0 chunks"}
    server.status = 400
    status = rag.test_system()
    assert (status["llm_connection"], status["embedding_model"]) == (False, False)


def test_streamlit_app(server, tmp_path):
    import streamlit as st
    st.cache_resource.clear()
    folder = tmp_path / "pdfs"
    folder.mkdir()
    make_pdf(folder / "france.pdf", "The capital of France is Paris.")

    def click(label):
        next(b for b in app.button if b.label == label).click()
        app.run()
        assert not app.exception

    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    assert not app.exception
    app.sidebar.text_input[0].set_value(str(folder)).run()
    click("Process Directory")
    assert "Processed 1 files" in app.success[0].value

    app.main.text_input[0].set_value("What is the capital of France?").run()
    click("Ask Question")
    assert "Paris." in [m.value for m in app.markdown]
    assert any("france.pdf" in m.value for m in app.markdown)
    st.cache_resource.clear()
