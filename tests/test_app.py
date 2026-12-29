import json
from pathlib import Path
from types import SimpleNamespace

import groq
import httpx
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parent.parent
REQUEST = httpx.Request("POST", "http://groq.test")
SPEECH = {"speaker": "Jane Doe", "party": "Australian Greens", "house": "representatives", "date": "2025-03-01",
          "major": "BILLS", "minor": "Housing Bill", "url": "http://parlinfo.test/whole-day",
          "text": "Rent rose from $400 to $600."}
CHUNKS = pd.DataFrame([
    {**SPEECH, "id": "uk.org.publicwhip/debate/2025-03-01.3.1", "chunk_id": "a#0"},
    {**SPEECH, "id": "uk.org.publicwhip/lords/2025-03-01.4.2", "chunk_id": "b#0", "house": "senate", "party": "PRES"},
])


@pytest.fixture
def ask(monkeypatch):
    calls, downloads = [], []

    def run(question, reply):
        def create(*args, **kwargs):
            calls.append(kwargs)
            if isinstance(reply, Exception):
                raise reply
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

        read_parquet = pd.read_parquet
        monkeypatch.setenv("GROQ_API_KEY", "test")
        monkeypatch.setattr("search.Searcher", lambda: SimpleNamespace(search=lambda q: [0, 1]))
        monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: downloads.append(a))
        monkeypatch.setattr(pd, "read_parquet",
                            lambda p, **k: CHUNKS if str(p) == "data/chunks.parquet" else read_parquet(p, **k))
        monkeypatch.setattr("groq.resources.chat.completions.Completions.create", create)
        st.cache_resource.clear()
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        app.text_input[0].set_value(question).run()
        app.groq_calls, app.downloads = len(calls), len(downloads)
        return app

    yield run
    st.cache_resource.clear()


def reply(*sentences):
    return json.dumps({"found": True, "sentences": [{"text": t, "cites": c} for t, c in sentences]})


def markdown(app):
    return "\n".join(m.value for m in app.markdown)


def test_dollar_amounts_are_not_rendered_as_maths(ask):
    shown = markdown(ask("rent?", reply(("It went from $400 to $600.", [1]))))
    assert r"It went from \$400 to \$600. [1]" in shown
    assert r"Rent rose from \$400 to \$600." in shown


@pytest.mark.parametrize("failure", [
    groq.BadRequestError("json_validate_failed", response=httpx.Response(400, request=REQUEST), body=None),
    groq.APITimeoutError(REQUEST),
    '{"found": tr',
    None,
    "[]",
    '{"found": true, "sentences": [{"text": "A.", "cites": null}]}',
    '{"found": true, "sentences": [{"cites": [1]}]}',
])
def test_failed_answer_shows_sources_not_a_traceback(ask, failure):
    app = ask("rent?", failure)
    assert not app.exception
    assert "did not return a usable answer" in app.warning[0].value
    assert "Rent rose" in markdown(app)


def test_uncited_sentences_are_not_shown(ask):
    shown = markdown(ask("rent?", reply(("Rent rose.", [1]), ("Made up.", []))))
    assert "Rent rose. [1]" in shown
    assert "Made up." not in shown


@pytest.mark.parametrize("content", [reply(("Made up.", [])), reply()])
def test_answer_without_any_citation_is_a_failure(ask, content):
    app = ask("rent?", content)
    assert "Made up." not in markdown(app)
    assert "did not return a usable answer" in "".join(w.value for w in app.warning)


def test_blank_question_does_not_call_the_model(ask):
    assert ask("   ", reply(("Rent rose.", [1]))).groq_calls == 0


def test_presiding_officers_are_not_shown_as_party_codes(ask):
    labels = [e.label for e in ask("rent?", reply(("Rent rose.", [1]))).expander]
    assert labels[1].startswith("[2] Jane Doe (President of the Senate)")


def test_partial_index_download_is_retried(ask, monkeypatch, tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data/chunks.parquet").touch()
    for name in ("examples.json", "eval"):
        (tmp_path / name).symlink_to(ROOT / name)
    monkeypatch.chdir(tmp_path)
    assert ask("rent?", reply(("Rent rose.", [1]))).downloads == 1
