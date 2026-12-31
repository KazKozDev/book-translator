"""Regression cases for style instructions and Prepare / review follow-ups."""

import json
import threading

import pytest

import translator as app
from translator import BookTranslator


@pytest.mark.parametrize('lang,text', [
    ('zh', '他沿着小路一直走到了山脚下的那座村庄。'),
    ('ja', '小さな駅を出ると雨が降り始めました。'),
    ('ko', '우리는 어두운 거리를 지나 기차역으로 향했다.'),
    ('it', 'Passi silenziosi attraversavano corridoi interminabili.'),
    ('pt', 'Sombras silenciosas atravessavam corredores intermináveis.'),
])
def test_untranslated_passages_without_function_words(lang, text):
    assert BookTranslator._copied_passage(text, 'Once upon a time. ' + text, lang)
    assert not BookTranslator._copied_passage(text, 'A train left the station.', lang)
    assert not BookTranslator._copied_passage('Tokyo 1947', 'Tokyo 1947', lang)


def test_short_glossary_target_requires_the_whole_approved_span():
    source = 'International Business Machines'
    agreed = {(source.casefold(), 'ibm')}
    edit = dict(span=source, replacement='IBM', type='terminology', severity='major')
    validate = BookTranslator.validate_estimate_spans
    assert validate([edit], source, agreed_pairs=agreed) == [edit]
    larger = source + ' hired twelve people.'
    assert not validate([{**edit, 'span': larger}], larger, agreed_pairs=agreed)
    assert not validate([edit], source)


def test_style_changes_the_prompt_and_cache_for_both_passes():
    model = BookTranslator()
    before = model._prompt_fingerprint('fiction')
    model.style_instructions = 'Keep the informal tone.'
    context = app._translation_context(model.terminology, 'Hello', model.style_instructions)
    assert model.style_instructions in context
    after = model._prompt_fingerprint('fiction')
    assert before != after != model._prompt_fingerprint('poetry')
    assert model._stage2_cache_model(before) != model._stage2_cache_model(after)


def test_adjudication_checks_pause_between_calls(monkeypatch):
    model = BookTranslator()
    trace = []
    monkeypatch.setattr(model, 'cluster_review_groups', lambda *args: list(range(13)))
    monkeypatch.setattr(model, '_adjudicate_batch', lambda t, l, groups: trace.append(len(groups)) or [])
    model.checkpoint = lambda: trace.append('check')
    model.adjudicate_entity_clusters('', 'en', [])
    assert trace == ['check', 6, 'check', 6, 'check', 1]


def test_paused_prepare_replaces_stale_reader_and_delivers_result():
    run = 'prepare-' + 'b' * 32
    app.register_pause_event(run)
    app._emit_progress(run, {'progress': 1})
    old = app._sse_from_progress_queue(run)
    next(old)
    assert app.pause_run(run)
    client = app.app.test_client()
    response = client.post(f'/prepare/{run}/reconnect', buffered=False)
    assert response.status_code == 200
    assert list(old) == []
    assert app.is_run_paused(run)
    assert client.post(f'/resume/{run}').status_code == 200
    app._emit_progress(run, {'stage': 'completed', 'glossary': 'Rose => Rosa'})
    app._emit_progress(run, app._PROGRESS_SENTINEL)
    events = [json.loads(line[6:]) for line in response.get_data(as_text=True).splitlines() if line]
    assert events[0]['paused'] and events[-1]['glossary'] == 'Rose => Rosa'
    assert run not in app.RUN_PAUSE_EVENTS
    assert client.post(f'/prepare/{run}/reconnect').status_code == 404


def test_pausing_a_diagnostic_is_independent_and_cleans_up():
    run = 'aux-' + 'd' * 32
    reached = threading.Event()
    finished = threading.Event()

    @app.pausable_request
    def check():
        app.pause_run(run)
        reached.set()
        app._request_checkpoint()
        finished.set()

    def worker():
        with app.app.test_request_context(headers={'X-Run-Id': run}):
            check()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        assert reached.wait(3)
        assert not finished.wait(.05)
    finally:
        app.resume_run(run)
        thread.join(3)
    assert finished.is_set()
    assert run not in app.RUN_PAUSE_EVENTS
