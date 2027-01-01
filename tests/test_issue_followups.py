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


@pytest.mark.parametrize('lang,text', [
    ('zh', '他沿着小路回家。'),
    ('ja', '雨が降り始めた。'),
    ('ko', '우리는 집에 돌아갔다.'),
    ('it', 'Pioveva senza sosta.'),
    ('pt', 'Chovia sem parar.'),
])
def test_short_copied_sentence_reaches_review(monkeypatch, lang, text):
    model = BookTranslator()
    prompts = []
    monkeypatch.setattr(model, '_call_model', lambda prompt, **kw: prompts.append(prompt) or '[]')
    model.stage2_estimate(text, text, lang, 'en')
    assert 'Report it as one `untranslated`' in prompts[0]
    assert model._copied_passage('Before. ' + text, 'After. ' + text, lang)
    assert not model._copied_passage(text, 'It was raining.', lang)
    assert not model._copied_passage('Tokyo 1947', 'Tokyo 1947', lang)
    assert not model._copied_passage('New York City', 'New York City', lang)


def test_empty_review_gets_a_verified_translation_proposal(monkeypatch):
    model = BookTranslator()
    source = 'Pioveva senza sosta.'
    responses = iter(['[]', 'It rained nonstop.'])
    monkeypatch.setattr(model, '_call_model', lambda *args, **kw: next(responses))
    monkeypatch.setattr(model, 'stage2_verify', lambda *a, **k: (False, {'accepted': False}))
    final, _, details = model.stage2_reflection_improvement(source, source, 'it', 'en')
    assert details['issues'][0]['replacement'] == 'It rained nonstop.'
    assert details['verified']['accepted'] is False
    assert final == source


def test_recover_prepare_after_restart(tmp_path, monkeypatch):
    from io import BytesIO
    from types import SimpleNamespace

    monkeypatch.setattr(app, 'DB_PATH', str(tmp_path / 'jobs.db'))
    monkeypatch.setattr(app, 'UPLOAD_FOLDER', str(tmp_path))
    monkeypatch.setattr(app.requests, 'get', lambda *a, **k: SimpleNamespace(raise_for_status=lambda: None))
    app.init_db()
    client = app.app.test_client()
    stages = []

    def extract(self, text, progress_callback):
        stages.append('extract')
        progress_callback(0, 'Loading GLiNER')
        progress_callback(1, 'Done')
        return [], []

    def render(self, *args, **kwargs):
        stages.append('render')
        if len(stages) == 2:
            raise RuntimeError('interrupted')
        return []

    monkeypatch.setattr(BookTranslator, 'build_glossary_candidates', extract)
    monkeypatch.setattr(BookTranslator, 'propose_proper_noun_records', render)

    def start(text=b'An example.', **extra):
        return client.post('/prepare', data={
            'file': (BytesIO(text), 'fixture.txt'), 'sourceLanguage': 'en',
            'targetLanguage': 'es', 'model': 'local', **extra,
        })

    first = start()
    run = first.headers['X-Prepare-Id']
    events = [json.loads(line[6:]) for line in first.text.splitlines() if line.startswith('data: ')]
    assert events[0]['stage'] == 'loading'
    assert events[-1]['stage'] == 'error'
    assert run not in app.RUN_PAUSE_EVENTS
    app.init_db()
    assert start(b'Different book', recoverPrepare=run).status_code == 409
    assert start(recoverPrepare=run, model='other').status_code == 409
    recovered = start(recoverPrepare=run)
    assert '"stage": "completed"' in recovered.text
    assert stages == ['extract', 'render', 'render']
    assert start(recoverPrepare=run).status_code == 404


def test_pause_on_last_batch_persists_results_before_waiting(tmp_path, monkeypatch):
    from io import BytesIO
    import sqlite3
    from types import SimpleNamespace

    monkeypatch.setattr(app, 'DB_PATH', str(tmp_path / 'jobs.db'))
    monkeypatch.setattr(app, 'UPLOAD_FOLDER', str(tmp_path))
    monkeypatch.setattr(app.requests, 'get', lambda *a, **k: SimpleNamespace(raise_for_status=lambda: None))
    app.init_db()
    blocked = threading.Event()
    release = threading.Event()

    def hold(run):
        blocked.set()
        release.wait(5)

    def extract(self, text, progress_callback):
        progress_callback(1, 'Last batch')
        return [], []

    monkeypatch.setattr(BookTranslator, 'build_glossary_candidates', extract)
    monkeypatch.setattr(BookTranslator, 'propose_proper_noun_records', lambda *a, **kw: [])
    monkeypatch.setattr(app, 'run_pause_checkpoint', hold)
    resp = app.app.test_client().post('/prepare', data={
        'file': (BytesIO(b'Hello'), 'hello.txt'), 'sourceLanguage': 'en',
        'targetLanguage': 'es', 'model': 'local',
    }, buffered=False)
    try:
        assert blocked.wait(3)
        with sqlite3.connect(app.DB_PATH) as conn:
            state, = conn.execute('SELECT state FROM prepare_checkpoints').fetchone()
        assert 'candidates' in json.loads(state)
    finally:
        release.set()
        resp.get_data()


def test_mixed_draft_never_gets_whole_chunk_retranslation(monkeypatch):
    model = BookTranslator()
    calls = []
    monkeypatch.setattr(model, '_call_model', lambda prompt, **kw: calls.append(prompt) or '[]')
    source = 'Era notte. Pioveva senza sosta.'
    draft = 'It was night. Pioveva senza sosta.'
    model.stage2_estimate(source, draft, 'Italian', 'English')
    assert len(calls) == 1
    assert 'Part of the draft matches' in calls[0]
