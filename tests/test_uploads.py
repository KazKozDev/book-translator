"""Decoding an uploaded book, which is where a wrong guess is silent.

A single-byte codepage cannot fail to decode: every byte maps to some
character. So none of these cases raise — they either return the book or return
mojibake, and only a test can tell the difference.
"""

from io import BytesIO
from pathlib import Path

import translator


def _written(tmp_path, name, text, encoding):
    path = tmp_path / name
    path.write_bytes(text.encode(encoding))
    return str(path)


RUSSIAN = 'Мистер Дурсль был директором фирмы «Граннингс».'
PORTUGUESE = 'Era uma vez um coração, à noite, com ção e ãs.'


def test_utf8_is_settled_without_guessing(tmp_path):
    assert translator.decode_text_file(
        _written(tmp_path, 'book.txt', RUSSIAN, 'utf-8'), 'ru') == RUSSIAN


def test_a_windows_notepad_bom_does_not_reach_the_text(tmp_path):
    """Plain utf-8 decoding keeps the BOM as an invisible first character, which
    then travels into the first chunk and the first glossary term."""
    path = _written(tmp_path, 'book.txt', '﻿Chapter One', 'utf-8')

    assert translator.decode_text_file(path, 'en') == 'Chapter One'


def test_cp1251_russian_survives_when_the_source_language_says_so(tmp_path):
    """Read as cp1252 this decodes cleanly into "Ìèñòåð Äóðñëü" — no exception,
    just a ruined book. The selected source language is what prevents it."""
    path = _written(tmp_path, 'book.txt', RUSSIAN, 'cp1251')

    assert translator.decode_text_file(path, 'ru') == RUSSIAN


def test_cp1252_portuguese_survives_too(tmp_path):
    """The same failure in the other direction: this file used to be decoded as
    cp1251, the only fallback there was, and came back as Cyrillic nonsense."""
    path = _written(tmp_path, 'book.txt', PORTUGUESE, 'cp1252')

    assert translator.decode_text_file(path, 'pt') == PORTUGUESE


def test_cp1254_turkish_keeps_its_own_letters(tmp_path):
    """cp1252 decodes this without complaint and returns "Iþýk aðýr" — the six
    letters the two codepages disagree on are the ones Turkish is written in."""
    turkish = 'Işık ağır ağır söndü.'
    path = _written(tmp_path, 'book.txt', turkish, 'cp1254')

    assert translator.decode_text_file(path, 'tr') == turkish
    assert translator.decode_text_file(path, 'en') != turkish


def test_without_a_language_hint_the_western_codepage_wins(tmp_path):
    """Documented, not desired. Cyrillic in cp1251 and Western text in cp1252
    both decode to coherent-looking output under either codepage, so nothing but
    real language detection can separate them. Both upload endpoints require a
    source language, so the app never takes this path — a direct caller can.
    """
    path = _written(tmp_path, 'book.txt', RUSSIAN, 'cp1251')

    assert translator.decode_text_file(path) != RUSSIAN
    assert translator.decode_text_file(path).startswith('Ìèñòåð')


def test_the_language_hint_is_read_loosely(tmp_path):
    """A caller may pass 'ru', 'RU' or 'ru-RU'; all three mean cp1251."""
    path = _written(tmp_path, 'book.txt', RUSSIAN, 'cp1251')

    for hint in ('ru', 'RU', ' ru-RU '):
        assert translator.decode_text_file(path, hint) == RUSSIAN


def test_epub_source_preview_uses_the_translation_reader_and_cleans_up(tmp_path, monkeypatch):
    def unexpected_ollama_check(*args, **kwargs):
        raise AssertionError('source preview must not call Ollama')

    monkeypatch.setattr(translator.requests, 'get', unexpected_ollama_check)
    upload_folder = tmp_path / 'uploads'
    upload_folder.mkdir()
    monkeypatch.setattr(translator, 'UPLOAD_FOLDER', str(upload_folder))
    translator.app.config.update(TESTING=True)
    epub_bytes = translator.build_epub_from_chapters(
        ['Opening paragraph.\n\nSecond opening paragraph.', 'Chapter two.'],
        title='Source Book',
        author='Source Author',
    )

    response = translator.app.test_client().post(
        '/source-preview',
        data={
            'file': (BytesIO(epub_bytes), 'source.epub'),
            'sourceLanguage': 'en',
        },
        content_type='multipart/form-data',
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload['source_format'] == 'epub'
    assert payload['title'] == 'Source Book'
    assert payload['author'] == 'Source Author'
    assert payload['truncated'] is False
    assert '=== Chapter 1 ===' in payload['preview']
    assert 'Opening paragraph.' in payload['preview']
    assert '=== Chapter 2 ===' in payload['preview']
    assert 'Chapter two.' in payload['preview']
    assert payload['source_chars'] == len(payload['preview'])
    assert payload['source_words'] == len(payload['preview'].split())
    assert list(upload_folder.iterdir()) == []


def test_bounded_source_preview_counts_the_whole_book(tmp_path, monkeypatch):
    monkeypatch.setattr(translator, 'UPLOAD_FOLDER', str(tmp_path))
    chapter = 'One word. ' * 10_000 + 'Last 🚉 stop.'
    book = translator.build_epub_from_chapters([chapter], title='Long book', author='Author')
    text = f'=== Chapter 1 ===\n\n{chapter}'

    response = translator.app.test_client().post(
        '/source-preview', data={'file': (BytesIO(book), 'long.epub')},
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload['truncated'] is True
    assert payload['preview'] == text[:100_000]
    assert payload['source_chars'] == len(text)
    assert payload['source_words'] == len(text.split())
    assert list(tmp_path.iterdir()) == []


def test_original_length_uses_source_counts_instead_of_the_preview_notice():
    index = (Path(translator.__file__).parent / 'static' / 'index.html').read_text(encoding='utf-8')

    assert "updatePanelMeta('originalText', data)" in index
    assert 'countSource(t.original_text)' in index
    assert 'source?.source_chars' in index
    assert 'source?.source_words' in index
    assert 'readAsText(file.slice(0, SOURCE_PREVIEW_LIMIT))' not in index
