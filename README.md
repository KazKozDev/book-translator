<h1 align="center">Tolmach — AI Book Translator</h1>

<p align="center">
  <b>Translate a whole novel on your own computer.</b><br>
  Tolmach builds a glossary, translates chapter by chapter, and checks proposed edits against the original.<br>
  Run locally with Ollama or use Ollama Cloud.
</p>

<p align="center">
  EPUB · PDF · DOCX · TXT &nbsp;→&nbsp; TXT · PDF · EPUB
</p>

<p align="center">
  <img src="assets/tolmach-garden.gif" width="820" alt="Tolmach translates The Paper Garden, keeps character names consistent, and shows the draft and refined translation side by side.">
</p>

## What you need

Install **Python 3.11+** first. The launcher offers to install **Ollama** and download missing models. Allow enough disk space and memory for local models.

- **Suggested downloads** — `translategemma:12b` for translation and `qwen3:32b` for the other roles.
- **Author's setup** — `translategemma:27b` for translation, `gemma4:31b-cloud` for glossary and refinement, `mistral-large-4:cloud` for verification and judging.

## Get started

```bash
# macOS / Linux
git clone https://github.com/KazKozDev/book-translator.git && cd book-translator && python3 launch.py
```

```bash
# Windows
git clone https://github.com/KazKozDev/book-translator.git
cd book-translator
py -3 launch.py
```

No Git? Unpack the ZIP and run `Launch Book-Translator.command` (macOS), `Launch Book-Translator.bat` (Windows), or `bash "Launch Book-Translator.sh"` (Linux).

<p align="center">
  <a href="https://github.com/KazKozDev/book-translator/archive/refs/heads/main.zip"><img src="assets/badges/macos.png" alt="Download ZIP for macOS" height="36"></a>
  <a href="https://github.com/KazKozDev/book-translator/archive/refs/heads/main.zip"><img src="assets/badges/windows.png" alt="Download ZIP for Windows" height="36"></a>
  <a href="https://github.com/KazKozDev/book-translator/archive/refs/heads/main.zip"><img src="assets/badges/linux.png" alt="Download ZIP for Linux" height="36"></a>
</p>

The launcher installs dependencies in a virtual environment and opens `http://localhost:5001`. Choose models in **Settings**, then upload a book and select **Prepare** to see your first glossary.

## Chat translators break books

Across hundreds of pages, small inconsistencies add up.

| Without Tolmach | With Tolmach |
|---|---|
| The hero's name changes between chapters | One glossary guides every chapter |
| A rewrite changes good wording | Review individual edits against the source |
| Untranslated passages slip through | Tolmach flags source-language leftovers |
| You paste chunks, then reassemble by hand | Upload the book, download the book |
| Your manuscript goes to a cloud service | Choose local models for every role |

## How the AI book translator works

```text
Upload → Prepare → Start → Continue → Review → Download
```

<table>
  <tr>
    <td width="33%" valign="top">
      <h3>1. Prepare</h3>
      Tolmach scans the book for names, places, organisations, and terms. Review the proposed glossary before translation.
    </td>
    <td width="33%" valign="top">
      <h3>2. Start</h3>
      Translates in chunks with genre, glossary rules, and the previous paragraph as context. Finished sections appear while the rest keeps running.
    </td>
    <td width="33%" valign="top">
      <h3>3. Continue</h3>
      The refinement model proposes small edits. In auto-apply mode, the verifier checks them against the source.
    </td>
  </tr>
</table>

Compare the source, draft, and editable translation in the **Review desk**. Export as **TXT, PDF, or EPUB**.

## Working with a book

Before **Start**, open **Translation style** to specify tone, register, or vocabulary. Tolmach saves these instructions with the job and uses them for the draft, refinement, and alternatives.

**Glossary rules**
- Choose `exact`, `inflectable`, or `preferred` per term. Add `{notes}` for context.
- Reuse approved entries across chapters with **Shared glossary**.
- **Copy frontier prompt** copies a prompt for an external model. Check its notes before importing them.

```text
Netherfield => Незерфилд | exact
Mr. Darcy   => мистер Дарси | inflectable
```

**Review and resume**
- Auto-apply edits, review suggestions, or skip refinement.
- Filter by *Needs review* or request alternative translations.
- **Pause** between chunks. **Resume** translations from the Archive after a restart.
- For paused glossary preparation, reload the same tab and click **Resume Prepare** after restarting the server. Keep the saved file in browser storage.
- Quality checks flag omissions, changed numbers, glossary violations, and repetition without rewriting text.

**Import details**
- PDF import extracts text, removes running headers and page numbers, and detects chapters from bookmarks or headings. Layout and images are lost. Scans need OCR first.
- DOCX import uses Heading 1 for chapters.

**Privacy**
- Tolmach stores jobs and glossaries locally in SQLite.
- Ollama Cloud sends text to Ollama’s servers. For sensitive books, use local models for every role.
- Optional cloud glossary verification shares the glossary and language pair with the selected provider. Leave it off to keep glossary entries on your computer.

## 11 languages

Translate between English, Russian, Spanish, French, German, Italian, Portuguese, Chinese, Japanese, Korean, and Turkish. Click a screenshot to see the full translation view.

<table>
  <tr>
    <td align="center"><a href="assets/locales/ru_RU.png"><img src="assets/locales/thumbs/ru_RU.png" alt="English to Russian" width="260"></a><br><code>ru_RU</code></td>
    <td align="center"><a href="assets/locales/es_ES.png"><img src="assets/locales/thumbs/es_ES.png" alt="English to Spanish" width="260"></a><br><code>es_ES</code></td>
    <td align="center"><a href="assets/locales/fr_FR.png"><img src="assets/locales/thumbs/fr_FR.png" alt="English to French" width="260"></a><br><code>fr_FR</code></td>
  </tr>
</table>

<details>
<summary>More screenshots</summary>

<table>
  <tr>
    <td align="center"><a href="assets/locales/de_DE.png"><img src="assets/locales/thumbs/de_DE.png" alt="English to German" width="260"></a><br><code>de_DE</code></td>
    <td align="center"><a href="assets/locales/it_IT.png"><img src="assets/locales/thumbs/it_IT.png" alt="English to Italian" width="260"></a><br><code>it_IT</code></td>
    <td align="center"><a href="assets/locales/pt_BR.png"><img src="assets/locales/thumbs/pt_BR.png" alt="English to Portuguese" width="260"></a><br><code>pt_BR</code></td>
  </tr>
  <tr>
    <td align="center"><a href="assets/locales/zh_CN.png"><img src="assets/locales/thumbs/zh_CN.png" alt="English to Chinese" width="260"></a><br><code>zh_CN</code></td>
    <td align="center"><a href="assets/locales/ja_JP.png"><img src="assets/locales/thumbs/ja_JP.png" alt="English to Japanese" width="260"></a><br><code>ja_JP</code></td>
    <td align="center"><a href="assets/locales/ko_KR.png"><img src="assets/locales/thumbs/ko_KR.png" alt="English to Korean" width="260"></a><br><code>ko_KR</code></td>
  </tr>
</table>

</details>

## Honest expectations

- Runtime depends on book length, hardware, and model choice.
- Translation quality varies by model. Proofread before publishing.

<details>
<summary><b>Under the hood</b></summary>

```text
Browser
   ↓
Flask UI + JSON API
   ↓
Prepare → Start → Continue → Review
   ↓         ↓         ↓
Glossary   Ollama   Verifier
   └───────── SQLite ─────────┘
                ↓
          TXT / PDF / EPUB
```

- **Prepare** — text harvesting and GLiNER collect candidates; BGE-M3 groups spelling variants; an instruct model proposes renderings.
- **Start** — chunks of about 1200 characters split at paragraph and sentence boundaries, streamed to SQLite and the browser.
- **Continue** — located edits, deterministic guards, verifier with position-bias retry.
- **Quality checks** — deterministic checks plus optional LLM judge, backtranslation chrF, LaBSE alignment, and COMET-Kiwi; wrong-language passages are flagged too.
- **Storage** — `translations.db` (jobs, chunks, glossary, Prepare checkpoints, review state), `cache.db` (chunk cache for resumes).

Key files: `launch.py`, `src/translator.py`, `src/terminology.py`, `src/quality_tests.py`, `src/epub_io.py`, `src/pdf_io.py`, `src/frontier_glossary.py`, `src/translation_cache.py`, `src/prompts/`, `tests/`.

</details>

<details>
<summary><b>Configuration</b></summary>

| Setting | Default | Meaning |
|---|---|---|
| App address | `http://localhost:5001` | Set `PORT` to change |
| Reachable from | This computer only | `HOST=0.0.0.0` opens it to your network (no login — trusted networks only) |
| Ollama address | `http://localhost:11434` | Local model server |
| Translation model | `translategemma:12b` preferred | Used by **START** |
| Glossary / Refinement | First suitable instruct model | Used by **PREPARE** / **CONTINUE** |
| Verifier | Same as Judge by default | Choose a different model from Refinement for independent checks |
| Judge | Different from Translation | Optional diagnostics |
| Chunk size | `1200` characters | Paragraphs first, then sentences |
| Genre | Auto | Fiction, Technical, Academic, Business, Poetry |
| Glossary verification | Off | Set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY` |
| COMET-Kiwi | Off | Set `HF_TOKEN` after gated-model access |

</details>

<details>
<summary><b>Development</b></summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
ruff check .
```

Tests need no Ollama, models, or network.

</details>

<br><br>

<p align="center">
  <a href="https://github.com/KazKozDev/book-translator/blob/main/LICENSE"><img alt="License: AGPL-3.0-only" src="https://img.shields.io/badge/License-AGPL--3.0--only-blue.svg"></a>
  <a href="https://github.com/KazKozDev/book-translator/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/KazKozDev/book-translator/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://www.python.org/"><img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&amp;logoColor=white"></a>
</p>

<p align="center">
  <a href="https://github.com/KazKozDev/book-translator/issues">Issues</a> ·
  <a href="CHANGELOG.md">Changelog</a> ·
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="DISCLAIMER.md">Disclaimer</a> ·
  <a href="https://www.linkedin.com/in/kazkozdev/">LinkedIn</a>
</p>
