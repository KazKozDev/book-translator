#!/usr/bin/env python3
"""Cross-platform bootstrap for Book Translator.

It deliberately uses only Python's standard library until its virtual
environment is ready, so a freshly cloned checkout starts the same way on
macOS, Linux and Windows.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any, NoReturn

PROJECT_DIR = Path(__file__).resolve().parent
SRC_DIR = PROJECT_DIR / "src"
# The launcher stays at the root, where a person looking for how to start this
# thing will find it, so it has to put src/ on the path itself before importing
# anything from there. Standard library only, like everything else this file
# touches before the virtual environment exists — banner.py imports nothing
# else either.
sys.path.insert(0, str(SRC_DIR))
from banner import print_terminal_banner  # noqa: E402

VENV_DIR = PROJECT_DIR / "venv"
IS_WINDOWS = platform.system() == "Windows"
PYTHON = VENV_DIR / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")
OLLAMA_API = "http://127.0.0.1:11434/api/tags"
PORT = int(os.environ.get("PORT", "5001"))
# The smallest supported quality setup has two independent model roles:
# TranslateGemma for the first pass, and a general instruct model to reason
# about names, refine, verify edits, and judge.  Never use TranslateGemma as
# its own judge: it is translation-only and cannot provide an independent gate.
MINIMUM_TRANSLATION_MODEL = "translategemma:12b"
MINIMUM_JUDGE_MODEL = "qwen3:32b"


def log(mark: str, message: str) -> None:
    print(f"{mark} {message}", flush=True)


def fail(message: str) -> NoReturn:
    log("✗", message)
    if sys.stdin.isatty():
        input("Press Enter to close…")
    raise SystemExit(1)


def ask(question: str) -> bool:
    if not sys.stdin.isatty():
        return False
    return input(f"  {question} [y/N] ").strip().lower() in {"y", "yes", "д", "да"}


def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=False, text=True, **kwargs)


def reuse_comet_archive(requirements: str, metadata: str) -> str:
    try:
        origin = json.loads(metadata)
        digest = origin["archive_info"]["hashes"]["sha256"]
        url = origin["url"]
    except (ValueError, KeyError, TypeError):
        return requirements
    pin = f"unbabel-comet @ {url}#sha256={digest}"
    if pin not in requirements.splitlines():
        return requirements
    return requirements.replace(pin, "unbabel-comet==2.3.1")


def ensure_venv() -> None:
    log("▸", "Virtual environment")
    if not PYTHON.exists():
        result = run([sys.executable, "-m", "venv", "--clear", str(VENV_DIR)])
        if result.returncode:
            fail("Could not create the virtual environment.")
        log("✓", "Created")
    else:
        check = run([str(PYTHON), "-c", "import sys; sys.exit(sys.version_info < (3, 11))"])
        if check.returncode:
            fail("The existing venv needs Python 3.11+. Rename the venv folder and relaunch.")
        log("✓", "Present")

    log("▸", "Dependencies")
    # pip re-fetches direct URLs even when already installed. Use a version
    # pin on subsequent offline launches only for the exact verified archive.
    probe = run([str(PYTHON), "-c", (
        "import importlib.metadata as m\n"
        "try: dist = m.distribution('unbabel-comet')\n"
        "except m.PackageNotFoundError: raise SystemExit\n"
        "print(dist.read_text('direct_url.json') or '{}')"
    )], capture_output=True)
    requirements = (PROJECT_DIR / "requirements.txt").read_text(encoding="utf-8")
    resolved = reuse_comet_archive(requirements, probe.stdout)
    with tempfile.TemporaryDirectory() as directory:
        path = PROJECT_DIR / "requirements.txt"
        if resolved != requirements:
            path = Path(directory) / "requirements.txt"
            path.write_text(resolved, encoding="utf-8")
        result = run([str(PYTHON), "-m", "pip", "install", "-r", str(path)], cwd=PROJECT_DIR)
    if result.returncode:
        fail("Could not install Python dependencies. See the pip output above.")
    log("✓", "Virtual environment activated for Book Translator")


def find_ollama() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    if IS_WINDOWS:
        candidate = Path(os.environ.get("LOCALAPPDATA", "")) / "Ollama" / "ollama.exe"
        if candidate.exists():
            return str(candidate)
    return None


def install_ollama() -> bool:
    system = platform.system()
    if system == "Darwin":
        brew = shutil.which("brew")
        if brew:
            return run([brew, "install", "--cask", "ollama"]).returncode == 0
        webbrowser.open("https://ollama.com/download/mac")
        log("!", "Homebrew is unavailable; the official Ollama installer was opened.")
        return False
    if system == "Windows":
        winget = shutil.which("winget")
        if winget:
            return run([winget, "install", "-e", "--id", "Ollama.Ollama", "--accept-package-agreements", "--accept-source-agreements"]).returncode == 0
        webbrowser.open("https://ollama.com/download/windows")
        log("!", "winget is unavailable; the official Ollama installer was opened.")
        return False
    if system == "Linux":
        curl = shutil.which("curl")
        if curl:
            # Ollama's published installer is the portable Linux installation
            # route. It runs only after the user answered this launcher's prompt.
            command = "curl -fsSL https://ollama.com/install.sh | sh"
            return run(["sh", "-c", command]).returncode == 0
        webbrowser.open("https://ollama.com/download/linux")
        log("!", "curl is unavailable; the official Ollama installation page was opened.")
        return False
    log("!", f"Automatic Ollama installation is not implemented for {system}.")
    return False


def ollama_up() -> bool:
    try:
        with urllib.request.urlopen(OLLAMA_API, timeout=2) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError):
        return False


def start_ollama(ollama: str) -> None:
    if ollama_up():
        log("✓", "Ollama server already running on port 11434")
        return
    if not ask("Ollama server is stopped. Start a separate server now?"):
        fail("Start Ollama with 'ollama serve', then launch Book Translator again.")
    logfile = (PROJECT_DIR / "ollama-server.log").open("a", encoding="utf-8")
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if IS_WINDOWS else 0
    subprocess.Popen([ollama, "serve"], stdout=logfile, stderr=subprocess.STDOUT, cwd=PROJECT_DIR, creationflags=flags)
    for _ in range(30):
        if ollama_up():
            log("✓", "Ollama server is ready on port 11434")
            return
        time.sleep(0.5)
    fail(f"Ollama did not start. Read {PROJECT_DIR / 'ollama-server.log'} for details.")


def local_models(ollama: str) -> list[str]:
    listed = run([ollama, "list"], capture_output=True)
    if listed.returncode:
        return []
    models: list[str] = []
    for line in listed.stdout.splitlines()[1:]:
        columns = line.split()
        if columns and len(columns) >= 3 and columns[2] != "-":
            models.append(columns[0])
    return models


def ensure_pipeline_models(ollama: str) -> None:
    models = local_models(ollama)
    translation_model = next((model for model in models if "translategemma" in model.lower()), None)
    judge_model = next((model for model in models if "translategemma" not in model.lower()), None)
    missing: list[tuple[str, str]] = []
    if translation_model:
        log("✓", f"Translation model present: {translation_model}")
    else:
        missing.append(("translation", MINIMUM_TRANSLATION_MODEL))
    if judge_model:
        log("✓", f"Independent judge model present: {judge_model}")
    else:
        missing.append(("independent judge", MINIMUM_JUDGE_MODEL))

    if not missing:
        log("✓", f"{len(models)} local model(s) available")
        return

    labels = ", ".join(f"{role}: {model}" for role, model in missing)
    log("!", f"Missing required model role(s): {labels}")
    log("·", "The minimum pipeline is TranslateGemma + a separate instruct judge.")
    if not ask("Download the missing model(s) now? These are large downloads"):
        fail("The pipeline requires a TranslateGemma translation model and a separate local judge model.")
    for role, model in missing:
        log("·", f"Downloading {role} model: {model}")
        result = run([ollama, "pull", model], cwd=PROJECT_DIR)
        if result.returncode:
            fail(f"Could not download {model}. Check network and disk space.")
        log("✓", f"Ready: {model}")


def listening_pids() -> list[int]:
    # psutil is deliberately executed inside the freshly prepared venv; the
    # system Python running this bootstrap need not have project packages.
    #
    # Per process, not psutil.net_connections(): the system-wide call needs
    # root on macOS and raises AccessDenied on the first process it cannot
    # read, so this returned nothing there and a stale server survived the
    # restart it was written to perform. Walking processes and skipping the
    # ones we may not inspect still finds our own server, which is the only
    # one that can be holding this port for us.
    code = (
        "import json, psutil, warnings\n"
        "warnings.simplefilter('ignore')\n"
        "pids = set()\n"
        "for process in psutil.process_iter(['pid']):\n"
        "    try:\n"
        "        connections = getattr(process, 'net_connections', process.connections)\n"
        "        for c in connections(kind='inet'):\n"
        "            if c.status == 'LISTEN' and c.laddr.port == " + str(PORT) + ":\n"
        "                pids.add(process.pid)\n"
        "    except (psutil.AccessDenied, psutil.NoSuchProcess):\n"
        "        continue\n"
        "print(json.dumps(sorted(pids)))"
    )
    result = run([str(PYTHON), "-c", code], capture_output=True)
    try:
        return [int(pid) for pid in json.loads(result.stdout)]
    except (json.JSONDecodeError, ValueError):
        return []


def port_free() -> bool:
    """Whether the port can be bound right now.

    Asked by binding it, because that is the question the next process asks.
    A server that has been told to stop can still hold the socket while it
    finishes what it was doing, and nothing else — not its PID being gone,
    not the page no longer answering — settles that.
    """
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            # The address the server itself binds unless HOST says otherwise.
            # A wildcard probe can succeed beside a loopback listener, and would
            # then report a port as free while the old server still holds it.
            probe.bind((os.environ.get("HOST", "127.0.0.1"), PORT))
        except OSError:
            return False
    return True


def wait_for_free(seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if port_free():
            return True
        time.sleep(0.25)
    return port_free()


def stop_servers(pids: list[int], *, force: bool) -> None:
    for pid in pids:
        if IS_WINDOWS:
            run(["taskkill", "/PID", str(pid), "/T"] + (["/F"] if force else []),
                capture_output=True)
        else:
            try:
                os.kill(pid, signal.SIGKILL if force else signal.SIGTERM)
            except ProcessLookupError:
                pass


def free_port() -> None:
    """Stop whatever is serving this port, so launching twice means restart."""
    pids = listening_pids()
    if not pids:
        return
    log("!", f"Port {PORT} is in use by PID(s): {', '.join(map(str, pids))}; "
             "stopping the old server")
    stop_servers(pids, force=False)
    # Ten seconds, not one: a server asked to stop in the middle of a long
    # Prepare keeps the port until that request is done with it. Waiting one
    # second and starting anyway is how the new process ended up dying on a
    # bind error while the old one served the browser that had just opened.
    if wait_for_free(10.0):
        log("✓", "Old server stopped")
        return
    log("!", "It did not stop when asked; forcing it")
    stop_servers(listening_pids() or pids, force=True)
    if wait_for_free(5.0):
        log("✓", "Old server stopped")
        return
    fail(f"Port {PORT} is still held by another process. Close it and launch again.")


def port_ready() -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=1) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError):
        return False


def start_translator() -> None:
    free_port()
    log("▸", "Book Translator")
    env = os.environ.copy()
    # This launcher prints the banner itself, at the top where it belongs, so
    # the server is told not to print it a second time.
    env["TOLMACH_BANNER_PRINTED"] = "1"
    server = subprocess.Popen(
        [str(PYTHON), str(SRC_DIR / "translator.py")], cwd=PROJECT_DIR, env=env,
    )
    for _ in range(30):
        # The child's own health is asked about first. A 200 on this port only
        # proves something is serving it, not that it is the process just
        # started: when a stale server survived free_port(), the port answered
        # immediately, this loop reported Ready, and the browser opened onto
        # the old process while the new one had already died on a bind error.
        if server.poll() is not None:
            fail(f"The server exited before opening the interface. If port {PORT} is "
                 "held by an older server, stop it and launch again.")
        if port_ready():
            url = f"http://127.0.0.1:{PORT}/?launched={int(time.time())}"
            log("✓", f"Ready: {url}")
            webbrowser.open(url)
            try:
                server.wait()
            except KeyboardInterrupt:
                server.terminate()
            return
        time.sleep(0.5)
    server.terminate()
    fail(f"The server did not open port {PORT}.")


def main() -> None:
    # Transformers 5.25+ requires Python 3.11 or newer.
    if sys.version_info < (3, 11):
        fail("Python 3.11 or later is required.")
    os.chdir(PROJECT_DIR)
    # The logo first, then where and when this is running, then the checks —
    # the order the shell launcher had before this file replaced it.
    print_terminal_banner(force=True)
    log(" ", f"{time.strftime('%a %d %b %Y, %H:%M')} · {platform.system()} {platform.release()}")
    log(" ", str(PROJECT_DIR))
    print()
    log("▸", f"Book Translator setup ({platform.system()})")
    ensure_venv()
    log("▸", "Ollama")
    ollama = find_ollama()
    if not ollama:
        if not ask("Ollama is not installed. Install it now?"):
            fail("Ollama is required for translation.")
        if not install_ollama():
            fail("Complete the Ollama installation, then run this launcher again.")
        ollama = find_ollama()
        if not ollama:
            fail("Ollama was installed but is not yet on PATH. Close and reopen the launcher.")
    log("✓", f"Ollama: {ollama}")
    start_ollama(ollama)
    ensure_pipeline_models(ollama)
    start_translator()


if __name__ == "__main__":
    main()
