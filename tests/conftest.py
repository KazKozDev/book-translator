"""Keep the test run out of the application's own log directory.

``translator`` builds its file handlers at import time, so the redirect has to
be in place before the first test module imports it — which is what conftest is
for. Without this, every run of the suite writes its fixture warnings into
logs/translations.log, where they show up in the live log console beside real
chunks of a real book.
"""

import os
import tempfile

import pytest

os.environ.setdefault(
    'TOLMACH_LOG_DIR', os.path.join(tempfile.gettempdir(), 'tolmach-test-logs'),
)


@pytest.fixture(autouse=True)
def _no_progress_from_other_tests():
    """Every test database starts at id 1, so unread events would be picked up."""
    import translator

    with translator._PROGRESS_QUEUES_LOCK:
        translator._PROGRESS_QUEUES.clear()
