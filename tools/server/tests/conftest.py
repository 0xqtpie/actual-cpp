from __future__ import annotations

import pytest
from utils import *
from pathlib import Path
import fnmatch
import os
import re


def _default_upstream_skip_file() -> Path:
    return Path(__file__).resolve().parents[4] / "tests" / "upstream_skip.toml"


def _parse_skip_file(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []

    try:
        import tomllib

        data = tomllib.loads(path.read_text())
        return data.get("skip", [])
    except ModuleNotFoundError:
        entries: list[dict[str, str]] = []
        current: dict[str, str] | None = None
        for raw_line in path.read_text().splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line == "[[skip]]":
                if current is not None:
                    entries.append(current)
                current = {}
                continue
            match = re.match(r'^(pattern|reason)\s*=\s*"(.*)"\s*$', line)
            if match and current is not None:
                current[match.group(1)] = match.group(2)
        if current is not None:
            entries.append(current)
        return entries


def _upstream_skip_entries() -> list[dict[str, str]]:
    configured = os.environ.get("ACI_UPSTREAM_SKIP_FILE")
    if configured:
        return _parse_skip_file(Path(configured))
    if "DEBUG_EXTERNAL" in os.environ:
        return _parse_skip_file(_default_upstream_skip_file())
    return []


def pytest_collection_modifyitems(config, items):
    del config
    entries = _upstream_skip_entries()
    if not entries:
        return

    for entry in entries:
        if not entry.get("pattern") or not entry.get("reason"):
            raise pytest.UsageError(
                "upstream skip entries must include pattern and reason"
            )

    for item in items:
        for entry in entries:
            if fnmatch.fnmatch(item.nodeid, entry["pattern"]):
                item.add_marker(pytest.mark.skip(reason=entry["reason"]))
                break


# ref: https://stackoverflow.com/questions/22627659/run-code-before-and-after-each-test-in-py-test
@pytest.fixture(autouse=True)
def stop_server_after_each_test():
    # do nothing before each test
    yield
    # stop all servers after each test
    instances = set(
        server_instances
    )  # copy the set to prevent 'Set changed size during iteration'
    for server in instances:
        server.stop()


@pytest.fixture(scope="module", autouse=True)
def do_something():
    # this will be run once per test session, before any tests
    ServerPreset.load_all()
