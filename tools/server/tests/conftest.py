from __future__ import annotations

import os
import pytest
from filelock import FileLock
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


def _parse_known_failures(path: Path) -> list[dict[str, str]]:
    """known-failures.txt: [[xfail]] tables with pattern, reason and an optional strict = "true"."""
    entries: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    if not path.exists():
        return entries
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line == "[[xfail]]":
            current = {}
            entries.append(current)
            continue
        match = re.match(r'^(pattern|reason|strict)\s*=\s*"(.*)"\s*$', line)
        if match is None or current is None:
            raise pytest.UsageError(f"{path.name}: cannot read line: {raw_line}")
        current[match.group(1)] = match.group(2)
    for entry in entries:
        if not entry.get("pattern") or not entry.get("reason"):
            raise pytest.UsageError(f"{path.name}: every entry needs a pattern and a reason")
    return entries


def _apply_known_failures(items):
    entries = _parse_known_failures(Path(__file__).resolve().parent / "known-failures.txt")
    used = set()
    for item in items:
        for index, entry in enumerate(entries):
            if fnmatch.fnmatchcase(item.nodeid, entry["pattern"]):
                item.add_marker(pytest.mark.xfail(reason=entry["reason"], strict=entry.get("strict") == "true"))
                used.add(index)
                break
    return [entry for index, entry in enumerate(entries) if index not in used]


def pytest_collection_modifyitems(config, items):
    del config
    _apply_known_failures(items)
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


@pytest.fixture(scope="session", autouse=True)
def configure_worker_port(request):
    worker_id = getattr(request.config, "workerinput", {}).get("workerid", "master")
    worker_num = 0 if worker_id == "master" else int(worker_id[2:])
    port_base = int(os.environ.get("LLAMA_SERVER_TEST_PORT_BASE", "8080"))
    os.environ["PORT"] = str(port_base + worker_num * 10)


@pytest.fixture(scope="module", autouse=True)
def stop_shared_server_after_each_module():
    yield
    stop_shared_server()


# opt-in: mark a module with reuse_server to share one server between tests of the same config
# opt-out: mark a test with fresh_server if it changes server state or needs a cold server
@pytest.fixture(autouse=True)
def set_server_reuse(request):
    ServerProcess.reuse = request.node.get_closest_marker("reuse_server") is not None and request.node.get_closest_marker("fresh_server") is None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    # the shared server may be in a bad state after a failure
    if outcome.get_result().failed:
        stop_shared_server()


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


@pytest.fixture(scope="session", autouse=True)
def load_server_presets(configure_worker_port, tmp_path_factory):
    # this will be run once per test session, before any tests

    # serialize model downloads across parallel workers.
    root_tmp_dir = tmp_path_factory.getbasetemp().parent
    with FileLock(str(root_tmp_dir / "load_all.lock")):
        ServerPreset.load_all()
