#!/usr/bin/env python3
"""Tests for scripts/check_fork_manifest.py. Each case builds a small git repository and runs the checker in it."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import check_fork_manifest as cfm  # noqa: E402


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


MANIFEST = """# test manifest

Upstream base: `{base}`

## Entries

### `kernel`: a kernel

- Class: SPEED

```paths
src/kernel.c
tests/kernel/
```

### `docs`: documents

- Class: INFRA

```paths
FORK.md
README.md
upstream-gone.txt
{extra}
```
"""


class Repo:
    """upstream commit: README.md, src/main.c, upstream-gone.txt. fork commit: edits and additions on top."""

    def __init__(self, tmp):
        self.root = Path(tmp)
        git(self.root, "init", "-q", "-b", "master")
        self.write("README.md", "upstream\n")
        self.write("src/main.c", "int main(void) { return 0; }\n")
        self.write("upstream-gone.txt", "x\n")
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "upstream")
        self.base = git(self.root, "rev-parse", "HEAD")
        self.write("README.md", "fork\n")
        self.write("src/kernel.c", "int k;\n")
        self.write("tests/kernel/a.c", "int a;\n")
        (self.root / "upstream-gone.txt").unlink()

    def write(self, path, text):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)

    def commit(self, extra="", base=None):
        self.write("FORK.md", MANIFEST.format(base=base or self.base, extra=extra))
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "fork")

    def check(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPTS / "check_fork_manifest.py"), *args],
            cwd=self.root, capture_output=True, text=True,
        )


class CheckerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Repo(self.tmp.name)

    def test_complete_manifest_passes(self):
        self.repo.commit()
        res = self.repo.check()
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("0 unlisted, 0 stale, 0 claimed twice", res.stdout)

    def test_unlisted_file_fails(self):
        self.repo.write("src/extra.c", "int e;\n")
        self.repo.commit()
        res = self.repo.check()
        self.assertEqual(res.returncode, 1)
        self.assertIn("unlisted (only): src/extra.c", res.stderr)

    def test_unlisted_edit_of_upstream_file_fails(self):
        self.repo.write("src/main.c", "int main(void) { return 1; }\n")
        self.repo.commit()
        res = self.repo.check()
        self.assertEqual(res.returncode, 1)
        self.assertIn("unlisted (diff): src/main.c", res.stderr)

    def test_missing_upstream_file_must_be_listed(self):
        self.repo.commit()
        text = (self.repo.root / "FORK.md").read_text().replace("upstream-gone.txt\n", "")
        self.repo.write("FORK.md", text)
        git(self.repo.root, "commit", "-q", "-am", "drop the entry")
        res = self.repo.check()
        self.assertEqual(res.returncode, 1)
        self.assertIn("unlisted (gone): upstream-gone.txt", res.stderr)

    def test_stale_pattern_fails(self):
        self.repo.commit(extra="docs/nothing-here.md")
        res = self.repo.check()
        self.assertEqual(res.returncode, 1)
        self.assertIn("pattern 'docs/nothing-here.md' of entry docs matches nothing", res.stderr)

    def test_double_claim_fails(self):
        self.repo.commit(extra="src/*.c")
        res = self.repo.check()
        self.assertEqual(res.returncode, 1)
        self.assertIn("claimed twice: src/kernel.c", res.stderr)

    def test_base_must_be_an_ancestor(self):
        self.repo.commit()
        git(self.repo.root, "checkout", "-q", "--orphan", "other")
        git(self.repo.root, "commit", "-q", "-m", "unrelated")
        res = self.repo.check()
        self.assertEqual(res.returncode, 2)
        self.assertIn("is not an ancestor of HEAD", res.stderr)

    def test_fork_commit_is_refused_as_base(self):
        self.repo.commit()
        fork_commit = git(self.repo.root, "rev-parse", "HEAD")
        self.repo.write("src/later.c", "int l;\n")
        git(self.repo.root, "add", "-A")
        git(self.repo.root, "commit", "-q", "-m", "more")
        res = self.repo.check(fork_commit)
        self.assertEqual(res.returncode, 2)
        self.assertIn("it is a fork commit", res.stderr)

    def test_stale_base_against_upstream_tip_fails(self):
        self.repo.commit()
        fork_head = git(self.repo.root, "rev-parse", "HEAD")
        # upstream moves on and the fork merges it without updating the recorded base
        git(self.repo.root, "checkout", "-q", "-b", "upstream-master", self.repo.base)
        self.repo.write("src/new-upstream.c", "int n;\n")
        git(self.repo.root, "add", "-A")
        git(self.repo.root, "commit", "-q", "-m", "upstream 2")
        git(self.repo.root, "checkout", "-q", "master")
        self.assertEqual(git(self.repo.root, "rev-parse", "HEAD"), fork_head)
        git(self.repo.root, "merge", "-q", "--no-edit", "upstream-master")
        res = self.repo.check("--upstream-tip", "upstream-master")
        self.assertEqual(res.returncode, 2)
        self.assertIn("is stale", res.stderr)
        # and without the tip, the files the sync brought in are reported
        res = self.repo.check()
        self.assertEqual(res.returncode, 1)
        self.assertIn("unlisted (only): src/new-upstream.c", res.stderr)

    def test_internal_removals_are_skipped(self):
        self.repo.write("internal/notes.md", "n\n")
        self.repo.write(".oss-export/removals.txt", "internal/\n.oss-export/\n")
        self.repo.commit()
        res = self.repo.check()
        self.assertEqual(res.returncode, 0, res.stderr)


class ParserTest(unittest.TestCase):
    def test_patterns(self):
        self.assertTrue(cfm.pattern_to_regex("src/*.c").match("src/a.c"))
        self.assertFalse(cfm.pattern_to_regex("src/*.c").match("src/sub/a.c"))
        self.assertTrue(cfm.pattern_to_regex("src/**.c").match("src/sub/a.c"))
        self.assertTrue(cfm.pattern_to_regex("vendor/toks/").match("vendor/toks/src/x.c"))
        self.assertFalse(cfm.pattern_to_regex("vendor/toks/").match("vendor/toks2/x.c"))
        self.assertFalse(cfm.pattern_to_regex("a.c").match("a.cpp"))

    def test_entry_needs_a_known_class_and_paths(self):
        for text, message in [
            ("### `a`: A\n\n```paths\nx\n```\n", "no '- Class:' line"),
            ("### `a`: A\n- Class: FAST\n\n```paths\nx\n```\n", "unknown class FAST"),
            ("### `a`: A\n- Class: FIX\n", "no ```paths block"),
            ("### `a`: A\n- Class: FIX\n```paths\nx\n```\n### `a`: B\n- Class: FIX\n```paths\ny\n```\n", "duplicate entry id a"),
        ]:
            with self.assertRaises(cfm.ManifestError) as caught:
                cfm.parse_manifest(text)
            self.assertIn(message, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
