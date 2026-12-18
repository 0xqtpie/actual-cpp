#!/usr/bin/env python3
"""Check FORK.md against the tree: every path that differs from upstream belongs to exactly one entry.

Usage: check_fork_manifest.py [--manifest FORK.md] [--upstream-tip REF] [--list] [UPSTREAM_BASE]

The delta is computed with git from tree objects only (no blobs are read), between the upstream base and HEAD:
files that exist only here, files that differ, and upstream files that are absent here.

Upstream base. A commit graph cannot tell the merge of an upstream sync from the merge of a fork branch, so the
base is not guessed: FORK.md records it ("Upstream base: `<commit>`") and this script verifies it against the
repository:
  - it is an ancestor of HEAD;
  - its tree contains none of the manifest's own files (FORK.md, this script), which every fork commit since
    the manifest was added contains, so a fork commit cannot be passed off as the base;
  - with --upstream-tip REF (CI fetches upstream's master for this), or when a ref named upstream/master exists,
    it equals `git merge-base HEAD REF`. After an upstream sync that check fails until the base is updated.
A base given on the command line replaces the recorded one for the delta, and is verified the same way.
A stale base cannot pass silently either way: the files the sync brought in would show up as unlisted.

Paths listed in .oss-export/removals.txt (present only in the internal tree) are not part of the public delta
and are skipped.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

CLASSES = ("SPEED", "FEATURE", "FIX", "INFRA", "UNJUSTIFIED")
ENTRY = re.compile(r"^### `([a-z0-9][a-z0-9-]*)`: (.+)$")
CLASS = re.compile(r"^- Class: ([A-Z]+)\b")
BASE = re.compile(r"^Upstream base: `([0-9a-f]{40})`")
SENTINELS = ("FORK.md", "scripts/check_fork_manifest.py")


class ManifestError(Exception):
    pass


def git(root, *args, check=True):
    res = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    if check and res.returncode != 0:
        raise ManifestError(f"git {' '.join(args)} failed: {res.stderr.strip()}")
    return res


def pattern_to_regex(pattern):
    """`*` matches within one path segment, `**` across segments, a trailing `/` the whole directory."""
    if pattern.endswith("/"):
        return re.compile(re.escape(pattern) + r".*\Z")
    out = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def parse_manifest(text):
    """Return (base, entries); entries is a list of dicts with id, name, cls, patterns, line."""
    base = None
    entries = []
    current = None
    in_paths = False
    for number, line in enumerate(text.splitlines(), 1):
        if in_paths:
            if line.strip() == "```":
                in_paths = False
            elif line.strip():
                current["patterns"].append((line.strip(), number))
            continue
        m = BASE.match(line)
        if m:
            if base is not None:
                raise ManifestError(f"line {number}: a second 'Upstream base' line")
            base = m.group(1)
            continue
        m = ENTRY.match(line)
        if m:
            current = {"id": m.group(1), "name": m.group(2), "cls": None, "patterns": [], "line": number}
            entries.append(current)
            continue
        if line.startswith("## "):
            current = None  # a new section ends the entry
            continue
        if current is None:
            continue
        m = CLASS.match(line)
        if m:
            if current["cls"] is not None:
                raise ManifestError(f"line {number}: entry {current['id']} has two Class lines")
            current["cls"] = m.group(1)
        elif line.strip() == "```paths":
            in_paths = True
    if in_paths:
        raise ManifestError("unterminated ```paths block")
    problems = []
    seen = set()
    for e in entries:
        if e["id"] in seen:
            problems.append(f"line {e['line']}: duplicate entry id {e['id']}")
        seen.add(e["id"])
        if e["cls"] is None:
            problems.append(f"line {e['line']}: entry {e['id']} has no '- Class:' line")
        elif e["cls"] not in CLASSES:
            problems.append(f"line {e['line']}: entry {e['id']} has unknown class {e['cls']}")
        if not e["patterns"]:
            problems.append(f"line {e['line']}: entry {e['id']} has no ```paths block")
    if problems:
        raise ManifestError("\n".join(problems))
    return base, entries


def check_paths(entries, delta):
    """Return (unlisted, stale, double): paths no entry claims, patterns that match nothing, paths claimed twice."""
    compiled = [(e["id"], p, n, pattern_to_regex(p)) for e in entries for p, n in e["patterns"]]
    used = set()
    unlisted = []
    double = []
    for kind, path in delta:
        owners = {}
        for entry_id, pattern, number, regex in compiled:
            if regex.match(path):
                owners.setdefault(entry_id, pattern)
                used.add((entry_id, pattern))
        if not owners:
            unlisted.append((kind, path))
        elif len(owners) > 1:
            double.append((path, sorted(owners.items())))
    stale = [(entry_id, pattern, number) for entry_id, pattern, number, _ in compiled if (entry_id, pattern) not in used]
    return unlisted, stale, double


def read_removals(root):
    path = Path(root) / ".oss-export" / "removals.txt"
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def is_removed(path, removals):
    return any(path == r or (r.endswith("/") and path.startswith(r)) for r in removals)


def compute_delta(root, base, head="HEAD"):
    """[(kind, path)] with kind 'only' (absent upstream), 'diff' (differs) or 'gone' (upstream file absent here)."""
    out = git(root, "diff", "--name-status", "--no-renames", "-z", base, head).stdout
    fields = out.split("\0")
    kinds = {"A": "only", "D": "gone"}
    delta = []
    for i in range(0, len(fields) - 1, 2):
        delta.append((kinds.get(fields[i][0], "diff"), fields[i + 1]))
    return sorted(delta, key=lambda item: item[1])


def verify_base(root, base, upstream_tip):
    problems = []
    if git(root, "cat-file", "-e", base + "^{commit}", check=False).returncode != 0:
        return [f"upstream base {base} is not a commit in this repository"]
    if git(root, "merge-base", "--is-ancestor", base, "HEAD", check=False).returncode != 0:
        problems.append(f"upstream base {base} is not an ancestor of HEAD")
    for sentinel in SENTINELS:
        if git(root, "cat-file", "-e", f"{base}:{sentinel}", check=False).returncode == 0:
            problems.append(f"upstream base {base} contains {sentinel}: it is a fork commit, not an upstream one")
    if upstream_tip is None and git(root, "rev-parse", "-q", "--verify", "upstream/master^{commit}", check=False).returncode == 0:
        upstream_tip = "upstream/master"
    if upstream_tip is not None:
        merge_base = git(root, "merge-base", "HEAD", upstream_tip, check=False).stdout.strip()
        if not merge_base:
            problems.append(f"no merge base between HEAD and {upstream_tip}")
        elif git(root, "rev-parse", base + "^{commit}").stdout.strip() != merge_base:
            problems.append(f"upstream base {base} is stale: the merge base with {upstream_tip} is {merge_base}")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", nargs="?", help="upstream base commit (default: the one recorded in the manifest)")
    parser.add_argument("--manifest", default=None, help="manifest file (default: FORK.md at the repository root)")
    parser.add_argument("--upstream-tip", default=None, help="an upstream ref to check the base against")
    parser.add_argument("--list", action="store_true", help="print every delta path with the entry that owns it")
    args = parser.parse_args(argv)

    root = Path(git(".", "rev-parse", "--show-toplevel").stdout.strip())
    manifest = Path(args.manifest) if args.manifest else root / "FORK.md"
    try:
        recorded, entries = parse_manifest(manifest.read_text(encoding="utf-8"))
        base = args.base or recorded
        if base is None:
            raise ManifestError(f"{manifest}: no 'Upstream base: `<commit>`' line and no base given")
        problems = verify_base(root, base, args.upstream_tip)
        if problems:
            raise ManifestError("\n".join(problems))
        removals = read_removals(root)
        delta = [(kind, path) for kind, path in compute_delta(root, base) if not is_removed(path, removals)]
    except ManifestError as error:
        print(f"fork manifest: {error}", file=sys.stderr)
        return 2

    unlisted, stale, double = check_paths(entries, delta)
    if args.list:
        compiled = [(e["id"], pattern_to_regex(p)) for e in entries for p, _ in e["patterns"]]
        for kind, path in delta:
            owner = next((entry_id for entry_id, regex in compiled if regex.match(path)), "-")
            print(f"{kind}\t{owner}\t{path}")
    for kind, path in unlisted:
        print(f"unlisted ({kind}): {path}", file=sys.stderr)
    for entry_id, pattern, number in stale:
        print(f"stale: {manifest.name}:{number}: pattern '{pattern}' of entry {entry_id} matches nothing in the delta", file=sys.stderr)
    for path, owners in double:
        claims = ", ".join(f"{entry_id} ('{pattern}')" for entry_id, pattern in owners)
        print(f"claimed twice: {path}: {claims}", file=sys.stderr)

    by_class = {name: 0 for name in CLASSES}
    for e in entries:
        by_class[e["cls"]] += 1
    summary = ", ".join(f"{count} {name}" for name, count in by_class.items())
    failed = bool(unlisted or stale or double)
    print(f"fork manifest: {len(delta)} paths differ from {base[:12]}, {len(entries)} entries ({summary}): "
          f"{len(unlisted)} unlisted, {len(stale)} stale, {len(double)} claimed twice")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
