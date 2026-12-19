#!/usr/bin/env python3
"""The canary probe texts the converter records (gguf-py/gguf/hf_tokenizer_json.py CANARY_PROBES) must be the texts
the loader requires (src/llama-vocab.cpp k_toks_probes): a GGUF whose recorded texts lack one is not served by toks."""

import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def loader_probes():
    source = (ROOT / "src" / "llama-vocab.cpp").read_text(encoding="utf-8")
    body = re.search(r"static const char \* k_toks_probes\[\] = \{(.*?)\n\};", source, re.S)
    assert body, "k_toks_probes not found"
    # each element is one C string literal on its own line; its escapes are also valid Python escapes
    return [ast.literal_eval(line.strip().rstrip(",")) for line in body.group(1).splitlines() if line.strip()]


def converter_probes():
    tree = ast.parse((ROOT / "gguf-py" / "gguf" / "hf_tokenizer_json.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "CANARY_PROBES":
            return list(ast.literal_eval(node.value))
    raise AssertionError("CANARY_PROBES not found")


class CanaryProbes(unittest.TestCase):
    def test_converter_records_the_probes_the_loader_requires(self):
        self.assertEqual(converter_probes(), loader_probes())
        self.assertGreaterEqual(len(loader_probes()), 6)


if __name__ == "__main__":
    unittest.main()
