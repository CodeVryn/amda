import tempfile
import unittest
from pathlib import Path

from llama_qwen_compare import compare


class CompareTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def record(self, name, totals=(12, 10, 41)):
        prefix = self.root / name
        prefix.with_suffix(".input").write_text("1 2\n")
        rows = []
        for i, total in enumerate((99, *totals), -1):
            rows.append(f"{i},2,3,42,{total - 4},{total},2,500\n")
            if i >= 0:
                Path(f"{prefix}.{i}.ids").write_text("1 3 5\n")
        prefix.with_suffix(".csv").write_text("".join(rows))
        return prefix

    def test_paired_processes(self):
        a = [self.record("a"), self.record("b", (7, 8, 200))]
        h = [self.record("c", (12, 17, 18)), self.record("d", (13, 14, 15))]
        result = compare(a, h)
        self.assertEqual(result["amda_total_ms"], 10)
        self.assertEqual(result["speedup"], 1.55)
        self.assertEqual(result["wins"], 2)

    def test_mismatches(self):
        a, h = self.record("a"), self.record("h")
        for suffix, replacement in [(".input", "2 1"), (".1.ids", "1 2 5"), (".csv", "")]:
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                self.record("h")
                Path(f"{h}{suffix}").write_text(replacement)
                compare([a], [h])

    def test_pair_count_and_reference(self):
        a, h = self.record("a"), self.record("h")
        with self.assertRaises(ValueError):
            compare([a], [])
        with self.assertRaises(ValueError):
            compare([a], [h], a.with_suffix(".input"))


if __name__ == "__main__":
    unittest.main()
