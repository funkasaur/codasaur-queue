import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("digest", Path(__file__).resolve().parents[1] / "examples/digest.py")
digest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(digest)


class DigestTests(unittest.TestCase):
    def test_numbers_lines_across_files(self):
        body, count, note = digest.number([("a.log", "x\ny"), ("b.log", "z")], 1000)
        self.assertEqual(body.splitlines(), ["L1: ===== a.log =====", "L2: x", "L3: y", "L4: ===== b.log =====", "L5: z"])
        self.assertEqual((count, note), (5, ""))

    def test_keeps_tail_or_head_and_says_so(self):
        text = "\n".join(f"line {i}" for i in range(100))
        tail, _, note = digest.number([("-", text)], 50)
        head, _, _ = digest.number([("-", text)], 50, head=True)
        self.assertTrue(tail.endswith("L100: line 99"))
        self.assertTrue(head.startswith("L1: line 0"))
        self.assertIn("only the last 50 chars", note)


if __name__ == "__main__":
    unittest.main()
