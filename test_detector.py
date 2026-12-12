from pathlib import Path
import tempfile
import unittest

from detector import Detector, evaluate, features, normalize, read_rows
from main import TRAIN, TEST, render


class DetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = read_rows(TRAIN), read_rows(TEST)
        cls.model = Detector.fit(cls.train)

    def test_case_and_combining_marks(self):
        self.assertEqual(normalize("  CAFÉ 42!"), normalize("cafe\u0301"))
        self.assertIn("ि", features("दिन"))

    def test_example_languages(self):
        examples = {"How are you?": "English", "मेरा नाम अभिषेक है।": "Hindi",
                    "मला मराठी बोलायला आवडते": "Marathi", "Guten Tag": "German",
                    "Hola amigo": "Spanish", "Bonjour à tous": "French"}
        for phrase, expected in examples.items():
            with self.subTest(phrase=phrase):
                self.assertEqual(self.model.predict(phrase), expected)

    def test_unknown(self):
        for text in ("", "123!", "a", "你好世界", "🚂"):
            self.assertEqual(self.model.predict(text), "Unknown")

    def test_report(self):
        matrix, errors = evaluate(self.model, self.train, self.test)
        self.assertEqual(len(self.train), 180)
        self.assertEqual(len(self.test), 60)
        self.assertEqual(len(matrix), 6)
        self.assertLess(len(errors), 12)

    def test_overlap_rejected(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            evaluate(self.model, self.train, self.train[:1])

    def test_duplicate_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "dup.tsv"
            data.write_text("A\tTest\nB\tTEST!\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_rows(data)

    def test_model_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_file = Path(tmp) / "model.json"
            self.model.save(model_file)
            m = Detector.load(model_file)
            for _, text in self.test:
                self.assertEqual(m.predict(text), self.model.predict(text))

    def test_html_escaping(self):
        self.assertNotIn("<script>", render(self.model, {"text": "</textarea><script>"}))

    def test_one_language_rejected(self):
        with self.assertRaises(ValueError):
            Detector.fit([("English", "a short sentence")])
