import csv
import itertools
import unittest
from io import StringIO
from pathlib import Path

import check_accessibility as checker


URL = "https://zenodo.org/records/123"
MIRROR = "https://huggingface.co/datasets/team/data"
NOTE = "Use the published password."
GREEN = f"* 🟢 [Dataset]({URL}) -> Imagery and masks"
YELLOW = f"- 🟡 {URL} · *{NOTE}*"


def table(*rows):
    data = StringIO()
    writer = csv.writer(data)
    writer.writerow(checker.COLUMNS)
    for url, rating, note in rows:
        writer.writerow(["Data, release 1", rating, url, "1", "2026-12-15", "Zenodo",
                         url, "See evidence", "Files, labels checked", "CC BY", url, note])
    data.seek(0)
    return data


def report(url=URL, rating="Green", scope="Dataset v1"):
    return f"""URL: {url}
Model: Example
Scope: {scope}
Rating: {rating}
Reason: Checked the file list
Licences: CC BY
Evidence: {url}
"""


class AccessibilityTests(unittest.TestCase):
    def check(self, text, *rows, before=None, previous=(), body=""):
        return checker.validate(text if before is None else before, text, table(*rows),
                                table(*previous), body)

    def test_catalogue(self):
        root = Path(__file__).resolve().parents[2]
        text = (root / "README.md").read_text()
        with (root / "ACCESSIBILITY.csv").open(newline="", encoding="utf-8-sig") as stream:
            self.assertEqual(checker.validate(text, text, stream, None, ""), [])

    def test_rating_matrix(self):
        for (rating, light), other in itertools.product(checker.LIGHT.items(), checker.LIGHT):
            note = NOTE if light in ("🟡", "🔴") else ""
            line = f"* {light} {URL}" + (f" · *{note}*" if note else "")
            self.assertEqual(bool(self.check(line, (URL, other, note))), rating != other)

    def test_missing_duplicate_and_stale_rows(self):
        row = (URL, "Green", "")
        self.assertTrue(self.check(GREEN))
        self.assertTrue(self.check(GREEN, row, row))
        self.assertTrue(self.check("", row))
        self.assertTrue(self.check(f"* {URL}", previous=[(URL, "Unrated", "")]))
        self.assertTrue(self.check(GREEN, (URL, "Unknown", "")))

    def test_green_descriptions_and_notes(self):
        row = (URL, "Green", "")
        self.assertFalse(self.check(GREEN, row))
        for suffix in [" · *No issues found.*", " *(No issues found.)*"]:
            self.assertTrue(self.check(GREEN + suffix, row))
        self.assertTrue(self.check(GREEN, (URL, "Green", NOTE)))

    def test_note_boundaries_and_exact_match(self):
        for length in [2, 3, 10, 11]:
            note = " ".join(["word"] * length)
            result = self.check(YELLOW.replace(NOTE, note), (URL, "Yellow", note))
            self.assertEqual(bool(result), length in (2, 11))
        self.assertTrue(self.check(YELLOW, (URL, "Yellow", "Other valid note.")))
        self.assertTrue(self.check(YELLOW + " trailing text", (URL, "Yellow", NOTE)))

    def test_order_and_headings(self):
        lines, rows = [], []
        for rating, light in checker.LIGHT.items():
            url = URL + str(len(rows))
            note = NOTE if light in ("🟡", "🔴") else ""
            lines.append(f"* {light} {url}" + (f" · *{note}*" if note else ""))
            rows.append((url, rating, note))
        for order in itertools.permutations(lines):
            self.assertEqual(bool(self.check("\n".join(order), *rows)), list(order) != lines)
        self.assertFalse(self.check("\n### Next\n".join(reversed(lines)), *rows))

    def test_aliases_and_split_entries(self):
        for a, b in [(URL, "https://zenodo.org/record/123/#old"),
                     (MIRROR, MIRROR + "/tree/main"),
                     ("https://www.kaggle.com/c/a", "https://kaggle.com/competitions/a/"),
                     ("https://github.com/a/b", "https://github.com/A/B.git/tree/main"),
                     ("https://gitlab.com/team/sub/data", "https://gitlab.com/team/sub/data/-/tree/main")]:
            self.assertTrue(checker.check_entries(f"* {a}\n## Next\n- {b}"))
        for suffix in ["\n   Broken text", "\n\nClassification", "## Next"]:
            self.assertTrue(checker.check_entries(GREEN + suffix))
        self.assertFalse(checker.check_entries(GREEN + "\n\nA separate paragraph."))

    def test_multiple_ratings(self):
        self.assertTrue(self.check(GREEN + " 🟢 " + MIRROR, (URL, "Green", "")))

    def test_reports_for_new_and_replaced_links(self):
        row = (URL, "Green", "")
        confirmation = checker.CONFIRMATION + "\n"
        for body in ["", report(), confirmation + report() * 2, confirmation + report(rating="Red"),
                     confirmation + report().replace("Model: Example", ""),
                     "<!--" + confirmation + report() + "-->"]:
            self.assertTrue(self.check(GREEN, row, before="", body=body))
        self.assertFalse(self.check(GREEN, row, before="* " + MIRROR, body=confirmation + report()))

    def test_secondary_link_and_supporting_resource(self):
        body = checker.CONFIRMATION + "\n" + report(MIRROR)
        line = GREEN + " · [Mirror](" + MIRROR + ")"
        self.assertTrue(self.check(line, (URL, "Green", ""), before=GREEN))
        self.assertFalse(self.check(line, (URL, "Green", ""), before=GREEN, body=body))
        body = checker.CONFIRMATION + "\n" + report(rating="Unrated")
        self.assertTrue(self.check("* " + URL, before="", body=body))
        self.assertFalse(self.check("* " + URL, before="", body=body.replace(
            "Dataset v1", "Supporting resource, usage guide")))

    def test_malformed_csv(self):
        for data in ["Dataset,Rating\n", ",".join(checker.COLUMNS) + '\n"bad']:
            self.assertTrue(checker.validate("", "", StringIO(data), None, ""))

    def test_initial_import_still_checks_rows(self):
        self.assertTrue(checker.validate("", GREEN, table(), None, ""))
        self.assertFalse(checker.validate("", GREEN, table((URL, "Green", "")), None, ""))
