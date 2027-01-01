"""The regression runner's own logic: output parsing and sharding."""
import json
from pathlib import Path
import unittest

from run_regressions import extract_metrics, linked_cases, parse_shard, shard_cases


class ShardTests(unittest.TestCase):
    def test_manifest_shards_cover_every_case_once_and_share_nothing(self):
        cases = json.loads((Path(__file__).parent / "regression_cases.json").read_text())["cases"]
        shards = [shard_cases(cases, i, 4) for i in range(1, 5)]
        self.assertEqual(sorted(c["id"] for s in shards for c in s), sorted(c["id"] for c in cases))
        links = [{link for c in s for link in linked_cases(c)} for s in shards]
        for i in range(4):
            for j in range(i):
                self.assertFalse(links[i] & links[j])

    def test_links_join_transitively(self):
        # a and c share nothing directly; b ties them. d is free.
        cases = [{"id": "a", "input": "1"}, {"id": "c", "input": "2", "setup": {"seed_input": "3"}},
                 {"id": "b", "input": "1", "checks": [{"type": "metric_close_case", "case": "c"}]},
                 {"id": "d", "input": "4"}]
        shards = [[c["id"] for c in shard_cases(cases, i, 2)] for i in (1, 2)]
        self.assertEqual(sorted(shards, key=len), [["d"], ["a", "c", "b"]])

    def test_shard_argument(self):
        self.assertEqual(parse_shard("2/4"), (2, 4))
        for bad in ("0/4", "5/4", "4", "a/b", ""):
            with self.subTest(bad=bad), self.assertRaises(Exception):
                parse_shard(bad)


class VibrationalFrequencyTests(unittest.TestCase):
    def test_unknown_symmetry_labels_preserve_frequencies(self):
        # Td methane can have mixed eigenvectors in its degenerate subspaces;
        # the symmetry classifier deliberately reports those labels as "?".
        output = """[INF]     7       ?       3269.50
[INF]     8       ?       3269.50
[INF]     9       B2      3269.50
"""
        metrics = extract_metrics(output)
        for mode in (7, 8, 9):
            self.assertEqual(metrics.get(f"vib_freq_{mode}"), 3269.50)

    def test_existing_frequency_formats(self):
        for label in ("", "A1", "B2", "E'", 'A"', "A_g"):
            with self.subTest(label=label):
                metrics = extract_metrics(f"[INF]     1  {label}  1494.23\n")
                self.assertEqual(metrics.get("vib_freq_1"), 1494.23)

    def test_other_tables_are_not_frequencies(self):
        for output in ("    7  B2  3269.50\n",
                       "[INF]     7  0.12926077  -0.11528045  0.02757009\n",
                       "[INF] Normal Mode    7 :            ?\n"):
            with self.subTest(output=output):
                self.assertNotIn("vib_freq_7", extract_metrics(output))

    def test_incomplete_rows_do_not_consume_the_next_line(self):
        for output in ("[INF]     7\n3269.50\n",
                       "[INF]     7  ?\n3269.50\n"):
            with self.subTest(output=output):
                self.assertNotIn("vib_freq_7", extract_metrics(output))

    def test_nan_is_reported_not_raised(self):
        # glibc prints a NaN with its sign bit as "-nan"; the unanchored IR
        # pattern captures the "-". It once aborted the whole core suite.
        metrics = extract_metrics("[INF] Spectrum Mode    1 :     2512.60i        -nan\n")
        self.assertEqual(metrics.get("unparsed_metrics"), ["ir_intensity_1='-'"])


if __name__ == "__main__":
    unittest.main()
