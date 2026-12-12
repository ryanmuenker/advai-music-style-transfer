import unittest

from scripts.build_report import load, transfer_fields


class ReportTests(unittest.TestCase):
    def test_different_runs_cannot_reuse_the_archived_figures(self):
        for field, value in [('bars', 4), ('song_sha256', 'other'), ('reference_sha256', 'other')]:
            with self.subTest(field=field):
                data = load('results/transfer.json')
                for meta in data['inputs'].values():
                    meta[field] = value
                with self.assertRaises(ValueError):
                    transfer_fields(data)

    def test_changed_generation_conditions_are_not_reported_as_the_original_experiment(self):
        for system, key, value in [('amt_palette', 'top_p', 0.9), ('layered', 'seed', 7),
                                   ('ref_s0', 'palette', 'genre'), ('ours', 'encoder_sha256', 'other'),
                                   ('ours_no_style', 'model', {}), ('g2g', 'temperature', 0.1),
                                   ('ref_rerank', 'selection', {}), ('layered', 'midi_sha256', 'other')]:
            with self.subTest(system=system, key=key):
                data = load('results/transfer.json')
                row = next(r for r in data['rows'] if r['system'] == system)
                row['generation'][key] = value
                with self.assertRaises(ValueError):
                    transfer_fields(data)
