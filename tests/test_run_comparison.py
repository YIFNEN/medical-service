import unittest


class ComparisonTests(unittest.TestCase):
    def test_changes_preserve_each_runs_source_order(self):
        from types import SimpleNamespace
        from medic.comparison import compare_results

        def snapshot(run_id, ids):
            return SimpleNamespace(
                run_id=run_id, case_id='synthetic',
                patient_context={
                    'fact_details': [{'fact_id': i} for i in ids],
                    'imaging_reviews': [{'review_id': i} for i in ids],
                },
                evidence_cards=[SimpleNamespace(
                    evidence_id=i, source_sha256=i, source_text=i,
                    analysis_scope='ABSTRACT', fulltext_status='NOT_REQUESTED',
                ) for i in ids],
                calls=(), synthesis=SimpleNamespace(model_dump=lambda **kwargs: {}),
                created_at=None, data_cutoff=None,
            )

        before = snapshot('before', ['c', 'shared', 'b', 'd', 'b', 'a', 'e'])
        after = snapshot('after', ['h', 'g', 'shared', 'f', 'j', 'i', 'j'])
        result = compare_results(before, after)
        expected = {'added': ['h', 'g', 'f', 'j', 'i'], 'removed': ['c', 'b', 'd', 'a', 'e']}
        for section, key in [('facts', 'fact_id'), ('imaging', 'review_id'), ('evidence', 'evidence_id')]:
            for direction, ids in expected.items():
                with self.subTest(section=section, direction=direction):
                    self.assertEqual([item[key] for item in result[section][direction]], ids)

    def test_changed_acquisition_is_not_called_progression(self):
        from medic.comparison import compare_results
        from types import SimpleNamespace
        class Synthesis:
            def model_dump(self, **kwargs):
                return {'agreements': ['different']}
        before = SimpleNamespace(run_id='old', case_id='same', patient_context={'fact_details': [],
            'imaging_reviews': [{'review_id':'old', 'conditions': 'supine', 'angle': 10}]},
            evidence_cards=(), calls=(), synthesis=Synthesis(), created_at=None, data_cutoff=None)
        after = SimpleNamespace(**{**before.__dict__, 'run_id':'new', 'patient_context': {'fact_details': [],
            'imaging_reviews': [{'review_id':'new', 'conditions': 'standing', 'angle': 12}]}})
        result = compare_results(before, after)
        self.assertEqual(result['clinical_change'], 'NOT_INFERRED')
        self.assertTrue(result['imaging_changed'])
        after.case_id = 'different'
        with self.assertRaises(ValueError):
            compare_results(before, after)
