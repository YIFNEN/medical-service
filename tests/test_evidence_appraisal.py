from datetime import UTC, datetime
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from medic.config import ModelRegistry
from medic.evidence import EvidenceBundle, normalize_pubmed, normalize_europe_pmc
from medic.ledger import AppendOnlyJsonlLedger
from medic.providers import ApprovedGateway, RecordedGateway
from medic.research_contracts import EvidenceCard


class EvidenceAppraisalTests(unittest.TestCase):
    def test_codex_abstract_resume_uses_an_exact_anchor_after_rejected_quote(self):
        from medic.evidence_appraisal import EvidenceAppraiser

        class RecordedCodex(RecordedGateway):
            backend = 'codex'

        source = 'Some adults received followup.\nThe outcome measure was documented.'
        card = normalize_pubmed({'uid': '123', 'title': 'Synthetic abstract', '_abstract': source}, datetime.now(UTC))
        invalid = {'fields': [{'field': 'findings', 'value': 'An unsupported outcome', 'quote': 'Invented result'}],
                   'applicability': [], 'limitations': [], 'missing_fields': []}
        recovered = {**invalid, 'fields': [{'field': 'findings', 'value': 'An outcome was recorded', 'line': 2}]}
        with tempfile.TemporaryDirectory() as temp:
            ledger = AppendOnlyJsonlLedger(Path(temp) / 'ledger.jsonl')
            gateway = RecordedCodex('openai', 'model', [invalid, recovered])
            appraiser = EvidenceAppraiser(ApprovedGateway(gateway), ledger)
            estimate = ModelRegistry.default().estimate_deliberation_cost(100).approve().model_copy(update={
                'backend': 'codex', 'codex_calls': 2, 'transmission_approved': True})
            with self.assertRaisesRegex(ValueError, 'quote location'):
                appraiser.appraise(card, {}, estimate)
            self.assertFalse(any(r['kind'] == 'PROVIDER_CALL_COMPLETED' for r in ledger.records()))
            reviewed = appraiser.appraise(card, {}, estimate)
            field, = reviewed.field_support
            self.assertEqual(reviewed.analysis_scope, 'ABSTRACT')
            self.assertEqual(field.quote, 'The outcome measure was documented.')
            self.assertEqual(source[field.source_start:field.source_end], field.quote)
            self.assertEqual(appraiser.appraise(card, {}, estimate), reviewed)
            reservations = [r for r in ledger.records() if r['kind'] == 'CODEX_ATTEMPT_RESERVED']
            self.assertEqual(len(reservations), 2)
            self.assertEqual(gateway.call_count, 2)

    def test_codex_fulltext_resume_anchors_to_prose_without_isolated_table_cells(self):
        from medic.evidence_appraisal import EvidenceAppraiser
        from medic.research_contracts import SourcePassage

        class RecordedCodex(RecordedGateway):
            backend = 'codex'

        prose = 'The investigators documented the outcome for twenty participants.'
        cell = '18'
        source = prose + '\n' + cell
        card = normalize_pubmed({'uid': '123', 'title': 'Synthetic full text'}, datetime.now(UTC))
        card = card.model_copy(update={'access_level': 'FULL_TEXT', 'fulltext_status': 'ACQUIRED',
            'source_sha256': 'sha256:' + 'a' * 64, 'source_text': source, 'source_passages': (
                SourcePassage(locator='xml:article/body[1]/p[1]', text=prose, start=0, end=len(prose)),
                SourcePassage(locator='xml:article/body[1]/table-wrap[1]/table[1]/td[1]', text=cell,
                              start=len(prose) + 1, end=len(source)),
            )})
        invalid = {'fields': [{'field': 'findings', 'value': 'An invented outcome', 'quote': 'Invented result'}],
                   'applicability': [], 'limitations': [], 'missing_fields': []}
        table_only = {**invalid, 'fields': [{'field': 'findings', 'value': 'An isolated value', 'line': 2}]}
        recovered = {**invalid, 'fields': [{'field': 'findings', 'value': 'An outcome was documented', 'line': 1}]}
        with tempfile.TemporaryDirectory() as temp:
            ledger = AppendOnlyJsonlLedger(Path(temp) / 'ledger.jsonl')
            gateway = RecordedCodex('openai', 'model', [invalid, table_only, recovered])
            appraiser = EvidenceAppraiser(ApprovedGateway(gateway), ledger)
            estimate = ModelRegistry.default().estimate_deliberation_cost(100).approve().model_copy(update={
                'backend': 'codex', 'codex_calls': 3, 'transmission_approved': True})
            with self.assertRaisesRegex(ValueError, 'quote location'):
                appraiser.appraise(card, {}, estimate)
            with self.assertRaisesRegex(ValueError, 'unknown full text source line'):
                appraiser.appraise(card, {}, estimate)
            self.assertFalse(any(r['kind'] == 'PROVIDER_CALL_COMPLETED' for r in ledger.records()))
            result = appraiser.appraise(card, {}, estimate)
            field, = result.field_support
            self.assertEqual(result.analysis_scope, 'FULL_TEXT')
            self.assertEqual(field.source_locator, 'xml:article/body[1]/p[1]')
            self.assertEqual(field.quote, prose)
            self.assertEqual(source[field.source_start:field.source_end], prose)
            self.assertEqual(appraiser.appraise(card, {}, estimate), result)
            self.assertEqual(gateway.call_count, 3)

    def test_legacy_webpage_appraisal_reuses_a_verified_cached_quote(self):
        from medic.evidence_appraisal import EvidenceAppraiser

        source = 'An exact source sentence.'
        card = EvidenceCard(evidence_id='legacy-page', source='GUIDELINE', title='Synthetic old guidance',
            url='https://example.com/guidance', retrieved_at=datetime.now(UTC), study_design='guideline',
            population='unknown', findings=(), limitations=(), access_level='WEBPAGE', source_text=source)
        payload = {'fields': [{'field': 'findings', 'value': 'A verified sentence', 'quote': source}],
                   'applicability': [], 'limitations': [], 'missing_fields': []}
        with tempfile.TemporaryDirectory() as temp:
            ledger = AppendOnlyJsonlLedger(Path(temp) / 'ledger.jsonl')
            gateway = RecordedGateway('anthropic', 'model', [payload])
            appraiser = EvidenceAppraiser(ApprovedGateway(gateway), ledger)
            estimate = ModelRegistry.default().estimate_deliberation_cost(100).approve()
            with patch('medic.evidence_appraisal._webpage_lines', return_value={}):
                old_result = appraiser.appraise(card, {}, estimate)
            self.assertEqual(appraiser.appraise(card, {}, estimate), old_result)
            self.assertEqual(gateway.call_count, 1)

    def test_webpage_anchor_preserves_exact_text_and_rejects_unknown_lines_before_cache(self):
        from medic.evidence_appraisal import EvidenceAppraiser

        repeated = 'A non‑breaking\u00a0space appears here.'
        source = f'  {repeated}\n\nIntervening heading\n{repeated}\n'
        card = EvidenceCard(evidence_id='synthetic-reference', source='GUIDELINE', title='Synthetic guidance',
            url='https://example.com/guidance', retrieved_at=datetime.now(UTC), study_design='guideline',
            population='unknown', findings=(), limitations=(), access_level='WEBPAGE', source_text=source)
        valid = {'fields': [{'field': 'findings', 'value': 'A verified paragraph', 'line': 3}],
                 'applicability': [], 'limitations': [], 'missing_fields': []}
        invalid = {**valid, 'fields': [{**valid['fields'][0], 'line': 99}]}
        with tempfile.TemporaryDirectory() as temp:
            ledger = AppendOnlyJsonlLedger(Path(temp) / 'ledger.jsonl')
            gateway = RecordedGateway('anthropic', 'model', [invalid, valid])
            appraiser = EvidenceAppraiser(ApprovedGateway(gateway), ledger)
            estimate = ModelRegistry.default().estimate_deliberation_cost(100).approve()
            with self.assertRaisesRegex(ValueError, 'unknown webpage source line'):
                appraiser.appraise(card, {}, estimate)
            self.assertFalse(any(r['kind'] == 'PROVIDER_CALL_COMPLETED' for r in ledger.records()))
            reviewed = appraiser.appraise(card, {}, estimate)
            field, = reviewed.field_support
            self.assertEqual(reviewed.analysis_scope, 'WEBPAGE')
            self.assertEqual(field.quote, repeated)
            self.assertEqual(field.source_start, source.rindex(repeated))
            self.assertEqual(source[field.source_start:field.source_end], field.quote)
            self.assertEqual(appraiser.appraise(card, {}, estimate), reviewed)
            self.assertEqual(gateway.call_count, 2)

    def test_doi_bridge_deduplicates_records_with_different_available_ids(self):
        now = datetime.now(UTC)
        first = normalize_pubmed({"uid": "123", "title": "Study", "elocationid": "doi: 10.1/test"}, now)
        second = normalize_europe_pmc({"id": "PMC1", "title": "Study", "doi": "https://doi.org/10.1/TEST"}, now)
        self.assertEqual(len(EvidenceBundle.deduplicated((first, second)).cards), 1)

    def test_appraisal_requires_exact_source_quotes_and_preserves_abstract_scope(self):
        from medic.evidence_appraisal import EvidenceAppraiser
        now = datetime.now(UTC)
        card = normalize_pubmed({"uid": "123", "title": "Study", "_abstract": "Twenty adults were followed for one year."}, now)
        payload = {"fields": [{"field": "population", "value": "20 adults", "quote": "Twenty adults"}],
                   "applicability": ["Single-year followup does not establish long-term prognosis."],
                   "limitations": ["Abstract only"], "missing_fields": ["comparator", "effect_estimates"]}
        with tempfile.TemporaryDirectory() as temp:
            raw = RecordedGateway("anthropic", "model", [payload])
            appraiser = EvidenceAppraiser(ApprovedGateway(raw), AppendOnlyJsonlLedger(Path(temp) / "ledger.jsonl"))
            estimate = ModelRegistry.default().estimate_deliberation_cost(100).approve()
            result = appraiser.appraise(card, {"confirmed_facts": []}, estimate)
            self.assertEqual(result.population, "20 adults")
            self.assertEqual(result.access_level, "ABSTRACT")
            self.assertEqual(result.field_support[0].quote, "Twenty adults")
            self.assertEqual(appraiser.appraise(card, {"confirmed_facts": []}, estimate), result)
            self.assertEqual(raw.call_count, 1)
            bad = {**payload, "fields": [{"field": "effect_estimates", "value": "90%", "quote": "Ninety percent"}]}
            retry = RecordedGateway("anthropic", "different", [bad, payload])
            other = EvidenceAppraiser(ApprovedGateway(retry), appraiser.ledger)
            with self.assertRaisesRegex(ValueError, "quote"):
                other.appraise(card, {}, estimate)
            recovered = other.appraise(card, {}, estimate)
            self.assertEqual(recovered.population, "20 adults")
            self.assertEqual(other.appraise(card, {}, estimate), recovered)
            self.assertEqual(retry.call_count, 2)
