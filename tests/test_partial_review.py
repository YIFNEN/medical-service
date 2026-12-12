import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

from medic.cli import _interactive_review, _latest_context
from medic.extraction import ClinicalExtractionService, ExtractionResult, FactReconciliation, ReconciledFact, FactKey
from medic.ledger import AppendOnlyJsonlLedger
from medic.research_contracts import FactScope


def dated_extraction():
    fact = ReconciledFact(fact_key=FactKey.HARDWARE, proposed_value='device described',
                          source_locators=('synthetic|pdf_page|page:2',),
                          supporting_providers=('openai',), conflict=False,
                          requires_user_confirmation=True, verification_note='check',
                          scope=FactScope(event_date='03-04-2001', laterality='RIGHT',
                                          source_kind='RADIOLOGY_REPORT'))
    return ExtractionResult(extraction_id='ex', intake_id='in', case_id='case', independent_batches=(),
                            reconciliation=FactReconciliation(provider_response_id='r', facts=(fact,), uncertainties=()))


def test_exam_date_can_be_excluded_from_event_without_changing_source(tmp_path):
    result = dated_extraction()
    fact = result.reconciliation.facts[0]
    gateways = dict.fromkeys(('openai', 'google', 'anthropic'))
    service = ClinicalExtractionService(tmp_path, gateways)
    ledger = AppendOnlyJsonlLedger(tmp_path / 'ledger.jsonl')
    with patch('builtins.input', return_value='/no-date device on exam, placement date unknown'):
        _interactive_review(service, result)
    first = ledger.path.read_bytes()
    restarted = ClinicalExtractionService(tmp_path, gateways)
    restarted.confirm(result, {})
    detail, = _latest_context(ledger, result.case_id)['fact_details']
    assert detail['scope']['event_date'] is None
    assert detail['value'] == 'device on exam, placement date unknown'
    assert detail['scope'] == {**fact.scope.model_dump(mode='json'), 'event_date': None}
    assert fact.scope.event_date == '03-04-2001'
    assert detail['fact_id'] == fact.fact_id
    assert detail['source_locators'] == list(fact.source_locators)
    assert ledger.path.read_bytes() == first


def test_batch_date_exclusion_requires_review_and_survives_replay(tmp_path):
    result = dated_extraction()
    fact, = result.reconciliation.facts
    service = ClinicalExtractionService(tmp_path, dict.fromkeys(('openai', 'google', 'anthropic')))
    ledger = AppendOnlyJsonlLedger(tmp_path / 'ledger.jsonl')
    for choices, omitted in [({fact.fact_id: None}, fact.fact_id), ({fact.fact_id: 'text'}, 'unknown')]:
        with pytest.raises(ValueError, match='reviewed'):
            service.confirm(result, choices, omit_event_date_ids={omitted})
    assert not ledger.records()
    initial = service.confirm(result, {fact.fact_id: 'on exam'}, omit_event_date_ids={fact.fact_id})
    assert initial['fact_details'][0]['scope']['event_date'] is None
    assert service.confirm(result, {}) == initial
    assert len(ledger.records()) == 1
    service.save_decision(result, fact.fact_id, None, withdraw=True)
    assert service.pending_facts(result) == (fact,)
    assert not _latest_context(ledger, result.case_id)['fact_details']
    other = result.model_copy(update={'case_id': 'other'})
    assert service.confirm(other, {fact.fact_id: 'device'})['fact_details'][0]['scope'] == fact.scope.model_dump()


def test_date_exclusion_does_not_need_a_completed_review_to_take_effect(tmp_path):
    result = dated_extraction()
    fact, = result.reconciliation.facts
    service = ClinicalExtractionService(tmp_path, dict.fromkeys(('openai', 'google', 'anthropic')))
    ledger = AppendOnlyJsonlLedger(tmp_path / 'ledger.jsonl')
    service.confirm(result, {fact.fact_id: fact.proposed_value})
    service.save_decision(result, fact.fact_id, 'seen on exam', omit_event_date=True)
    detail, = _latest_context(ledger, result.case_id)['fact_details']
    assert detail['scope']['event_date'] is None
    assert service.confirm(result, {})['fact_details'] == [detail]


def test_excluding_date_invalidates_old_review_even_if_wording_is_unchanged(tmp_path):
    from medic.case_cli import _available_facts
    from medic.case_context import CaseContextService
    from medic.research_contracts import ConfirmedFactDetail

    result = dated_extraction()
    fact, = result.reconciliation.facts
    service = ClinicalExtractionService(tmp_path, dict.fromkeys(('openai', 'google', 'anthropic')))
    ledger = AppendOnlyJsonlLedger(tmp_path / 'ledger.jsonl')
    service.confirm(result, {fact.fact_id: fact.proposed_value})
    review = dict(schema_version='source-input-review/1', fact_id=fact.fact_id,
                  context=dict(case_id='case', laterality='right'), classification='clinician_assertion',
                  missingness='present', dates=[dict(role='event', precision='day', value='2001-04-03')])
    def save(**kwargs):
        return CaseContextService(ledger).review_input(
            'case', review, available_facts=_available_facts(ledger, 'case', None),
            reviewer='synthetic', reason='check dates', **kwargs)

    old = save()
    service.save_decision(result, fact.fact_id, fact.proposed_value, omit_event_date=True)
    for step in ('partial', 'final'):
        if step == 'final':
            service.confirm(result, {})
        ctx = _latest_context(ledger, 'case')
        assert not ctx['case_context']['review_inputs']
        assert ctx['case_context']['stale_input_review_ids'] == [old.event_id]
        assert ConfirmedFactDetail.model_validate_json(
            json.dumps(ctx['fact_details'][0])).scope.event_date is None
    review['dates'][0]['role'] = 'acquisition'
    new = save(replaces=old.event_id)
    active, = _latest_context(ledger, 'case')['case_context']['review_inputs']
    assert active['event_id'] == new.event_id


def test_interrupted_review_cannot_reverse_a_concurrent_withdrawal(tmp_path):
    result = dated_extraction()
    fact, = result.reconciliation.facts
    second = fact.model_copy(update={'fact_key': FactKey.ALIGNMENT})
    result = result.model_copy(update={'reconciliation': result.reconciliation.model_copy(
        update={'facts': (fact, second)})})
    service = ClinicalExtractionService(tmp_path, dict.fromkeys(('openai', 'google', 'anthropic')))

    def answers():
        yield '/no-date on exam'
        service.save_decision(result, fact.fact_id, None, withdraw=True)
        yield '?'

    with patch('builtins.input', side_effect=answers()), pytest.raises(ValueError, match='missing high-impact'):
        _interactive_review(service, result)
    assert service.pending_facts(result) == (fact,)


@pytest.mark.parametrize('wording', ['  ', 42])
def test_invalid_corrections_cannot_restore_excluded_dates(tmp_path, wording):
    result = dated_extraction()
    fact, = result.reconciliation.facts
    service = ClinicalExtractionService(tmp_path, dict.fromkeys(('openai', 'google', 'anthropic')))
    service.confirm(result, {fact.fact_id: 'on exam'}, omit_event_date_ids={fact.fact_id})
    with pytest.raises(ValueError, match='wording'):
        service.save_decision(result, fact.fact_id, wording)
    with pytest.raises(ValueError, match='wording'):
        service.confirm(result, {fact.fact_id: wording})
    assert service.confirm(result, {})['fact_details'][0]['scope']['event_date'] is None


class PartialReviewTests(unittest.TestCase):
    def test_reverting_to_previous_decision_remains_latest(self):
        from medic.cli import _latest_context
        from medic.ledger import AppendOnlyJsonlLedger

        with tempfile.TemporaryDirectory() as temp:
            fact = ReconciledFact(fact_key=FactKey.UNION, proposed_value='A', source_locators=('a',),
                                  supporting_providers=('openai',), conflict=True,
                                  requires_user_confirmation=True, verification_note='check')
            result = ExtractionResult(extraction_id='ex', intake_id='in', case_id='case', independent_batches=(),
                                      reconciliation=FactReconciliation(provider_response_id='r', facts=(fact,), uncertainties=()))
            service = ClinicalExtractionService(Path(temp), dict.fromkeys(('openai', 'google', 'anthropic')))
            ledger = AppendOnlyJsonlLedger(Path(temp) / 'ledger.jsonl')
            for value in ('A', 'B', 'A'):
                service.confirm(result, {fact.fact_id: value})
            self.assertEqual(service.saved_decisions(result)[fact.fact_id], 'A')
            self.assertEqual(_latest_context(ledger, 'case')['fact_details'][0]['value'], 'A')
            count = len(ledger.records())
            service.confirm(result, {fact.fact_id: 'A'})
            self.assertEqual(len(ledger.records()), count)
            service.save_decision(result, fact.fact_id, None, withdraw=True)
            service.confirm(result, {fact.fact_id: 'A'})
            self.assertEqual(_latest_context(ledger, 'case')['fact_details'][0]['value'], 'A')

    def test_partial_decisions_and_withdrawal_survive_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            fact = ReconciledFact(fact_key=FactKey.UNION, proposed_value='uncertain', source_locators=('a',),
                                  supporting_providers=('openai',), conflict=True,
                                  requires_user_confirmation=True, verification_note='check')
            result = ExtractionResult(extraction_id='ex', intake_id='in', case_id='case', independent_batches=(),
                                      reconciliation=FactReconciliation(provider_response_id='r', facts=(fact,), uncertainties=()))
            service = ClinicalExtractionService(Path(temp), dict.fromkeys(('openai','google','anthropic')))
            service.save_decision(result, fact.fact_id, 'source wording')
            self.assertFalse(service.pending_facts(result))
            service.confirm(result, {})
            service.save_decision(result, fact.fact_id, None, withdraw=True)
            self.assertEqual(len(service.pending_facts(result)), 1)
            from medic.cli import _latest_context
            from medic.ledger import AppendOnlyJsonlLedger
            self.assertFalse(_latest_context(AppendOnlyJsonlLedger(Path(temp) / 'ledger.jsonl'), 'case')['fact_details'])
            service.save_decision(result, fact.fact_id, None)
            self.assertFalse(service.pending_facts(result))
            self.assertFalse(service.confirm(result, {})['fact_details'])
