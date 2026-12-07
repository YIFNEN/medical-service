"""Recorded checks for approval of the exact outgoing search terms."""
import json
from pathlib import Path

import httpx
import pytest

from medic.cli import main
from medic.evidence import OfficialLiteratureRetriever, PubMedSource
from medic.ledger import AppendOnlyJsonlLedger, canonical_json_bytes, sha256_digest
from medic.providers import ApprovedGateway, RecordedGateway
from medic.workflow import ResearchRunFailed
from tests.test_blind_pipeline import forbid_network
from tests.test_workflow_resume import plan


CASE = 'synthetic-case'
RUN = 'reviewed-search'
TERMS = ('(ankle OR foot) AND imaging', 'fracture AND measurement')
LABELLED = ('PubMed | imaging | ' + TERMS[0], 'PubMed and Europe PMC | methods | ' + TERMS[1])


class RecordedSearch:
    def __init__(self):
        self.queries = []
        self.fail_once = False

    def search(self, query):
        self.queries.append(query)
        if self.fail_once:
            self.fail_once = False
            raise RetryableSearchError
        return ()


class RetryableSearchError(RuntimeError):
    pass


class StopAfterSearch(RuntimeError):
    pass


def pause_before_search(tmp_path, monkeypatch, source, queries=LABELLED):
    raw = RecordedGateway('openai', 'synthetic-codex', [dict(plan('openai'), queries=queries)] * 3)
    raw.backend = 'codex'
    monkeypatch.setattr('medic.cli.build_live_gateways', lambda *args, **kwargs: {'openai': ApprovedGateway(raw)})
    monkeypatch.setattr('medic.cli._literature_retriever', lambda _: OfficialLiteratureRetriever((source,)))

    def stop_after_search(*args, **kwargs):
        raise StopAfterSearch

    monkeypatch.setattr('medic.workflow.LiteratureScreener.issues', stop_after_search)
    AppendOnlyJsonlLedger(tmp_path / 'ledger.jsonl').append_once(
        'HIGH_IMPACT_FACTS_CONFIRMED', 'synthetic-input', {'case_id': CASE, 'context': {'fact_details': []}})
    store = ['--store', str(tmp_path)]
    execution = ['--backend', 'codex', '--codex-calls', '3', '--approve-transmission', *store]
    with pytest.raises(ResearchRunFailed, match='PermissionError'):
        main(['deliberate', CASE, '--run-id', RUN, *execution])
    assert raw.call_count == 3
    return tmp_path, raw, source, execution, store


@pytest.fixture
def paused(tmp_path, monkeypatch, request):
    return pause_before_search(tmp_path, monkeypatch, RecordedSearch(), getattr(request, 'param', LABELLED))


def review_args(root, review, *, expected=None):
    path = root / 'reviewed-search.json'
    content = canonical_json_bytes(review)
    path.write_bytes(content)
    digest = expected or sha256_digest(content)
    return ['--reviewed-search-file', str(path), '--expected-search-review-sha256', digest]


def test_bare_approval_must_not_send_labelled_search_plan(paused):
    root, raw, source, execution, _ = paused
    ledger = AppendOnlyJsonlLedger(root / 'runs' / RUN / 'ledger.jsonl')
    with pytest.raises((PermissionError, ResearchRunFailed)):
        main(['resume', RUN, '--approve-search', *execution])
    assert raw.call_count == 3
    assert source.queries == []
    assert not any(event['kind'] == 'SEARCH_APPROVED' for event in ledger.records())


def test_cli_previews_subset_then_pins_exact_query_for_interrupted_resume(paused, capsys):
    root, raw, source, execution, store = paused
    ledger = AppendOnlyJsonlLedger(root / 'runs' / RUN / 'ledger.jsonl')
    plan_payload, = [e['payload'] for e in ledger.records() if e['kind'] == 'SEARCH_REVIEW_REQUIRED']
    assert plan_payload['queries'] == list(LABELLED)
    review = {'queries': [TERMS[0]]}
    approval_args = review_args(root, review)
    Path(approval_args[1]).write_text(json.dumps(review, indent=2), encoding='utf-8')
    before = ledger.path.read_bytes()
    assert main(['literature', 'search-plan', RUN, *approval_args, *store]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary['reviewed_search']['queries'] == review['queries']
    assert summary['reviewed_search']['search_review_sha256'] == approval_args[-1]
    assert ledger.path.read_bytes() == before and source.queries == []

    resume = ['resume', RUN, *execution]
    with pytest.raises((ValueError, PermissionError, ResearchRunFailed)):
        main([*resume, *approval_args])
    assert source.queries == []
    source.fail_once = True
    with pytest.raises(ResearchRunFailed, match='RetryableSearchError'):
        main([*resume, '--approve-search', *approval_args])
    assert raw.call_count == 3
    reviewed_record, = [e['payload'] for e in ledger.records() if e['kind'] == 'SEARCH_APPROVED']
    assert reviewed_record['queries'] == review['queries']
    assert reviewed_record['search_review_sha256'] == approval_args[-1]
    assert reviewed_record['source_plan_sha256'] == sha256_digest(canonical_json_bytes(plan_payload))
    assert source.queries == [TERMS[0]]
    assert not any(e['kind'] == 'LITERATURE_SEARCH_SNAPSHOT' for e in ledger.records())

    changed = review_args(root, {'queries': [TERMS[1]]})
    with pytest.raises((ValueError, PermissionError, ResearchRunFailed)):
        main([*resume, '--approve-search', *changed])
    assert source.queries == [TERMS[0]]
    with pytest.raises(ResearchRunFailed, match='StopAfterSearch'):
        main(resume)
    assert source.queries == [TERMS[0]] * 2
    snapshot, = [e['payload'] for e in ledger.records() if e['kind'] == 'LITERATURE_SEARCH_SNAPSHOT']
    assert snapshot['bundle']['queries'] == review['queries']
    assert raw.call_count == 3
    assert [e['payload'] for e in ledger.records() if e['kind'] == 'SEARCH_APPROVED'] == [reviewed_record]


@pytest.mark.parametrize(('review', 'expected'), [
    ({'queries': [TERMS[0]]}, 'sha256:' + '0' * 64),
    ({'queries': [TERMS[0], 'invented external query']}, None),
    ({'queries': [LABELLED[0]]}, None),
    ({'queries': [TERMS[0], TERMS[0]]}, None),
    ({'queries': []}, None),
    ({'queries': TERMS[0]}, None),
    ({'queries': [TERMS[0]], 'unexpected': True}, None),
])
def test_rejects_invalid_review_file_before_search(paused, review, expected):
    root, raw, source, execution, store = paused
    args = review_args(root, review, expected=expected)
    ledger_path = root / 'runs' / RUN / 'ledger.jsonl'
    before = ledger_path.read_bytes()
    with pytest.raises((ValueError, PermissionError)):
        main(['literature', 'search-plan', RUN, *args, *store])
    with pytest.raises((ValueError, PermissionError, ResearchRunFailed)):
        main(['resume', RUN, '--approve-search', *args, *execution])
    assert ledger_path.read_bytes() == before
    assert source.queries == [] and raw.call_count == 3


@pytest.mark.parametrize('start', [0, 2], ids=['missing-hash', 'missing-file'])
def test_review_file_and_expected_hash_are_required_together(paused, start):
    root, _, source, execution, store = paused
    args = review_args(root, {'queries': [TERMS[0]]})[start:start + 2]
    with pytest.raises((ValueError, PermissionError)):
        main(['literature', 'search-plan', RUN, *args, *store])
    with pytest.raises((ValueError, PermissionError, ResearchRunFailed)):
        main(['resume', RUN, '--approve-search', *args, *execution])
    assert source.queries == []


def test_rejects_ambiguous_saved_search_plan(paused):
    root, raw, source, execution, store = paused
    ledger = AppendOnlyJsonlLedger(root / 'runs' / RUN / 'ledger.jsonl')
    ledger.append_once('SEARCH_REVIEW_REQUIRED', 'unexpected-second-plan', {'queries': [TERMS[0]]})
    args = review_args(root, {'queries': [TERMS[0]]})
    with pytest.raises((ValueError, PermissionError)):
        main(['literature', 'search-plan', RUN, *args, *store])
    with pytest.raises((ValueError, PermissionError, ResearchRunFailed)):
        main(['resume', RUN, '--approve-search', *args, *execution])
    assert source.queries == [] and raw.call_count == 3


def test_only_selected_boolean_expression_reaches_http_query_parameter(tmp_path, monkeypatch):
    observed = []

    def respond(request):
        observed.append(request.url.params['term'])
        return httpx.Response(200, json={'esearchresult': {'idlist': [], 'count': 0}})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        root, raw, _, execution, _ = pause_before_search(tmp_path, monkeypatch, PubMedSource(client))
        assert observed == []
        args = review_args(root, {'queries': [TERMS[0]]})
        with pytest.raises(ResearchRunFailed, match='StopAfterSearch'):
            main(['resume', RUN, '--approve-search', *args, *execution])
    assert observed == [TERMS[0]] and raw.call_count == 3


@pytest.mark.parametrize('paused', [TERMS], indirect=True)
def test_bare_approval_preserves_legacy_unlabelled_plan(paused):
    _, raw, source, execution, _ = paused
    with pytest.raises(ResearchRunFailed, match='StopAfterSearch'):
        main(['resume', RUN, '--approve-search', *execution])
    assert source.queries == list(TERMS)
    assert raw.call_count == 3
