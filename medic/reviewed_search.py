"""Validate a reviewed subset of an existing literature search plan."""
import json
from pathlib import Path

from .ledger import canonical_json_bytes, deterministic_id, sha256_digest
from .search_transport import validate_query


PLAN_LABELS = {'pubmed', 'europe pmc', 'clinicaltrials.gov', 'official guidelines', 'pubmed and europe pmc'}


def add_search_review_arguments(parser):
    parser.add_argument('--reviewed-search-file', type=Path, help='reviewed subset of a saved search plan')
    parser.add_argument('--expected-search-review-sha256', help='canonical SHA-256 of the reviewed query file')


def read_search_review(args):
    path, expected = args.reviewed_search_file, args.expected_search_review_sha256
    if path is None and expected is None:
        return None
    if path is None or not expected:
        raise ValueError('reviewed search requires a query file and its expected SHA-256')
    document = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(document, dict):
        raise ValueError('reviewed search requires a query file containing an object')
    return document


def has_plan_label(query):
    head, separator, tail = query.partition(' | ')
    return bool(separator) and (head.casefold() in PLAN_LABELS or ' | ' in tail)


def _expression(query):
    parts = query.split(' | ', 2)
    if len(parts) == 3 and parts[0].casefold() in PLAN_LABELS and parts[1].strip():
        return parts[2].strip()
    return query


def resolve_reviewed_search(records, case_id, document=None, expected_sha256=None):
    """Resolve an explicit selection or revalidate one already approved in this run."""
    approvals = [r for r in records if r['kind'] == 'SEARCH_APPROVED']
    pinned = [r['payload'] for r in approvals if 'search_review_sha256' in r['payload']]
    if document is None and expected_sha256 is None:
        if not pinned:
            return None
        if len(pinned) != 1:
            raise ValueError('multiple reviewed search approvals in one run')
        document = {'queries': pinned[0]['queries']}
        expected_sha256 = pinned[0]['search_review_sha256']
    if not isinstance(document, dict) or set(document) != {'queries'} or not expected_sha256:
        raise ValueError('reviewed search requires a query file and its expected SHA-256')
    queries = document['queries']
    if (not isinstance(queries, list) or not queries or any(not isinstance(q, str) for q in queries)
            or len(set(queries)) != len(queries)):
        raise ValueError('reviewed search requires distinct, nonempty query strings')
    if sha256_digest(canonical_json_bytes(document)) != expected_sha256:
        raise ValueError('reviewed search SHA-256 differs from the expected file')

    plans = [r for r in records if r['kind'] == 'SEARCH_REVIEW_REQUIRED']
    if len(plans) != 1:
        raise ValueError('one saved source search plan is required for a reviewed subset')
    source = plans[0]
    if source['natural_key'] != deterministic_id('search-review', source['payload']):
        raise ValueError('saved source search plan integrity mismatch')
    allowed = {_expression(q) for q in source['payload']['queries']}
    for query in queries:
        if '|' in query or query != validate_query(query, [case_id]) or query not in allowed:
            raise ValueError('reviewed queries must be exact expressions from the saved plan')

    result = {'queries': queries, 'search_review_sha256': expected_sha256,
              'source_plan_sha256': sha256_digest(canonical_json_bytes(source['payload']))}
    if approvals and (len(approvals) != 1 or approvals[0]['payload'] != result
                      or approvals[0]['natural_key'] != deterministic_id('search-review', document)):
        raise ValueError('approved search scope is pinned to this run')
    if not approvals and any(r['kind'] in {'SOURCE_SEARCH_COMPLETED', 'LITERATURE_SEARCH_SNAPSHOT'} for r in records):
        raise ValueError('a reviewed search cannot replace an existing retrieval')
    return result
