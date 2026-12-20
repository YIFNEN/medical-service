from .review_roles import review_label
import json
import re

from .ledger import deterministic_id
from .research_contracts import ProposedSynthesis, WithheldClaim


def synthesis_claims(synthesis):
    claims = []
    def add(location, text, identifier=None):
        if not isinstance(identifier, str) or not identifier or any(c['claim_id'] == identifier for c in claims):
            identifier = deterministic_id("synthesis-claim", {"location": location, "text": text})
        claims.append({"claim_id": identifier,
                       "location": location, "text": text})
    for field in ("agreements", "disagreements", "decision_changers"):
        for index, value in enumerate(getattr(synthesis, field)):
            add(f"{field}.{index}", value)
    for index, action in enumerate(synthesis.conditional_actions):
        add(f"conditional_actions.{index}.action", action.action)
        for field in ("prerequisites", "benefits", "downsides"):
            for offset, value in enumerate(getattr(action, field)):
                add(f"conditional_actions.{index}.{field}.{offset}", value)
    for index, claim in enumerate(synthesis.question_claims):
        add(f'question_claims.{index}.text', claim.text, claim.claim_id)
    for index, proposal in enumerate(synthesis.additional_tests):
        for field in ('test', 'question', 'urgency'):
            add(f'additional_tests.{index}.{field}', getattr(proposal, field))
        for field in ('burdens', 'alternatives'):
            for offset, value in enumerate(getattr(proposal, field)):
                add(f'additional_tests.{index}.{field}.{offset}', value)
        for offset, branch in enumerate(proposal.results_change):
            for field in ('result', 'change'):
                add(f'additional_tests.{index}.results_change.{offset}.{field}', getattr(branch, field))
    return tuple(claims)


def known_patient_fact_ids(patient):
    facts = {item['fact_id'] for item in patient.get('fact_details', ())
             if item.get('fact_id') and item.get('user_confirmed') is True
             and item.get('confirmation_scope') != 'UNREVIEWED_EXTRACTION'}
    for review in patient.get('imaging_reviews', ()):
        if review.get('review_status') not in {'USER_REVIEWED', 'EXPERT_REVIEWED'}:
            continue
        for kind in ('measurements', 'segmentations'):
            facts.update(item['fact_id'] for item in review.get(kind, ()) if item.get('fact_id'))
    return facts - set(patient.get('case_context', {}).get('ineligible_fact_ids', ()))


def _fulltext_supports(audit, cited):
    cards = {card.evidence_id: card for card in cited}
    requirements = {}
    for requirement in audit.fulltext_requirements:
        if requirement.evidence_id not in cards or requirement.evidence_id in requirements:
            return False
        requirements[requirement.evidence_id] = set(requirement.fields)
    default = set(audit.required_evidence_fields or ('population', 'study_design', 'findings'))
    for card in cited:
        if audit.requires_fulltext_verification or audit.required_evidence_fields or card.fulltext_required:
            requirements.setdefault(card.evidence_id, default)
        if audit.required_evidence_fields and card.evidence_id in requirements:
            requirements[card.evidence_id].update(audit.required_evidence_fields)
    if not requirements:
        return False
    for evidence_id, required in requirements.items():
        card = cards[evidence_id]
        if card.access_level != 'FULL_TEXT' or card.analysis_scope not in ('FULL_TEXT', 'PARTIAL_FULL_TEXT'):
            return False
        quoted = {q.quote for q in audit.source_quotes if q.evidence_id == card.evidence_id}
        verified = set()
        for field in card.field_support:
            if (field.quote in quoted and _verified_fulltext_field(card, field)):
                verified.add(field.field)
        if not required <= verified:
            return False
    return True


def _verified_fulltext_field(card, field):
    start, end = field.source_start, field.source_end
    if (start is None or end is None or not 0 <= start < end <= len(card.source_text)
            or card.source_text[start:end] != field.quote
            or not card.source_sha256 or field.source_sha256 != card.source_sha256):
        return False
    # The source hash refers to the acquired raw XML/PDF, not to extracted text.
    # Cover only recorded analyzed character ranges, including adjacent chunks.
    ranges = []
    for locator in card.analyzed_locators:
        match = re.fullmatch(r'text:characters:(\d+)-(\d+)', locator)
        if match:
            left, right = map(int, match.groups())
            if 0 <= left < right <= len(card.source_text):
                ranges.append((left, right))
    covered = start
    for left, right in sorted(ranges):
        if left > covered:
            break
        if right > covered:
            covered = right
        if covered >= end:
            return True
    return False


def _audit_outside_scope(audit, item):
    return (set(audit.evidence_ids) - set(item.citations.evidence_ids)
            or set(audit.patient_fact_ids) - set((*item.citations.fact_ids,
                                                *item.citations.measurement_ids)))


def ground_synthesis(synthesis, reviews, evidence, patient):
    claims = synthesis_claims(synthesis)
    expected = {item["claim_id"] for item in claims}
    cards = {card.evidence_id: card for card in evidence}
    facts = known_patient_fact_ids(patient)
    objections = {claim_id: [] for claim_id in expected}
    statuses = {claim_id: 'MISSING_DATA' for claim_id in expected}
    for review in reviews:
        ids = [item.claim_id for item in review.claim_reviews]
        if set(ids) != expected or len(ids) != len(expected):
            raise ValueError("claim review must cover every synthesis claim exactly once")
        localized = False
        for audit in review.claim_reviews:
            reasons = []
            if audit.verdict != "SUPPORTED":
                reasons.append(f"{review_label(review.reviewer_provider, review.role_id)}: {audit.rationale}")
                if audit.verdict == 'CONTRADICTED':
                    statuses[audit.claim_id] = 'CONFLICT'
            if set(audit.evidence_ids) - set(cards) or set(audit.patient_fact_ids) - facts:
                reasons.append("unknown evidence or patient fact ID")
            if not audit.source_quotes and not audit.patient_fact_ids:
                reasons.append("no source quote or patient fact supporting the claim")
            cited = [cards[eid] for eid in audit.evidence_ids if eid in cards]
            needs_fulltext = (audit.requires_fulltext_verification or bool(audit.required_evidence_fields)
                              or bool(audit.fulltext_requirements) or any(c.fulltext_required for c in cited))
            if needs_fulltext and not _fulltext_supports(audit, cited):
                reasons.append('claim requires full text verification of necessary methods/results; verified passages are incomplete')
            if any(c.publication_status == 'RETRACTED' or (c.publication_status in {'CORRECTION_REQUIRES_REVIEW', 'EXPRESSION_OF_CONCERN'}
                    and not c.publication_notice_reviewed) for c in cited):
                reasons.append('publication notice unresolved or source retracted')
            for quote in audit.source_quotes:
                card = cards.get(quote.evidence_id)
                source = (card.source_text or "\n".join(card.findings)) if card else ""
                if quote.evidence_id not in audit.evidence_ids or quote.quote not in source:
                    reasons.append("supporting quote absent from the cited source")
                elif card.analysis_scope == 'PARTIAL_FULL_TEXT' and not any(
                        quote.quote in field.quote for field in card.field_support):
                    reasons.append('supporting quote was not in an analyzed full text passage')
            if reasons:
                localized = True
                objections[audit.claim_id].extend(reasons)
        if (review.citation_errors or review.evidence_contradictions) and not localized:
            raise ValueError("evidence contradiction is not localized to a claim")
    known_urls = {str(card.url).rstrip("/") for card in evidence}
    questions = patient.get('scoped_questions', patient.get('typed_questions', ()))
    from .questions import QuestionContract, _parse, _reference_reasons
    from .question_runtime import available_references
    available = available_references(patient, evidence)
    questions_by_id = {q['question_id']: _parse(QuestionContract, q) for q in questions}
    proposal_counts = {}
    for proposal in synthesis.additional_tests:
        proposal_counts[proposal.proposal_id] = proposal_counts.get(proposal.proposal_id, 0) + 1
    for index, proposal in enumerate(synthesis.additional_tests):
        reasons = []
        question = questions_by_id.get(proposal.question_id)
        if question is None:
            reasons.append('additional test requires an allowed question')
        if proposal_counts[proposal.proposal_id] != 1:
            reasons.append('duplicate additional test proposal ID')
        reasons.extend(_reference_reasons(proposal.citations, question, available))
        if not any((proposal.citations.fact_ids, proposal.citations.measurement_ids, proposal.citations.evidence_ids)):
            reasons.append('additional test requires explicit source references')
        for item in claims:
            if item['location'].startswith(f'additional_tests.{index}.'):
                objections[item['claim_id']].extend(reasons)
                for review in reviews:
                    audit = next(a for a in review.claim_reviews if a.claim_id == item['claim_id'])
                    if _audit_outside_scope(audit, proposal):
                        objections[item['claim_id']].append('additional test audit uses references outside declared question-scoped citations')
    if questions or synthesis.question_claims:
        from .question_runtime import available_references
        from .questions import validate_question_claims
        results = validate_question_claims(questions, synthesis.question_claims,
            available=available_references(patient, evidence))
        for index, result in enumerate(results):
            claim = next(c for c in claims if c['location'] == f'question_claims.{index}.text')
            question = questions_by_id.get(result.question_id)
            if question and question.record_scope and any(
                    _audit_outside_scope(audit, synthesis.question_claims[index])
                    for review in reviews for audit in review.claim_reviews if audit.claim_id == claim['claim_id']):
                objections[claim['claim_id']].append('audit outside declared record-scoped citations')
                statuses[claim['claim_id']] = 'CONFLICT'
            if not result.accepted:
                objections[claim['claim_id']].extend(result.reasons)
                priority = {'MISSING_DATA': 0, 'CONFLICT': 1, 'OUT_OF_SCOPE': 2, 'SYSTEM_FAILURE': 3}
                if priority[result.status] > priority[statuses[claim['claim_id']]]:
                    statuses[claim['claim_id']] = result.status
            if synthesis.question_claims[index].numeric_estimate is not None:
                objections[claim['claim_id']].append('individual numeric model has not been independently validated for this prototype; model attestation is insufficient')
        known_questions = {q['question_id'] for q in questions}
        question_claim_ids = {c.claim_id for c in synthesis.question_claims}
        for index, action in enumerate(synthesis.conditional_actions):
            if action.action_kind == 'ADDITIONAL_TEST':
                continue  # proposals are independently grounded below, not diagnostic answers
            claim = next(c for c in claims if c['location'] == f'conditional_actions.{index}.action')
            if not action.question_ids or set(action.question_ids) - known_questions:
                objections[claim['claim_id']].append('action is not linked to allowed questions')
            if not action.claim_ids or set(action.claim_ids) - question_claim_ids:
                objections[claim['claim_id']].append('action is not linked to supporting question claims')
            if any(objections.get(identifier) for identifier in action.claim_ids):
                objections[claim['claim_id']].append('action depends on a withheld question claim')
    for claim in claims:
        from .questions import _NUMERIC_TEXT
        if not claim['location'].startswith('question_claims.') and _NUMERIC_TEXT.search(claim['text']):
            objections[claim['claim_id']].append('personal numeric estimate requires a typed question and validated numeric support')
        urls = re.findall(r"https?://[^\s<>\"\]]+", claim["text"])
        if any(url.rstrip("/.,)") not in known_urls for url in urls):
            objections[claim["claim_id"]].append("unregistered URL in claim")
    for index, action in enumerate(synthesis.conditional_actions):
        if action.decision_mode == 'SINGLE_BEST' and not any(
                q['question_id'] in action.question_ids and q['type'] == 'DECISION' for q in questions):
            target = next(c for c in claims if c['location'] == f'conditional_actions.{index}.action')
            objections[target['claim_id']].append('single-best choice requires an explicit personal decision question')
    if questions or synthesis.question_claims:
        by_id = {c.claim_id: c for c in synthesis.question_claims}
        questions_by_id = {q['question_id']: q for q in questions}
        from .questions import evaluate_question
        available = available_references(patient, evidence)
        for index, action in enumerate(synthesis.conditional_actions):
            if action.action_kind == 'ADDITIONAL_TEST':
                continue
            target = next(c for c in claims if c['location'] == f'conditional_actions.{index}.action')
            for identifier in action.claim_ids:
                dependency = by_id.get(identifier)
                if (dependency is None or dependency.status not in ('ANSWER', 'CONDITIONAL')
                        or dependency.question_id not in action.question_ids or objections.get(identifier)):
                    objections[target['claim_id']].append('action depends on a non-answer, mismatched or rejected claim')
            covered_questions = {by_id[identifier].question_id for identifier in action.claim_ids
                                 if identifier in by_id and not objections.get(identifier)
                                 and by_id[identifier].status in ('ANSWER', 'CONDITIONAL')}
            if set(action.question_ids) - covered_questions:
                objections[target['claim_id']].append('every action question requires answering support')
            if action.decision_mode == 'SINGLE_BEST':
                for question_id in action.question_ids:
                    question = questions_by_id.get(question_id)
                    if question and question['type'] == 'DECISION':
                        readiness = evaluate_question(question, available=available, decision_mode='SINGLE_BEST')
                        if readiness.status != 'ANSWER':
                            objections[target['claim_id']].extend(('single-best choice lacks personal decision conditions', *readiness.reasons))
    # If any required branch or burden fails, do not publish the rest as an accepted test.
    invalid_proposals = set()
    for index, proposal in enumerate(synthesis.additional_tests):
        items = [c for c in claims if c['location'].startswith(f'additional_tests.{index}.')]
        unresolved = False
        for offset, answer in enumerate(synthesis.question_claims):
            claim = next(c for c in claims if c['location'] == f'question_claims.{offset}.text')
            if (answer.question_id == proposal.question_id and not objections[claim['claim_id']]
                    and (answer.status in ('MISSING_DATA', 'CONFLICT', 'CONDITIONAL')
                         or (answer.status == 'ANSWER' and any(
                             value != 'NOT_ASSESSED' for value in answer.uncertainty.model_dump().values())))):
                unresolved = True
        if not unresolved:
            for item in items:
                objections[item['claim_id']].append('additional test requires an unresolved question or explicit remaining uncertainty')
        if any(objections[c['claim_id']] for c in items):
            invalid_proposals.add(proposal.proposal_id)
            for item in items:
                objections[item['claim_id']].append('additional test proposal has an unverified required component')
    proposals = {p.proposal_id: p for p in synthesis.additional_tests}
    for index, action in enumerate(synthesis.conditional_actions):
        target = next(c for c in claims if c['location'] == f'conditional_actions.{index}.action')
        if action.action_kind != 'ADDITIONAL_TEST':
            if action.proposal_ids:
                objections[target['claim_id']].append('test proposal cannot authorize treatment or management')
            continue
        linked = [proposals[pid] for pid in action.proposal_ids if pid in proposals]
        if (len(linked) != 1 or len(action.proposal_ids) != 1
                or action.proposal_ids[0] in invalid_proposals
                or proposal_counts.get(action.proposal_ids[0]) != 1
                or set(action.question_ids) != {linked[0].question_id}
                or action.action != linked[0].test
                or action.claim_ids or action.decision_mode != 'OPTIONS'):
            objections[target['claim_id']].append('information gathering requires one verified same-question proposal, exact test name and OPTIONS mode; not a diagnostic answer')
        if len(linked) == 1:
            for item in claims:
                if item['location'].startswith(f'conditional_actions.{index}.'):
                    for review in reviews:
                        audit = next(a for a in review.claim_reviews if a.claim_id == item['claim_id'])
                        if _audit_outside_scope(audit, linked[0]):
                            objections[item['claim_id']].append('test action audit uses references outside linked proposal citations')
    payload = synthesis.model_dump(mode="json")
    withheld = []
    withheld_actions = set()
    for claim in claims:
        reasons = objections[claim["claim_id"]]
        if not reasons:
            continue
        withheld.append(WithheldClaim(claim_id=claim["claim_id"], location=claim["location"],
                                     original_text=claim["text"], reasons=tuple(dict.fromkeys(reasons)),
                                     status=statuses[claim['claim_id']]))
        path = [int(item) if item.isdigit() else item for item in claim["location"].split(".")]
        target = payload
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = f"판단 보류 ({claim['claim_id']})"
        if path[0] == 'question_claims':
            target['status'] = statuses[claim['claim_id']]
        if path[0] == "conditional_actions":
            withheld_actions.add(path[1])
    for index in withheld_actions:
        payload["conditional_actions"][index]["action"] = "판단 보류: 행동 또는 전제·장단점의 근거 검증 미통과"
    payload["conditional_action_ranking"] = [item["action"] for item in payload["conditional_actions"]]
    return ProposedSynthesis.model_validate_json(json.dumps(payload)), tuple(withheld)
