"""Synthetic patient records only. A question's allowlist is not proof of identity."""
import json

import pytest

from medic.ledger import AppendOnlyJsonlLedger
from medic.question_runtime import available_references, attach_questions
from medic.questions import CaseQuestionService, evaluate_question, validate_question_claims


def question(**axes):
    return dict(question_id="left", type="CURRENT_STATE", text="Left ankle at follow-up?",
                target="ankle", assessment_time="2025-02-01", allowed_fact_ids=["f"],
                record_scope=dict(anatomy="ankle", laterality="left", **axes))


def context(**fields):
    scope = dict(anatomical_site="ankle", laterality="L", event_date="2025-01-01")
    scope.update(fields)
    return dict(case_id="c", fact_details=[dict(fact_id="f", user_confirmed=True, scope=scope)])


def check(q, ctx, expected, key="", kind="fact"):
    available = available_references(ctx)
    result = evaluate_question(q, available=available)
    assert result.status == expected
    claim = dict(claim_id="answer", question_id=q["question_id"], text="Synthetic", status="ANSWER",
                 citations={kind + "_ids": q["allowed_" + kind + "_ids"]})
    checked, = validate_question_claims([q], [claim], available=available)
    assert checked.accepted == (expected == "ANSWER") and checked.status == expected
    if key:
        assert any(key in reason for reason in result.reasons)
        assert any(key in reason for reason in checked.reasons)


@pytest.mark.parametrize("axis,value,reason", [
    ("laterality", "RT", "laterality"), ("anatomical_site", "wrist", "anatomy"),
    ("patient_id", "other", "patient_id"), ("episode_id", "B", "episode_id"),
    ("epoch_id", "before", "epoch_id"), ("event_date", "2025-03-01", "as_of")])
def test_allowlist_cannot_override_record_scope(axis, value, reason):
    q = question(patient_id="p", episode_id="A", epoch_ids=["after"], as_of="2025-02-01")
    good = dict(patient_id="p", episode_id="A", epoch_id="after")
    check(q, context(**good), "ANSWER")
    check(q, context(**{**good, axis: value}), "CONFLICT", reason)


def test_reviewed_scope_and_dates_only_from_active_matching_event():
    ctx = context(event_date=None)
    q = question(episode_id="A", epoch_ids=["before", "after"], as_of="2025-02-01")
    check(q, ctx, "MISSING_DATA", "episode_id")
    review = dict(fact_id="f", context=dict(episode_id="A", epoch_id="before", laterality="left"),
                  dates=[dict(role="acquisition", precision="day", value="2025-01-02")])
    ctx["case_context"] = dict(review_inputs=[dict(review=review)])
    check(q, ctx, "ANSWER")
    review["context"]["laterality"] = "right"
    check(q, ctx, "CONFLICT", "laterality")
    review["context"]["laterality"] = "left"
    review["dates"][0]["role"] = "issuance"
    check(q, ctx, "MISSING_DATA", "as_of")
    review["fact_id"] = "unrelated"
    check(q, ctx, "MISSING_DATA", "epoch_id")


def test_measurements_do_not_inherit_fact_scope():
    ctx = context()
    ctx["imaging_reviews"] = [dict(review_status="USER_REVIEWED", conditions=dict(dates=["20250110"]),
        measurements=[dict(fact_id="m", metadata=dict(anatomy="ankle", laterality="R"))])]
    q = dict(question(as_of="2025-02-01"), allowed_fact_ids=[], allowed_measurement_ids=["m"])
    check(q, ctx, "CONFLICT", "laterality", "measurement")
    ctx["imaging_reviews"][0]["measurements"][0]["metadata"]["laterality"] = "LEFT"
    check(q, ctx, "ANSWER", kind="measurement")
    ctx["imaging_reviews"][0]["conditions"]["dates"].append("20250301")
    check(q, ctx, "MISSING_DATA", "as_of", "measurement")


def test_pinned_history_and_live_recheck_are_question_local(tmp_path):
    ledger = AppendOnlyJsonlLedger(tmp_path / "ledger.jsonl")
    service = CaseQuestionService(ledger)
    q = question()
    old = dict(q, question_id="legacy")
    del old["record_scope"]
    bundle = dict(case_id="c", reviewer="reviewer", reason="synthetic", questions=[old])
    refs = available_references(context())
    previous = service.save(bundle, available=refs)
    assert "record_scope" not in json.dumps(previous.model_dump(mode="json"))
    service.save(dict(bundle, questions=[old, q], replaces=previous.event_id), available=refs)
    assert [e.status for e in service.load("c").evaluations] == ["ANSWER", "ANSWER"]
    live = attach_questions(ledger, "c", context(laterality="right"))
    assert [e["status"] for e in live["question_evaluations"]] == ["ANSWER", "CONFLICT"]


@pytest.mark.parametrize("scope", [{}, {"epoch_ids": ["a", "a"]}, {"laterality": "unknown"},
                                  {"as_of": "2025-02-30"}])
def test_invalid_record_scope(scope):
    with pytest.raises(ValueError):
        evaluate_question(dict(question(), record_scope=scope), available=available_references(context()))


def test_reviewer_cannot_introduce_an_opposite_side_record_for_a_scoped_claim():
    from medic.claim_grounding import ground_synthesis
    from tests.test_question_grounding_pipeline import claim, synthesis, review, fixtures

    ctx = context()
    ctx["fact_details"].append(dict(fact_id="other", user_confirmed=True, scope=dict(laterality="R")))
    ctx["scoped_questions"] = [question()]
    parsed = synthesis([claim(question_id="left", citations={"fact_ids": ["f"]})], question_ids=["left"])
    evidence = (fixtures.TribunalTests().evidence(),)
    def grounded(fid):
        checked = review(parsed, overrides={"answer": dict(patient_fact_ids=[fid],
                                                           evidence_ids=[], source_quotes=[])})
        return ground_synthesis(parsed, (checked,), evidence, ctx)[0]
    assert grounded("f").question_claims[0].text == parsed.question_claims[0].text
    rejected = grounded("other")
    assert rejected.question_claims[0].text.startswith("판단 보류")
    assert rejected.conditional_actions[0].action.startswith("판단 보류")


def test_scoped_answer_requires_explicit_patient_reference():
    answer = dict(claim_id="a", question_id="left", text="Synthetic", status="ANSWER")
    result, = validate_question_claims([question()], [answer], available=available_references(context()))
    assert not result.accepted and result.status == "MISSING_DATA"


def test_omitted_dates_and_unconfirmed_facts_cannot_supply_a_cutoff():
    ctx = context()
    ctx["fact_details"][0]["event_date_omitted"] = True
    check(question(as_of="2025-02-01"), ctx, "MISSING_DATA", "as_of")
    ctx["fact_details"][0]["user_confirmed"] = False
    check(question(), ctx, "CONFLICT", "unknown_fact_reference")


def test_reviewed_anatomical_sites_are_explicit_not_substring_matches():
    q = dict(question(), record_scope={"anatomy": ["Ankle", "medial malleolus"], "laterality": "left"})
    check(q, context(anatomical_site="MEDIAL MALLEOLUS"), "ANSWER")
    check(q, context(anatomical_site="lateral malleolus"), "CONFLICT", "anatomy")
    for invalid in ([], ["Ankle", "ankle"], ["unknown"]):
        with pytest.raises(ValueError):
            evaluate_question(dict(q, record_scope={"anatomy": invalid}), available=available_references(context()))
