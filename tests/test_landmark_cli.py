import copy
import json
from pathlib import Path

import pytest

from medic.cli import _latest_context, main
from medic.ledger import AppendOnlyJsonlLedger
from medic.slicer_review import review_template
from scripts.slicer_landmarks import reviewed_metadata
from tests.test_landmarks import source, prepared, FakeCodex, analyze


@pytest.mark.parametrize('state', ['UNREVIEWED', 'ACCEPTED', 'CORRECTED'])
def test_review_import_keeps_candidate_lineage_and_blocks_unreviewed(prepared, state, capsys):
    from medic.landmarks import load_candidate
    root, bundle = prepared
    result = analyze(prepared, FakeCodex())
    candidate = load_candidate(root, result['path'])
    manifest = json.loads(Path(candidate['manifest_path']).read_bytes())
    exported = review_template(manifest, candidate['series_uid'])
    points = copy.deepcopy(candidate['points_lps'])
    if state == 'CORRECTED':
        points[1][0] += .1
    metadata = reviewed_metadata(candidate, result['path'], points, reviewer='reviewer',
        landmarks=['anterior visible endpoint', 'posterior visible endpoint'],
        plane_definition='selected sagittal slice', confirmed=True)
    if state == 'UNREVIEWED':
        metadata['llm_provenance']['review_state'] = 'UNREVIEWED'
    exported['markups'] = [dict(kind='line', coordinate_system='LPS', points=points,
                               metadata=metadata, measurement_id='reviewed-landmarks')]
    path = root / 'export.json'
    path.write_text(json.dumps(exported), encoding='utf-8')
    args = ['dicom', 'import-review', '--manifest', candidate['manifest_path'], '--review', str(path),
            '--case', 'synthetic', '--reviewer', 'reviewer', '--store', str(root)]
    ledger = AppendOnlyJsonlLedger(root / 'ledger.jsonl')
    before = ledger.path.read_bytes()
    if state == 'UNREVIEWED':
        with pytest.raises(ValueError, match='landmark review'):
            main(args)
        assert ledger.path.read_bytes() == before
        return
    assert main(args) == 0
    capsys.readouterr()
    context = _latest_context(ledger, 'synthetic')
    measurement = context['imaging_reviews'][0]['measurements'][0]
    assert measurement['metadata']['llm_provenance']['review_state'] == state
    assert measurement['metadata']['llm_provenance']['model_points_lps'] == candidate['points_lps']
    from medic.blinding import preview_blind_input
    approval = dict(schema_version='medic-blind-approval/1', case_id='synthetic', reviewer='reviewer',
                    reason='reviewed scope', questions_reviewed=True,
                    imaging_review_ids=[context['imaging_reviews'][0]['review_id']])
    scope, _ = preview_blind_input('synthetic', context, {}, approval)
    shown = scope['visible_context']['imaging_reviews'][0]['measurements'][0]
    assert shown['points_lps'] == points and 'llm_provenance' not in shown['metadata']
    assert main(['dicom', 'withdraw-review', '--review-id', context['imaging_reviews'][0]['review_id'],
                 '--case', 'synthetic', '--reviewer', 'reviewer', '--reason', 'test withdrawal',
                 '--store', str(root)]) == 0
    with pytest.raises(KeyError):
        _latest_context(ledger, 'synthetic')


def test_landmark_cli_has_explicit_consent_and_prepares_slicer_session(prepared, monkeypatch, capsys):
    from medic.codex_gateway import CodexGateway
    root, bundle = prepared
    fake = FakeCodex()
    monkeypatch.setattr(CodexGateway, 'generate_raw', lambda self, **kwargs: fake.generate_raw(**kwargs))
    args = ['dicom', 'analyze-landmarks', '--input', bundle['path'], '--input-sha256', bundle['input_sha256'],
            '--reviewer', 'reviewer', '--codex-calls', '1', '--store', str(root)]
    with pytest.raises(PermissionError, match='transmission'):
        main(args)
    assert not fake.calls
    for _ in range(2):
        assert main([*args, '--approve-transmission']) == 0
        result = json.loads(capsys.readouterr().out)
    assert len(fake.calls) == 1
    assert main(['dicom', 'launch-landmarks', '--candidate', result['path'], '--store', str(root)]) == 0
    session = json.loads(capsys.readouterr().out)
    assert session['launched'] is False
    snapshot = json.loads(Path(session['session']).read_bytes())
    assert Path(snapshot['python']).is_file() and snapshot['candidate'] == result['path']
