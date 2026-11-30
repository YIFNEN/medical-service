import copy
import json
from math import dist
from pathlib import Path

import numpy as np
import pytest

from medic.cli import main
from medic.landmark_recovery import LEGACY_REPLY_SCHEMA
from medic.landmarks import LandmarkReply, map_points
from medic.ledger import AppendOnlyJsonlLedger, canonical_json_bytes, deterministic_id, sha256_digest
from medic.slicer_review import review_template
from scripts.slicer_landmarks import reviewed_metadata
from tests.test_landmarks import candidate, prepared, source


def write_json(path, value):
    path.write_bytes(canonical_json_bytes(value))


@pytest.fixture
def legacy(prepared):
    root, bundle = prepared
    packet = json.loads(Path(bundle['path']).read_bytes())
    manifest_path = Path(packet['manifest_path'])
    series, = json.loads(manifest_path.read_bytes())['series']
    directory = root / 'legacy'
    (directory / 'review').mkdir(parents=True)
    (directory / 'pilot-pixels').mkdir()
    images, locators = [], {}
    for image in packet['images']:
        alias = 'CT-' + image['image_id']
        images.append(dict(image_id=alias, view='CORONAL' if alias == 'CT-C1' else 'SAGITTAL',
                           **{k: image[k] for k in ('sha256', 'width', 'height')}))
        locators[alias] = {k: image[k] for k in ('fixed_axis', 'fixed_index', 'row_axis', 'column_axis', 'flip_rows')}
        locators[alias].update(dict(zip(('native_rows', 'native_columns'), image['native_shape'])))
        name = image['sha256'].removeprefix('sha256:') + '.png'
        (directory / 'pilot-pixels' / name).write_bytes((root / 'imaging' / 'landmarks' / 'pixels' / name).read_bytes())
    scope = dict(version='medic-ct-landmarks/1', provider='openai', backend='codex', model='gpt-6.1-sol',
                 attempts=1, prompt='Original synthetic request with legacy image labels.', images=images)
    scope_file = directory / 'review' / 'scope.json'
    write_json(scope_file, scope)
    digest = sha256_digest(scope_file.read_bytes())
    manifest_hash = sha256_digest(manifest_path.read_bytes())
    write_json(directory / 'source.json', dict(
        locators=locators, manifest_path=str(manifest_path), manifest_sha256=manifest_hash,
        scope_sha256=digest, selection='Synthetic source selection', series_uid=packet['series_uid'],
        study_uid=series['study_uid'], source_hashes=series['original_hashes']))
    reply = candidate()
    mapped = map_points(packet, LandmarkReply.model_validate(reply))
    affine = np.asarray(packet['geometry']['affine_lps'])
    points = [dict(pixel=pixel, lps=lps, ijk=np.rint(np.linalg.solve(
        affine[:3, :3], lps - affine[:3, 3])).astype(int).tolist())
        for pixel, lps in zip(mapped['pixels'], mapped['points_lps'], strict=True)]
    raw_reply = dict(reply, image_id='CT-' + reply['image_id'])
    write_json(directory / 'candidate.json', dict(
        status='CANDIDATE', review_status='UNREVIEWED_LLM_CANDIDATE',
        scope_sha256=digest, source_manifest_sha256=manifest_hash, result=raw_reply, attempts_reserved=1,
        local_geometry=dict(anterior=points[0], posterior=points[1], distance_mm=mapped['distance_mm'])))
    key = deterministic_id('provider-call-v1', dict(
        backend='codex', scope={'bundle_sha256': digest}, provider='openai', model=scope['model'],
        stage='IMAGE_LANDMARK_CANDIDATE', prompt=scope['prompt'], schema=LEGACY_REPLY_SCHEMA, max_output_tokens=700,
        images=[item['sha256'] for item in images]))
    ledger = AppendOnlyJsonlLedger(directory / 'ledger.jsonl')
    ledger.append_batch_once((
        ('CODEX_LIMIT_APPROVED', digest, dict(limit=1, model=scope['model'])),
        ('CODEX_ATTEMPT_RESERVED', key + ':' + 'a' * 32, dict(approval_id=digest)),
        ('PROVIDER_CALL_COMPLETED', key, dict(stage='IMAGE_LANDMARK_CANDIDATE', value=raw_reply,
            metadata=dict(provider='openai', model=scope['model'], backend='codex',
                          response_id='synthetic-legacy-response', input_tokens=None, output_tokens=None))),
    ))
    return root, bundle, directory, digest, mapped


def test_legacy_reply_schema_matches_recorded_v1_schema_hash():
    assert sha256_digest(canonical_json_bytes(LEGACY_REPLY_SCHEMA)) == (
        'sha256:323fb22bda243620808ebed334252ae96558177d342cc8f9201dc1e6af5aa3b7')


def recover_args(legacy, **overrides):
    root, bundle, directory, digest, _ = legacy
    values = {'legacy-dir': directory, 'legacy-scope-sha256': digest, 'input': bundle['path'], 'store': root}
    return ['dicom', 'recover-landmarks', *(part for key, value in (values | overrides).items()
                                           for part in ('--' + key, str(value)))]


def test_recovers_existing_bytes_for_inspect_and_slicer_without_model_or_new_approval(legacy, capsys, monkeypatch):
    from medic import providers

    def unexpected_provider(*args, **kwargs):
        pytest.fail('local recovery must not initialize a live gateway')

    monkeypatch.setattr(providers, 'build_live_gateways', unexpected_provider)
    root, bundle, directory, digest, mapped = legacy
    paths = [p for p in directory.rglob('*') if p.is_file()] + [root / 'ledger.jsonl']
    before = {p: p.read_bytes() for p in paths}
    with pytest.raises(ValueError, match='artifact hash'):
        main(['dicom', 'inspect-landmarks', '--candidate', str(directory / 'candidate.json'), '--store', str(root)])
    args = recover_args(legacy)
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['status'] == 'UNREVIEWED_LLM_CANDIDATE' and result['external_calls'] == 0
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == result
    assert bundle['input_sha256'] != digest
    cli_args = ['--candidate', result['path'], '--store', str(root)]
    assert main(['dicom', 'inspect-landmarks', *cli_args]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected['input_sha256'] == digest
    assert all(inspected[key] == value for key, value in mapped.items())
    assert main(['dicom', 'launch-landmarks', *cli_args]) == 0
    session = json.loads(capsys.readouterr().out)
    assert json.loads(Path(session['session']).read_bytes())['candidate'] == result['path']
    assert all(path.read_bytes() == content for path, content in before.items())
    assert not (root / 'imaging' / 'landmarks' / 'runs').exists()


@pytest.mark.parametrize('tamper', ['scope', 'reservation', 'response', 'pixels', 'source', 'locator', 'coordinates'])
def test_recovery_rejects_changed_evidence(legacy, tamper):
    root, _, directory, _, _ = legacy
    if tamper == 'scope':
        args = recover_args(legacy, **{'legacy-scope-sha256': 'sha256:' + '0' * 64})
    else:
        args = recover_args(legacy)
    if tamper in ('reservation', 'response'):
        path = directory / 'ledger.jsonl'
        events = [json.loads(line) for line in path.read_bytes().splitlines()]
        if tamper == 'reservation':
            del events[1]
        else:
            events[2]['payload']['value']['reason'] += ' tampered'
        path.write_bytes(b''.join(canonical_json_bytes(event) + b'\n' for event in events))
    elif tamper == 'pixels':
        path = next((directory / 'pilot-pixels').glob('*.png'))
        path.write_bytes(path.read_bytes() + b'tampered')
    elif tamper in ('source', 'locator'):
        path = directory / 'source.json'
        value = json.loads(path.read_bytes())
        if tamper == 'source':
            value['source_hashes'] = []
        else:
            value['locators']['CT-S1']['fixed_index'] += 1
        write_json(path, value)
    elif tamper == 'coordinates':
        path = directory / 'candidate.json'
        value = json.loads(path.read_bytes())
        value['local_geometry']['anterior']['ijk'][0] += 1
        write_json(path, value)
    with pytest.raises(ValueError, match='legacy|PNG|source'):
        main(args)
    assert not list((root / 'imaging' / 'landmarks' / 'recovered').glob('*.json'))


def test_only_active_reviewed_recovered_measurement_is_visible_to_m6(legacy, capsys):
    root, _, _, digest, _ = legacy
    assert main(recover_args(legacy)) == 0
    recovered = json.loads(capsys.readouterr().out)
    assert main(['dicom', 'inspect-landmarks', '--candidate', recovered['path'], '--store', str(root)]) == 0
    proposal = json.loads(capsys.readouterr().out)
    ledger = AppendOnlyJsonlLedger(root / 'ledger.jsonl')
    ledger.append_once('HIGH_IMPACT_FACTS_CONFIRMED', 'synthetic-source',
                       {'case_id': 'synthetic', 'context': {'confirmed_facts': []}})
    approval_path = root / 'blind-approval.json'
    review_path = root / 'markup-export.json'
    manifest = json.loads(Path(proposal['manifest_path']).read_bytes())
    export = review_template(manifest, proposal['series_uid'])
    common = ['--store', str(root)]
    preview_args = ['deliberate', 'synthetic', '--mode', 'clinician-blind', '--preview-blind',
                    '--blind-review', str(approval_path), *common]
    import_args = ['dicom', 'import-review', '--manifest', proposal['manifest_path'],
                   '--review', str(review_path), '--case', 'synthetic', '--reviewer', 'reviewer', *common]

    def approve_selection(*review_ids):
        write_json(approval_path, dict(schema_version='medic-blind-approval/1', case_id='synthetic',
            reviewer='reviewer', reason='synthetic visibility review', questions_reviewed=True,
            include_case_questions=False, imaging_review_ids=review_ids))

    def write_markup(points, review_state=None):
        metadata = reviewed_metadata(proposal, recovered['path'], points, reviewer='reviewer',
            landmarks=['first visible endpoint', 'second visible endpoint'],
            plane_definition='selected synthetic sagittal slice', confirmed=True)
        if review_state:
            metadata['llm_provenance']['review_state'] = review_state
        export['markups'] = [dict(kind='line', coordinate_system='LPS', points=points,
                                 metadata=metadata, measurement_id='reviewed-landmarks')]
        write_json(review_path, export)

    def preview():
        assert main(preview_args) == 0
        summary = json.loads(capsys.readouterr().out)
        assert summary['network_calls_made'] == 0
        document = json.loads(Path(summary['path']).read_bytes())
        return summary, document['visible_context']['imaging_reviews']

    approve_selection()
    assert preview()[1] == []
    approve_selection(proposal['candidate_sha256'])
    with pytest.raises(ValueError, match='active reviewed imaging'):
        main(preview_args)
    points = proposal['points_lps']
    write_markup(points, 'UNREVIEWED')
    before = ledger.path.read_bytes()
    with pytest.raises(ValueError, match='matching landmark review'):
        main(import_args)
    assert ledger.path.read_bytes() == before

    write_markup(points)
    assert main(import_args) == 0
    accepted_id = json.loads(capsys.readouterr().out)['review_id']
    approve_selection(accepted_id)
    summary, [review] = preview()
    assert summary['measurement_count'] == 1
    assert review['measurements'][0]['points_lps'] == points

    corrected = copy.deepcopy(points)
    corrected[1][1] += .1
    write_markup(corrected)
    assert main([*import_args, '--replaces-review-id', accepted_id,
                 '--amendment-reason', 'Synthetic second point correction']) == 0
    corrected_id = json.loads(capsys.readouterr().out)['review_id']
    with pytest.raises(ValueError, match='active reviewed imaging'):
        main(preview_args)
    approve_selection(corrected_id)
    summary, [review] = preview()
    measurement, = review['measurements']
    assert summary['measurement_count'] == 1 and review['review_id'] == corrected_id
    assert measurement['points_lps'] == corrected
    assert measurement['value'] == pytest.approx(dist(*corrected))
    assert 'llm_provenance' not in measurement['metadata']
    imports = [record['payload'] for record in ledger.records() if record['kind'] == 'IMAGING_REVIEW_IMPORTED']
    assert imports[-1]['replaces_review_id'] == accepted_id
    for record, expected_state in zip(imports, ['ACCEPTED', 'CORRECTED'], strict=True):
        provenance = record['review']['measurements'][0]['metadata']['llm_provenance']
        assert provenance['review_state'] == expected_state
        assert provenance['input_sha256'] == digest
        assert provenance['model_points_lps'] == points

    assert main(['dicom', 'withdraw-review', '--review-id', corrected_id, '--case', 'synthetic',
                 '--reviewer', 'reviewer', '--reason', 'Synthetic withdrawal', *common]) == 0
    capsys.readouterr()
    with pytest.raises(ValueError, match='active reviewed imaging'):
        main(preview_args)
    approve_selection()
    summary, visible_reviews = preview()
    assert summary['measurement_count'] == 0 and visible_reviews == []
    assert not (root / 'runs').exists()


def test_recovered_candidate_reverifies_legacy_ledger_on_slicer_inspection(legacy, capsys):
    root, _, directory, _, _ = legacy
    assert main(recover_args(legacy)) == 0
    recovered = json.loads(capsys.readouterr().out)
    path = directory / 'ledger.jsonl'
    events = [json.loads(line) for line in path.read_bytes().splitlines()]
    events[-1]['payload']['metadata']['output_tokens'] = 123
    path.write_bytes(b''.join(canonical_json_bytes(event) + b'\n' for event in events))
    with pytest.raises(ValueError, match='legacy landmark recovery evidence changed'):
        main(['dicom', 'inspect-landmarks', '--candidate', recovered['path'], '--store', str(root)])
