"""Synthetic-only tests for the reviewed, one-attempt landmark boundary."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from medic.config import ModelRegistry
from medic.extended_cli import save_json
from medic.imaging import inspect_inventory
from medic.imaging_history import bind_series
from medic.inventory import scan
from medic.ledger import AppendOnlyJsonlLedger, canonical_json_bytes, sha256_digest
from medic.providers import ApprovedGateway, RawProviderResponse
from medic.slicer_review import import_review, review_template
from tests.test_imaging import dicom


@pytest.fixture
def source(tmp_path):
    root = tmp_path / '.medic'
    directory = tmp_path / 'source'
    directory.mkdir()
    first = None
    for index in range(5):
        # More than 350 HU, distinct slices and columns, no identifying pixels.
        pixels = np.arange(20, dtype=np.uint16).reshape(4, 5) + 700 + index * 30
        ds = dicom(directory / str(index),
                   study=first.StudyInstanceUID if first else None,
                   series=first.SeriesInstanceUID if first else None,
                   z=index * 4, RescaleSlope=1, RescaleIntercept=0,
                   PixelData=pixels.tobytes(), PatientID='NEVER_SEND_PATIENT_ID')
        if first is None:
            first = ds
    manifest = inspect_inventory(scan(directory), root / 'imaging' / 'originals')
    path = save_json(root, 'imaging/manifests', manifest)
    return root, path, manifest, str(first.SeriesInstanceUID)


def bind(source, case='synthetic'):
    root, _, manifest, series_uid = source
    reviewed = import_review(review_template(manifest, series_uid), manifest)
    bind_series(AppendOnlyJsonlLedger(root / 'ledger.jsonl'), case, reviewed,
                reviewer='source reviewer', reason='Synthetic matching source reviewed',
                manifest_hash=sha256_digest(canonical_json_bytes(manifest)))


@pytest.fixture
def prepared(source):
    from medic.landmarks import prepare
    bind(source)
    root, path, _, series_uid = source
    return root, prepare(root, path, 'synthetic', series_uid)


def candidate(**updates):
    return {'status': 'CANDIDATE', 'image_id': 'S2',
            'anterior': {'x': .2, 'y': .5},
            'posterior': {'x': .7, 'y': .5},
            'reason': 'Synthetic visible opposing landmarks', **updates}


class FakeCodex:
    backend = 'codex'
    provider = 'openai'
    model = 'gpt-6.1-sol'

    def __init__(self, reply=None, failure=None):
        self.reply = candidate() if reply is None else reply
        self.failure = failure
        self.calls = []

    def generate_raw(self, *, stage, prompt, json_schema, image_paths, **kwargs):
        self.calls.append({'stage': stage, 'prompt': prompt, 'schema': json_schema,
                           'pixels': [Path(p).read_bytes() for p in image_paths]})
        if self.failure:
            raise self.failure
        return RawProviderResponse(self.reply, 'synthetic-response')


def analyze(prepared, fake, **updates):
    from medic.landmarks import analyze as run
    root, bundle = prepared
    return run(root, bundle['path'], updates.get('approved_hash', bundle['input_sha256']),
               updates.get('reviewer', 'pixel reviewer'), ModelRegistry.for_cli(), ApprovedGateway(fake))


def test_prepare_requires_registered_manifest_and_same_case_binding(source):
    from medic.landmarks import prepare
    root, path, manifest, series_uid = source
    with pytest.raises(ValueError, match='bind|review'):
        prepare(root, path, 'synthetic', series_uid)
    bind(source)
    with pytest.raises(ValueError, match='bind|case'):
        prepare(root, path, 'different-case', series_uid)
    changed = copy.deepcopy(manifest)
    changed['series'][0]['weight_bearing'] = 'YES'
    path.write_text(json.dumps(changed), encoding='utf-8')
    with pytest.raises(ValueError, match='manifest|hash|registered'):
        prepare(root, path, 'synthetic', series_uid)


def test_prepare_is_deterministic_and_review_covers_prompt_model_and_four_images(prepared):
    from medic.landmarks import prepare
    root, result = prepared
    packet = json.loads(Path(result['path']).read_bytes())
    assert result['input_sha256'] == sha256_digest(canonical_json_bytes(packet))
    assert packet['case_id'] == 'synthetic'
    assert packet['model'] and packet['prompt']
    assert [item['image_id'] for item in packet['images']] == ['S1', 'S2', 'S3', 'C1']
    assert packet['geometry']['affine_lps']
    for item in packet['images']:
        paths = list(root.rglob(item['sha256'].removeprefix('sha256:') + '.png'))
        assert len(paths) == 1
        assert sha256_digest(paths[0].read_bytes()) == item['sha256']
        with Image.open(paths[0]) as image:
            assert image.size == (item['width'], item['height'])
    preview = Path(result['preview_path']).read_text(encoding='utf-8')
    for text in ('S1', 'S2', 'S3', 'C1', result['input_sha256'], packet['model']):
        assert text in preview
    assert prepare(root, packet['manifest_path'], 'synthetic', packet['series_uid']) == result


def test_one_blind_call_is_sealed_cached_and_loadable_as_local_points(prepared):
    from medic.landmarks import load_candidate
    root, bundle = prepared
    fake = FakeCodex()
    result = analyze(prepared, fake)
    assert result['status'] == 'CANDIDATE'
    assert analyze(prepared, fake) == result
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert len(call['pixels']) == 4
    assert all(raw.startswith(b'\x89PNG\r\n\x1a\n') for raw in call['pixels'])
    assert 'NEVER_SEND_PATIENT_ID' not in call['prompt']
    packet = json.loads(Path(bundle['path']).read_bytes())
    assert packet['series_uid'] not in call['prompt']
    assert str(root) not in call['prompt']
    assert 'anterior' in json.dumps(call['schema'])
    loaded = load_candidate(root, result['path'])
    assert loaded['case_id'] == 'synthetic'
    assert len(loaded['points_lps']) == 2
    assert loaded['distance_mm'] > 0
    assert np.linalg.norm(np.subtract(*loaded['points_lps'])) == pytest.approx(loaded['distance_mm'])


@pytest.mark.parametrize('updates', [{'reviewer': ''}, {'reviewer': '   '},
                                     {'approved_hash': ''},
                                     {'approved_hash': 'sha256:' + '0' * 64}])
def test_review_identity_and_exact_hash_fail_before_any_provider_attempt(prepared, updates):
    fake = FakeCodex()
    with pytest.raises((ValueError, PermissionError)):
        analyze(prepared, fake, **updates)
    assert fake.calls == []
    assert analyze(prepared, fake)['status'] == 'CANDIDATE'
    assert len(fake.calls) == 1


def test_changed_pixel_bytes_fail_before_call(prepared):
    root, bundle = prepared
    packet = json.loads(Path(bundle['path']).read_bytes())
    pixel = next(root.rglob(packet['images'][0]['sha256'].removeprefix('sha256:') + '.png'))
    pixel.write_bytes(pixel.read_bytes() + b'tampered')
    fake = FakeCodex()
    with pytest.raises(ValueError, match='pixel|hash|changed'):
        analyze(prepared, fake)
    assert fake.calls == []


def test_failed_provider_consumes_the_only_attempt_even_with_new_reviewer(prepared):
    fake = FakeCodex(failure=RuntimeError('synthetic lost response'))
    with pytest.raises(RuntimeError, match='lost response'):
        analyze(prepared, fake)
    with pytest.raises((RuntimeError, ValueError), match='attempt|limit|already|consum|conflict'):
        analyze(prepared, fake, reviewer='another reviewer')
    assert len(fake.calls) == 1


def test_abstention_is_cached_and_cannot_be_loaded_as_candidate(prepared):
    from medic.landmarks import load_candidate
    fake = FakeCodex({'status': 'ABSTAIN', 'image_id': None, 'anterior': None,
                      'posterior': None, 'reason': 'Insufficient visible anatomy'})
    result = analyze(prepared, fake)
    assert result['status'] == 'ABSTAIN'
    assert analyze(prepared, fake) == result
    assert len(fake.calls) == 1
    with pytest.raises(ValueError, match='candidate|CANDIDATE|abstain|ABSTAIN'):
        load_candidate(prepared[0], result['path'])


@pytest.mark.parametrize('reply', [
    candidate(image_id='C1'), candidate(image_id='unknown'),
    candidate(anterior={'x': -.1, 'y': .5}),
    candidate(posterior={'x': 1.1, 'y': .5}),
    candidate(posterior={'x': .2, 'y': .5}),
    candidate(posterior={'x': .21, 'y': .5}),
    candidate(status='ABSTAIN'),
])
def test_invalid_model_output_cannot_trigger_a_second_attempt(prepared, reply):
    fake = FakeCodex(reply)
    with pytest.raises(ValueError):
        analyze(prepared, fake)
    with pytest.raises((RuntimeError, ValueError), match='attempt|limit|already|consum'):
        analyze(prepared, fake)
    assert len(fake.calls) == 1


@pytest.mark.parametrize('flip_rows,flip_columns', [(False, False), (True, True)])
def test_display_coordinates_map_through_flips_and_affine_in_millimeters(flip_rows, flip_columns):
    from medic.landmarks import LandmarkReply, map_points
    packet = {'series_uid': 'synthetic-series', 'geometry': {'shape': [8, 5, 4], 'affine_lps': [
        [3, 0, 0, 10], [0, 2, 0, 20], [0, 0, 4, 30], [0, 0, 0, 1]]},
        'images': [{'image_id': 'S2', 'width': 5, 'height': 4,
                    'fixed_axis': 0, 'fixed_index': 2, 'row_axis': 2, 'column_axis': 1,
                    'flip_rows': flip_rows, 'flip_columns': flip_columns,
                    'native_shape': [4, 5]}]}
    reply = LandmarkReply.model_validate(candidate(anterior={'x': 0, 'y': 0},
                                                   posterior={'x': 1, 'y': 1}))
    mapped = map_points(packet, reply)
    expected = [[16, 20, 30], [16, 28, 42]]
    if flip_rows and flip_columns:
        expected.reverse()
    assert np.allclose(mapped['points_lps'], expected)
    assert mapped['distance_mm'] == pytest.approx(208 ** .5)
