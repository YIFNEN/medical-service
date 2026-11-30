"""Recover a candidate from the local medic-ct-landmarks/1 pilot."""
import json
import re
from math import isclose

from .image_pilot import _inside, _select
from .landmarks import LandmarkReply, _load_packet, _map_point, map_points
from .ledger import AppendOnlyJsonlLedger, _atomic_write, canonical_json_bytes, deterministic_id, sha256_digest


RECOVERED_VERSION = 'medic-landmark-legacy-result/1'
RECOVERED_CATEGORY = 'imaging/landmarks/recovered'
UNREVIEWED = 'UNREVIEWED_LLM_CANDIDATE'
LEGACY_MODEL = 'gpt-6.1-sol'
STAGE = 'IMAGE_LANDMARK_CANDIDATE'

# The request key includes the schema the old provider received. Keep it independent
# of schema generation for new requests and of Pydantic upgrades.
LEGACY_REPLY_SCHEMA = {
    '$defs': {'PixelLocation': {
        'additionalProperties': False,
        'properties': {
            'x': {'maximum': 1, 'minimum': 0, 'title': 'X', 'type': 'number'},
            'y': {'maximum': 1, 'minimum': 0, 'title': 'Y', 'type': 'number'},
        },
        'required': ['x', 'y'], 'title': 'PixelLocation', 'type': 'object',
    }},
    'additionalProperties': False,
    'properties': {
        'status': {'enum': ['CANDIDATE', 'ABSTAIN'], 'title': 'Status', 'type': 'string'},
        'image_id': {'anyOf': [{'enum': ['CT-S1', 'CT-S2', 'CT-S3'], 'type': 'string'}, {'type': 'null'}],
                     'title': 'Image Id'},
        'anterior': {'anyOf': [{'$ref': '#/$defs/PixelLocation'}, {'type': 'null'}]},
        'posterior': {'anyOf': [{'$ref': '#/$defs/PixelLocation'}, {'type': 'null'}]},
        'reason': {'maxLength': 600, 'minLength': 1, 'title': 'Reason', 'type': 'string'},
    },
    'required': ['status', 'image_id', 'anterior', 'posterior', 'reason'],
    'title': 'LandmarkReply', 'type': 'object',
}


def _legacy_json(raw):
    value = json.loads(raw)
    if not isinstance(value, dict) or canonical_json_bytes(value) != raw:
        raise ValueError('noncanonical legacy landmark JSON')
    return value


def _verify_call(raw, scope, approved_hash, reply):
    call_key = deterministic_id('provider-call-v1', dict(
        backend='codex', scope={'bundle_sha256': approved_hash}, provider='openai', model=LEGACY_MODEL,
        stage=STAGE, prompt=scope['prompt'], schema=LEGACY_REPLY_SCHEMA, max_output_tokens=700,
        images=[image['sha256'] for image in scope['images']]))
    records = [_legacy_json(line) for line in raw.splitlines()]
    if len(records) != 3:
        raise ValueError('legacy landmark ledger must contain exactly one approved and completed attempt')
    _, reservation, completed = records
    attempt = reservation.get('natural_key')
    if not isinstance(attempt, str) or not re.fullmatch(re.escape(call_key) + r':[a-f0-9]{32}', attempt):
        raise ValueError('legacy landmark attempt does not match the approved request')
    payload = completed.get('payload', {})
    metadata = payload.get('metadata', {}) if isinstance(payload, dict) else {}
    if (not isinstance(metadata, dict)
            or set(metadata) != {'provider', 'model', 'backend', 'response_id', 'input_tokens', 'output_tokens'}
            or (metadata['provider'], metadata['model'], metadata['backend']) != ('openai', LEGACY_MODEL, 'codex')):
        raise ValueError('legacy landmark response provider does not match the approval')
    record = AppendOnlyJsonlLedger._prepare_record
    expected = [record('CODEX_LIMIT_APPROVED', approved_hash, {'limit': 1, 'model': LEGACY_MODEL}),
                record('CODEX_ATTEMPT_RESERVED', attempt, {'approval_id': approved_hash}),
                record('PROVIDER_CALL_COMPLETED', call_key, dict(stage=STAGE, metadata=metadata, value=reply))]
    if b''.join(canonical_json_bytes(row) + b'\n' for row in expected) != raw:
        raise ValueError('legacy landmark approval, reservation or completed reply does not match')
    return completed['record_id']


def _legacy_geometry(packet, reply, geometry):
    mapped = map_points(packet, reply)
    image, = (i for i in packet['images'] if i['image_id'] == reply.image_id)
    positions = [_map_point(image, point)[1] for point in (reply.anterior, reply.posterior)]
    col = image['column_axis']
    if positions[0][col] >= positions[1][col] or not isinstance(geometry, dict):
        raise ValueError('invalid legacy landmark coordinates')
    for index, name in enumerate(('anterior', 'posterior')):
        old = geometry.get(name)
        if (not isinstance(old, dict) or old.get('ijk') != positions[index]
                or old.get('pixel') != mapped['pixels'][index]
                or not _same_coordinates(old.get('lps'), mapped['points_lps'][index])):
            raise ValueError('legacy landmark coordinates differ from the CT mapping')
    distance = geometry.get('distance_mm')
    if not _same_coordinates([distance], [mapped['distance_mm']]):
        raise ValueError('legacy landmark distance differs from the CT mapping')
    return mapped


def _same_coordinates(stored, expected):
    return (isinstance(stored, list) and len(stored) == len(expected)
            and all(type(a) in (int, float) and isclose(a, b, rel_tol=0, abs_tol=1e-9)
                    for a, b in zip(stored, expected)))


def _derive(root, legacy_dir, approved_hash, input_path):
    legacy_dir, input_path = _inside(root, legacy_dir), _inside(root, input_path)
    evidence = {name: _inside(root, legacy_dir / name).read_bytes()
                for name in ('review/scope.json', 'source.json', 'candidate.json', 'ledger.jsonl')}
    evidence_hashes = {name: sha256_digest(raw) for name, raw in evidence.items()}
    if evidence_hashes['review/scope.json'] != approved_hash:
        raise ValueError('legacy landmark scope does not match the approved hash')
    scope = _legacy_json(evidence['review/scope.json'])
    source = _legacy_json(evidence['source.json'])
    candidate = _legacy_json(evidence['candidate.json'])
    packet, mapping_hash, rendered = _load_packet(root, input_path)
    manifest_raw = _inside(root, packet['manifest_path']).read_bytes()
    manifest_hash = sha256_digest(manifest_raw)
    series, _ = _select(json.loads(manifest_raw), packet['series_uid'], {'CT'})
    images, locators = [], {}
    for image in packet['images']:
        alias = 'CT-' + image['image_id']
        images.append(dict(image_id=alias, view='CORONAL' if alias == 'CT-C1' else 'SAGITTAL',
                           **{key: image[key] for key in ('width', 'height', 'sha256')}))
        locators[alias] = {key: image[key] for key in ('fixed_axis', 'fixed_index', 'row_axis', 'column_axis', 'flip_rows')}
        locators[alias]['native_rows'], locators[alias]['native_columns'] = image['native_shape']
        if not image['flip_rows'] or image['flip_columns']:
            raise ValueError('legacy CT preview orientation differs from the registered mapping')
    expected_scope = dict(version='medic-ct-landmarks/1', provider='openai', backend='codex',
                          model=LEGACY_MODEL, attempts=1, prompt=scope.get('prompt'), images=images)
    if (not isinstance(scope.get('prompt'), str) or not scope['prompt'].strip()
            or canonical_json_bytes(expected_scope) != evidence['review/scope.json']):
        raise ValueError('legacy landmark request or image mapping differs from the supported scope')
    expected_source = dict(locators=locators, scope_sha256=approved_hash, manifest_sha256=manifest_hash,
                           series_uid=packet['series_uid'], study_uid=series['study_uid'],
                           source_hashes=series['original_hashes'])
    if (any(canonical_json_bytes(source.get(key)) != canonical_json_bytes(value)
            for key, value in expected_source.items()) or not isinstance(source.get('manifest_path'), str)
            or _inside(root, source['manifest_path']) != _inside(root, packet['manifest_path'])):
        raise ValueError('legacy landmark case source or image locators do not match')
    for image in images:
        digest = image['sha256']
        pixel_path = _inside(root, legacy_dir / 'pilot-pixels' / (digest.removeprefix('sha256:') + '.png'))
        if pixel_path.read_bytes() != rendered[digest]:
            raise ValueError('legacy landmark PNG differs from the approved CT image')
    old_reply = candidate.get('result')
    if (candidate.get('status') != 'CANDIDATE' or candidate.get('review_status') != UNREVIEWED
            or candidate.get('scope_sha256') != approved_hash or candidate.get('source_manifest_sha256') != manifest_hash
            or type(candidate.get('attempts_reserved')) is not int or candidate['attempts_reserved'] != 1
            or not isinstance(old_reply, dict) or old_reply.get('status') != 'CANDIDATE'
            or old_reply.get('image_id') not in ('CT-S1', 'CT-S2', 'CT-S3')):
        raise ValueError('legacy landmark candidate state or source provenance mismatch')
    call_record = _verify_call(evidence['ledger.jsonl'], scope, approved_hash, old_reply)
    reply = LandmarkReply.model_validate(dict(old_reply, image_id=old_reply['image_id'].removeprefix('CT-')))
    mapped = _legacy_geometry(packet, reply, candidate.get('local_geometry'))
    return dict(version=RECOVERED_VERSION, legacy_dir=str(legacy_dir), input_sha256=approved_hash,
                local_mapping_path=str(input_path), local_mapping_sha256=mapping_hash,
                evidence_sha256=evidence_hashes, completion_record_id=call_record,
                case_id=packet['case_id'], manifest_path=packet['manifest_path'], series_uid=packet['series_uid'],
                model=LEGACY_MODEL, review_status=UNREVIEWED, reply=reply.model_dump(mode='json'), geometry=mapped)


def recover(root, legacy_dir, approved_hash, input_path):
    result = _derive(root, legacy_dir, approved_hash, input_path)
    raw = canonical_json_bytes(result)
    digest = sha256_digest(raw).removeprefix('sha256:')
    path = _inside(root, root / RECOVERED_CATEGORY / (digest + '.json'))
    if not path.exists():
        _atomic_write(path, raw)
    if path.read_bytes() != raw:
        raise ValueError('stored legacy landmark recovery content mismatch')
    return dict(path=str(path), status=UNREVIEWED, external_calls=0, input_sha256=approved_hash)


def load_recovered(root, path, result, digest):
    expected_path = root / RECOVERED_CATEGORY / (digest.removeprefix('sha256:') + '.json')
    if path != expected_path or path.read_bytes() != canonical_json_bytes(result):
        raise ValueError('unregistered legacy landmark recovery')
    rebuilt = _derive(root, result['legacy_dir'], result['input_sha256'], result['local_mapping_path'])
    if canonical_json_bytes(rebuilt) != canonical_json_bytes(result):
        raise ValueError('legacy landmark recovery evidence changed')
    return dict(case_id=result['case_id'], input_sha256=result['input_sha256'],
                manifest_path=result['manifest_path'], series_uid=result['series_uid'], model=LEGACY_MODEL,
                candidate_sha256=digest, reply=result['reply'], **result['geometry'])
