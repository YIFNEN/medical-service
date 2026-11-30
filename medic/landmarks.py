"""Source-bound CT landmark proposals and their local review provenance."""
from html import escape
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import Field, model_validator

from .call_cache import cached_generate
from .config import CostEstimate
from .extended_cli import read_json
from .image_pilot import _decode, _inside, _read_artifact, _render, _save_pilot_json, _select, _store
from .imaging_geometry import measure_series, voxel_to_lps
from .imaging_history import source_binding
from .ledger import AppendOnlyJsonlLedger, canonical_json_bytes, sha256_digest
from .research_contracts import StrictFrozenModel
from .slicer_review import import_review, review_template


MODEL = 'gpt-6.1-sol'
PROMPT = (
    'Research landmark feasibility task. Four CT PNGs are attached in order S1, S2, S3, C1. '
    'S1-S3 are sagittal candidates: anterior is left, posterior right, superior top. '
    'C1 is coronal context: patient right is left, patient left right, superior top. '
    'Choose a sagittal image where the distal tibial articular surface (tibial plafond facing the talus) '
    'and both its anterior and posterior osseous articular endpoints are clearly visible. '
    'Propose those two endpoints in that same image. Use normalized pixel-center coordinates: '
    'x=0 leftmost pixel center, x=1 rightmost; y=0 top pixel center, y=1 bottom. '
    'Return CANDIDATE with image_id and anterior/posterior points, anterior.x < posterior.x, '
    'and a short visibility reason. If the anatomy, central plane or either endpoint is ambiguous, '
    'return ABSTAIN with null image_id, anterior, posterior and explain missing information. '
    'Use only the supplied pixels. Do not infer a diagnosis or calculate physical measurements.'
)


class PixelLocation(StrictFrozenModel):
    x: float = Field(ge=0, le=1, allow_inf_nan=False)
    y: float = Field(ge=0, le=1, allow_inf_nan=False)


class LandmarkReply(StrictFrozenModel):
    status: Literal['CANDIDATE', 'ABSTAIN']
    image_id: Literal['S1', 'S2', 'S3'] | None
    anterior: PixelLocation | None
    posterior: PixelLocation | None
    reason: str = Field(min_length=1, max_length=600)

    @model_validator(mode='after')
    def validate_pair(self):
        values = (self.image_id, self.anterior, self.posterior)
        if not self.reason.strip():
            raise ValueError('visibility reason required')
        if self.status == 'ABSTAIN':
            if any(v is not None for v in values):
                raise ValueError('abstention requires null locations')
        elif any(v is None for v in values) or self.anterior.x >= self.posterior.x:
            raise ValueError('distinct anterior to posterior points required')
        return self


def _packet(root, manifest_path, case_id, series_uid):
    manifest_path = _inside(root, manifest_path)
    manifest = read_json(manifest_path)
    manifest_hash = sha256_digest(canonical_json_bytes(manifest))
    registered = root / 'imaging' / 'manifests' / (manifest_hash.split(':')[1] + '.json')
    if not _inside(root, registered).is_file() or registered.read_bytes() != canonical_json_bytes(manifest):
        raise ValueError('registered inspection manifest required')
    series, instances = _select(manifest, series_uid, {'CT'})
    source_binding(AppendOnlyJsonlLedger(_inside(root, root / 'ledger.jsonl')), case_id, series, manifest_hash)
    import_review(review_template(manifest, series_uid), manifest)
    geometry = series['geometry']
    affine = np.asarray(geometry['affine_lps'])
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    unit = affine[:3, :3] / spacing
    axes = np.argmax(np.abs(unit), axis=0)
    if len(set(axes)) != 3 or not np.allclose(np.max(np.abs(unit), axis=0), 1, atol=1e-6):
        raise ValueError('patient-axis aligned CT required for sagittal landmark previews')
    if np.prod(geometry['shape']) > 128 * 1024 * 1024:
        raise ValueError('landmark volume size limit')
    volume = np.empty(tuple(reversed(geometry['shape'])), dtype=np.float32)
    photometric = set()
    for index, digest in enumerate(series['ordered_hashes']):
        ds = _decode(instances[digest], root)
        slope, intercept = float(getattr(ds, 'RescaleSlope', 1)), float(getattr(ds, 'RescaleIntercept', 0))
        if not np.isfinite([slope, intercept]).all() or slope <= 0:
            raise ValueError('invalid CT intensity transform')
        volume[index] = ds.pixel_array.astype(np.float32) * slope + intercept
        photometric.add(str(ds.PhotometricInterpretation))
    if len(photometric) != 1:
        raise ValueError('inconsistent CT photometric interpretation')
    # Build canonical S,P,L order, retaining the source-axis mapping separately.
    si, pj, li = (int(np.where(axes == a)[0][0]) for a in (2, 1, 0))
    canonical = volume.transpose(2 - si, 2 - pj, 2 - li)
    signs = [unit[a, source_axis] for a, source_axis in ((2, si), (1, pj), (0, li))]
    for axis, sign in enumerate(signs):
        if sign < 0:
            canonical = np.flip(canonical, axis=axis)
    samples = sorted({round((canonical.shape[0] - 1) * f) for f in (.75, .8125, .875, .9375)})
    _, js, xs = np.where(canonical[samples] > 350)
    if len(xs) < 10:
        raise ValueError('insufficient dense pixels for automatic preview selection')
    center_x, center_j = round(float(np.median(xs))), round(float(np.median(js)))
    delta = max(1, round(8 / spacing[li]))
    indices = [max(0, min(canonical.shape[2] - 1, center_x + d)) for d in (-delta, 0, delta)]
    if len(set(indices)) != 3:
        raise ValueError('CT extent too small for three distinct sagittal previews')
    images, rendered = [], {}
    for identifier, fixed_axis, index in [('S1', li, indices[0]), ('S2', li, indices[1]),
                                          ('S3', li, indices[2]), ('C1', pj, center_j)]:
        sagittal = identifier != 'C1'
        col_axis = pj if sagittal else li
        pixels = canonical[:, :, index] if sagittal else canonical[:, index, :]
        nr, nc = pixels.shape
        width, height = nc, max(1, round(nr * spacing[si] / spacing[col_axis]))
        if max(width, height) > 2048:
            raise ValueError('landmark preview size limit')
        raw = _render(pixels[::-1], -300, 1700, photometric == {'MONOCHROME1'})
        stream = io.BytesIO()
        with Image.open(io.BytesIO(raw)) as image:
            image.resize((width, height), Image.Resampling.NEAREST).save(stream, format='PNG')
        png = stream.getvalue()
        digest = sha256_digest(png)
        rendered[digest] = png
        source_sign = unit[0 if sagittal else 1, fixed_axis]
        fixed_index = index if source_sign > 0 else geometry['shape'][fixed_axis] - 1 - index
        images.append(dict(image_id=identifier, sha256=digest, width=width, height=height,
                           fixed_axis=fixed_axis, fixed_index=fixed_index, row_axis=si, column_axis=col_axis,
                           flip_rows=bool(unit[2, si] > 0), flip_columns=bool(unit[1 if sagittal else 0, col_axis] < 0),
                           native_shape=[nr, nc]))
    return dict(version='medic-landmarks/1', case_id=case_id, manifest_path=str(registered),
                series_uid=series_uid, model=MODEL, attempts=1, prompt=PROMPT, geometry=geometry,
                images=images), rendered


def _image_path(root, digest):
    return _inside(root, root / 'imaging' / 'landmarks' / 'pixels' / (digest.split(':')[1] + '.png'))


def prepare(root, manifest_path, case_id, series_uid):
    root = _store(root)
    packet, rendered = _packet(root, manifest_path, case_id, series_uid)
    for digest, raw in rendered.items():
        path = _image_path(root, digest)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.read_bytes() != raw:
            raise ValueError('stored PNG changed')
        if not path.exists():
            path.write_bytes(raw)
    path = _save_pilot_json(root, 'imaging/landmarks/inputs', packet)
    figures = []
    for item in packet['images']:
        src = '../pixels/' + _image_path(root, item['sha256']).name
        direction = 'A → P' if item['image_id'] != 'C1' else 'R → L'
        figures.append(f'<figure><figcaption>{item["image_id"]} · {direction} · S 위 / I 아래</figcaption>'
                       f'<img src="{src}" alt="{item["image_id"]}"></figure>')
    preview = _inside(root, path.with_suffix('.html'))
    digest = sha256_digest(canonical_json_bytes(packet))
    preview.write_text('<!doctype html><meta charset="utf-8"><title>MEDIC landmark preview</title>'
                       '<style>body{font:16px system-ui;max-width:1100px;margin:24px auto}main{display:flex;flex-wrap:wrap}'
                       'figure{width:45%;margin:2%}img{width:100%}pre{white-space:pre-wrap}</style>'
                       f'<h1>기준점 후보 전송 검수</h1><p>OpenAI Codex · {MODEL} · 최대 1회 · PNG 4장</p>'
                       f'<p>승인 해시 {digest}</p><main>'
                       + ''.join(figures) + '</main><pre>' + escape(PROMPT) + '</pre>', encoding='utf-8')
    return dict(path=str(path), input_sha256=sha256_digest(canonical_json_bytes(packet)),
                preview_path=str(preview), status='REVIEW_REQUIRED', external_calls=0)


def _load_packet(root, path, expected=None):
    packet, digest = _read_artifact(_inside(root, path), expected)
    registered = root / 'imaging' / 'landmarks' / 'inputs' / (digest.split(':')[1] + '.json')
    if _inside(root, registered).read_bytes() != canonical_json_bytes(packet):
        raise ValueError('unregistered landmark input')
    reconstructed, rendered = _packet(root, packet['manifest_path'], packet['case_id'], packet['series_uid'])
    if reconstructed != packet:
        raise ValueError('landmark source mapping or request changed')
    for image_hash, raw in rendered.items():
        if _image_path(root, image_hash).read_bytes() != raw:
            raise ValueError('approved PNG changed')
    return packet, digest, rendered


def _map_point(image, location):
    x, y = round(location.x * (image['width'] - 1)), round(location.y * (image['height'] - 1))
    rows, cols = image['native_shape']
    r = (2 * y + 1) * rows // (2 * image['height'])
    c = (2 * x + 1) * cols // (2 * image['width'])
    if image['flip_rows']:
        r = rows - 1 - r
    if image['flip_columns']:
        c = cols - 1 - c
    ijk = [0, 0, 0]
    ijk[image['fixed_axis']], ijk[image['row_axis']], ijk[image['column_axis']] = image['fixed_index'], r, c
    return [x, y], ijk


def map_points(packet, reply):
    if reply.status == 'ABSTAIN':
        return None
    image, = (i for i in packet['images'] if i['image_id'] == reply.image_id)
    samples = [_map_point(image, point) for point in (reply.anterior, reply.posterior)]
    pixels = [pixel for pixel, _ in samples]
    points = [voxel_to_lps(packet['geometry'], ijk) for _, ijk in samples]
    if np.allclose(points[0], points[1], atol=1e-8, rtol=0):
        raise ValueError('candidate points collapse to the same voxel')
    measured = measure_series(dict(measurement_eligible=True, geometry=packet['geometry'],
                                  series_uid=packet['series_uid']), points, kind='line')
    return dict(points_lps=points, pixels=pixels, image_id=reply.image_id, distance_mm=measured['value'])


def analyze(root, path, approved_hash, reviewer, registry, gateway):
    root = _store(root)
    if not reviewer.strip() or not approved_hash:
        raise PermissionError('reviewer and exact transmission approval required')
    packet, digest, rendered = _load_packet(root, path, approved_hash)
    if (gateway.provider, gateway.model, gateway.backend) != ('openai', MODEL, 'codex'):
        raise ValueError('approved OpenAI Codex model required')
    ledger = _candidate_ledger(root, digest)
    estimate = CostEstimate(pricing_as_of=registry.pricing_as_of, lines=(), call_count=1, estimated_usd=None,
                            approved=True, backend='codex', codex_calls=1, approval_id=digest,
                            transmission_approved=True)
    ledger.append_once('LANDMARK_INPUT_APPROVED', digest, dict(input_sha256=digest, reviewer=reviewer))
    with TemporaryDirectory(prefix='pixels-', dir=ledger.path.parent) as directory:
        paths = []
        for item in packet['images']:
            snapshot = Path(directory) / (item['image_id'] + '.png')
            snapshot.write_bytes(rendered[item['sha256']])
            paths.append(snapshot)
        response = cached_generate(ledger, gateway, scope={'version': 'landmarks/1', 'bundle': digest},
            estimate=estimate, stage='IMAGE_LANDMARK_CANDIDATE', prompt=packet['prompt'],
            output_model=LandmarkReply, image_paths=tuple(paths), max_output_tokens=700,
            validate_result=lambda reply: map_points(packet, reply))
    reply = response.value
    result = dict(version='medic-landmark-result/1', input_sha256=digest, case_id=packet['case_id'],
                  input_path=str(Path(path).absolute()), model=MODEL, review_status='UNREVIEWED_LLM_CANDIDATE',
                  reply=reply.model_dump(mode='json'), geometry=map_points(packet, reply))
    result_path = _save_pilot_json(root, 'imaging/landmarks/results', result)
    ledger.append_once('LANDMARK_CANDIDATE_COMPLETED', digest,
                       {'result_sha256': sha256_digest(canonical_json_bytes(result))})
    return dict(path=str(result_path), status=reply.status, input_sha256=digest, external_call_limit=1)


def _candidate_ledger(root, digest):
    return AppendOnlyJsonlLedger(_inside(root, root / 'imaging' / 'landmarks' / 'runs'
                                        / digest.split(':')[1] / 'ledger.jsonl'))


def load_candidate(root, path):
    root = _store(root)
    path = _inside(root, path)
    result, digest = _read_artifact(path)
    from .landmark_recovery import RECOVERED_VERSION, load_recovered
    if result.get('version') == RECOVERED_VERSION:
        return load_recovered(root, path, result, digest)
    packet, input_hash, _ = _load_packet(root, result['input_path'])
    ledger = _candidate_ledger(root, input_hash)
    if (result['input_sha256'] != input_hash or result['case_id'] != packet['case_id']
            or result['model'] != MODEL or result['review_status'] != 'UNREVIEWED_LLM_CANDIDATE'
            or not any(r['kind'] == 'LANDMARK_CANDIDATE_COMPLETED' and r['payload'] == {'result_sha256': digest}
                       for r in ledger.records())):
        raise ValueError('candidate provenance mismatch')
    reply = LandmarkReply.model_validate(result['reply'])
    mapped = map_points(packet, reply)
    if mapped != result['geometry']:
        raise ValueError('candidate coordinates changed')
    if mapped is None:
        raise ValueError('abstained landmark candidate cannot be displayed or accepted')
    return dict(case_id=packet['case_id'], input_sha256=input_hash, manifest_path=packet['manifest_path'],
                series_uid=packet['series_uid'], model=MODEL, candidate_sha256=digest, reply=result['reply'], **mapped)


def validate_review(root, case_id, review, reviewer):
    """Validate explicit review of any model-origin Markups before import."""
    for markup in review['markups']:
        provenance = markup.get('metadata', {}).get('llm_provenance')
        if provenance is None:
            continue
        candidate = load_candidate(root, provenance['candidate_path'])
        points = np.asarray(markup['points'], dtype=float)
        if markup['coordinate_system'] == 'RAS':
            points = points * [-1, -1, 1]
        same = np.array_equal(points, candidate['points_lps'])
        metadata = markup['metadata']
        landmarks = metadata.get('landmarks')
        if (provenance.get('confirmed') is not True or provenance.get('model') != candidate['model']
                or metadata.get('reviewer') != reviewer or not isinstance(landmarks, list) or len(landmarks) != 2
                or any(not isinstance(v, str) or not v.strip() for v in landmarks)
                or not isinstance(metadata.get('plane_definition'), str) or not metadata['plane_definition'].strip()):
            raise ValueError('explicit landmark descriptions, plane and confirmed reviewer required')
        expected_state = 'ACCEPTED' if same else 'CORRECTED'
        if (case_id != candidate['case_id'] or review['series_uid'] != candidate['series_uid']
                or provenance.get('candidate_sha256') != candidate['candidate_sha256']
                or provenance.get('input_sha256') != candidate['input_sha256']
                or provenance.get('review_state') != expected_state or provenance.get('reviewer') != reviewer
                or provenance.get('model_points_lps') != candidate['points_lps']
                or markup['kind'] != 'line' or points.shape != (2, 3)):
            raise ValueError('explicit matching landmark review and original model points required')
