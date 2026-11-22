"""Synthetic candidate review tests; no Slicer installation or model calls."""
from copy import deepcopy
import json
from math import dist
from pathlib import Path
import sys

import pytest


def candidate():
    return {'case_id': 'synthetic', 'input_sha256': 'sha256:input',
            'candidate_sha256': 'sha256:candidate', 'manifest_path': 'manifest.json',
            'series_uid': 'selected', 'reply': {'status': 'CANDIDATE', 'image_id': 'image-1',
                                               'reason': 'synthetic example'},
            'points_lps': [[1., 2., 3.], [1., 6., 3.]], 'distance_mm': 4.,
            'model': 'synthetic-model', 'bundle_sha256': 'sha256:bundle'}


def reviewed(value=None, **overrides):
    from scripts.slicer_landmarks import reviewed_metadata
    item = candidate()
    arguments = {'reviewer': 'reviewer-alias', 'landmarks': ['first landmark', 'second landmark'],
                 'plane_definition': 'reviewed sagittal plane', 'confirmed': True}
    arguments.update(overrides)
    return reviewed_metadata(item, '/local/.medic/candidate.json', value or item['points_lps'], **arguments)


def test_review_preserves_model_points_and_classifies_correction():
    item = candidate()
    original = deepcopy(item)
    accepted = reviewed()
    assert accepted['laterality'] == 'UNKNOWN'
    assert accepted['llm_provenance']['review_state'] == 'ACCEPTED'
    assert accepted['llm_provenance']['model_points_lps'] == item['points_lps']
    assert accepted['llm_provenance']['candidate_path'] == '/local/.medic/candidate.json'
    assert accepted['llm_provenance']['candidate_sha256'] == item['candidate_sha256']
    corrected = reviewed([[1., 2., 3.], [1., 7., 3.]])
    assert corrected['llm_provenance']['review_state'] == 'CORRECTED'
    assert corrected['llm_provenance']['model_points_lps'] == original['points_lps']
    assert item == original


def test_even_submillimeter_edits_are_recorded_as_corrections():
    result = reviewed([[1., 2., 3.], [1., 6.0000001, 3.]])
    assert result['llm_provenance']['review_state'] == 'CORRECTED'


@pytest.mark.parametrize('overrides', [
    {'confirmed': False}, {'reviewer': ' '}, {'landmarks': ['', 'second']},
    {'landmarks': ['first']}, {'plane_definition': ' '}, {'laterality': 'guessed'},
])
def test_export_requires_explicit_complete_review(overrides):
    with pytest.raises(ValueError):
        reviewed(**overrides)


@pytest.mark.parametrize('points', [[[1, 2, 3]], [[1, 2, 3], [1, float('nan'), 3]]])
def test_export_requires_two_finite_final_points(points):
    with pytest.raises(ValueError):
        reviewed(points)


class Node:
    def __init__(self):
        self.attributes = {}
        self.points = []
        self.locked = False

    def GetAttribute(self, name):
        return self.attributes.get(name)

    def SetAttribute(self, name, value):
        self.attributes[name] = value

    def AddControlPoint(self, point):
        self.points.append(list(point))
        return len(self.points) - 1

    def SetNthControlPointLabel(self, index, label):
        pass

    def SetLocked(self, locked):
        self.locked = locked

    def GetDisplayNode(self):
        return self

    def SetSelectedColor(self, *value):
        self.color = value

    def SetColor(self, *value):
        self.color = value

    def SetPropertiesLabelVisibility(self, value):
        pass

    def GetLineLengthWorld(self):
        return dist(*self.points)


def test_candidate_line_is_locked_yellow_source_bound_and_unreviewed():
    from types import SimpleNamespace
    from scripts.slicer_landmarks import create_candidate_line
    line = Node()
    scene = SimpleNamespace(AddNewNodeByClass=lambda *args: line)
    volume = Node()
    volume.attributes = {'Medic.SeriesUID': 'selected', 'Medic.OriginalHashes': '["source"]'}
    create_candidate_line(candidate(), volume, '/local/.medic/candidate.json',
                          slicer_module=SimpleNamespace(mrmlScene=scene), vector_factory=lambda *p: p)
    assert line.points == [[-1., -2., 3.], [-1., -6., 3.]]
    assert line.locked
    assert line.color == (1.0, 0.82, 0.12)
    assert line.GetAttribute('Medic.SeriesUID') == 'selected'
    provenance = json.loads(line.GetAttribute('Medic.LandmarkProvenance'))
    assert provenance['review_state'] == 'UNREVIEWED'
    assert provenance['model_points_lps'] == candidate()['points_lps']
    assert provenance['model'] == 'synthetic-model'
    assert json.loads(line.GetAttribute('Medic.Metadata'))['llm_provenance'] == provenance


def test_candidate_source_mismatch_never_adds_line():
    from scripts.slicer_landmarks import create_candidate_line
    volume = Node()
    volume.attributes = {'Medic.SeriesUID': 'other', 'Medic.OriginalHashes': '["source"]'}
    with pytest.raises(ValueError, match='원본'):
        create_candidate_line(candidate(), volume, 'candidate.json', slicer_module=object())


def test_slicer_validates_via_configured_cli_python_without_model_calls(monkeypatch):
    from types import SimpleNamespace
    from scripts import slicer_landmarks
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout=json.dumps(candidate()), stderr='')

    monkeypatch.setattr('subprocess.run', run)
    monkeypatch.setenv('PYTHONHOME', '/slicer/embedded-python')
    monkeypatch.setenv('PYTHONPATH', '/slicer/bundled-libraries')
    session = {'python': sys.executable, 'store': '/local/.medic', 'candidate': '/local/.medic/candidate.json'}
    assert slicer_landmarks.load_candidate_for_session(session) == candidate()
    command, options = calls[0]
    assert command == [sys.executable, '-X', 'utf8', '-m', 'medic', 'dicom', 'inspect-landmarks',
                       '--candidate', session['candidate'], '--store', session['store']]
    assert Path(options['cwd']) == Path(slicer_landmarks.__file__).resolve().parent.parent
    assert options['timeout'] == 90
    assert 'PYTHONHOME' not in options['env']
    assert 'PYTHONPATH' not in options['env']


def test_cli_validation_failure_does_not_return_candidate(monkeypatch):
    from types import SimpleNamespace
    from scripts.slicer_landmarks import load_candidate_for_session
    monkeypatch.setattr('subprocess.run', lambda *a, **kw:
                        SimpleNamespace(returncode=1, stdout='{}', stderr='source changed'))
    with pytest.raises(ValueError, match='source changed'):
        load_candidate_for_session({'python': sys.executable, 'store': '.medic', 'candidate': 'candidate.json'})
