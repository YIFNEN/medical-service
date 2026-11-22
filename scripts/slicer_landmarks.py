"""Display and explicitly review a persisted local landmark candidate in Slicer.

Run with Slicer's --python-script and MEDIC_LANDMARK_SESSION pointing to a JSON
file containing store, candidate, workspace, and the installed CLI's python path.
Importing this module is inert.
"""
from copy import deepcopy
import json
from math import dist, isclose, isfinite
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.slicer_review import bind_markup, export_review, load_series


def _points(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(not isinstance(p, (list, tuple)) or len(p) != 3 for p in value)):
        raise ValueError('유효한 좌표 세 개로 이루어진 기준점 두 곳이 필요합니다.')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v)
           for point in value for v in point):
        raise ValueError('유효한 좌표 세 개로 이루어진 기준점 두 곳이 필요합니다.')
    return [list(p) for p in value]


def _provenance(candidate, candidate_path):
    if candidate['reply']['status'] != 'CANDIDATE':
        raise ValueError('판단을 보류한 응답에는 검토할 기준점 후보가 없습니다.')
    provenance = deepcopy(candidate)
    provenance.update(candidate_path=str(candidate_path), review_state='UNREVIEWED',
                      model_points_lps=_points(candidate['points_lps']),
                      original_points_lps=_points(candidate['points_lps']))
    return provenance


def reviewed_metadata(candidate, candidate_path, final_points_lps, *, reviewer,
                      landmarks, plane_definition, laterality='UNKNOWN', confirmed=False):
    """Build reviewed metadata without modifying the persisted model proposal."""
    if (confirmed is not True or not isinstance(reviewer, str) or not reviewer.strip()
            or not isinstance(plane_definition, str) or not plane_definition.strip()
            or not isinstance(landmarks, (list, tuple)) or len(landmarks) != 2
            or any(not isinstance(p, str) or not p.strip() for p in landmarks)):
        raise ValueError('확인란을 선택하고 검수자, 기준점 정의 두 개, 단면과 위치 기준을 모두 입력해 주세요.')
    if laterality not in ('UNKNOWN', 'LEFT', 'RIGHT', 'BILATERAL'):
        raise ValueError('확인한 좌우를 선택해 주세요. 미확인 상태도 선택할 수 있습니다.')
    final_points = _points(final_points_lps)
    provenance = _provenance(candidate, candidate_path)
    unchanged = final_points == provenance['model_points_lps']
    provenance.update(review_state='ACCEPTED' if unchanged else 'CORRECTED',
                      reviewer=reviewer.strip(), confirmed=True)
    return {'anatomy': 'ankle', 'laterality': laterality,
            'metric': 'distance between reviewed landmarks', 'method': 'two_landmarks_3D',
            'protocol_version': '1', 'landmarks': [p.strip() for p in landmarks],
            'plane_definition': plane_definition.strip(), 'reviewer': reviewer.strip(),
            'acquisition': {'modality': 'CT', 'weight_bearing': 'UNKNOWN',
                            'position': 'UNKNOWN', 'protocol': 'UNKNOWN'},
            'llm_provenance': provenance}


def create_candidate_line(candidate, volume, candidate_path, *, slicer_module=None,
                          vector_factory=None):
    """Create a yellow, locked line while retaining source and model provenance."""
    if volume.GetAttribute('Medic.SeriesUID') != candidate['series_uid']:
        raise ValueError('후보와 선택한 원본 영상이 다릅니다.')
    if not volume.GetAttribute('Medic.OriginalHashes'):
        raise ValueError('후보에는 원본 영상과의 연결 정보가 필요합니다.')
    provenance = _provenance(candidate, candidate_path)
    ras = [[-x, -y, z] for x, y, z in provenance['model_points_lps']]
    if not isclose(dist(*ras), candidate['distance_mm'], abs_tol=1e-6, rel_tol=0):
        raise ValueError('후보 거리가 저장된 좌표의 거리와 다릅니다.')
    if slicer_module is None:
        import slicer as slicer_module
    if vector_factory is None:
        from vtk import vtkVector3d
        vector_factory = vtkVector3d
    line = slicer_module.mrmlScene.AddNewNodeByClass(
        'vtkMRMLMarkupsLineNode', 'LLM 기준점 후보 - 검수 대기')
    bind_markup(volume, line)
    for point, label in zip(ras, ('1 첫 기준점 후보', '2 둘째 기준점 후보')):
        index = line.AddControlPoint(vector_factory(*point))
        line.SetNthControlPointLabel(index, label)
    line.SetLocked(True)
    display = line.GetDisplayNode()
    display.SetSelectedColor(1.0, 0.82, 0.12)
    display.SetColor(1.0, 0.82, 0.12)
    display.SetPropertiesLabelVisibility(True)
    line.SetAttribute('Medic.LandmarkProvenance', json.dumps(provenance, allow_nan=False))
    line.SetAttribute('Medic.Metadata', json.dumps({'llm_provenance': provenance}, allow_nan=False))
    if not isclose(line.GetLineLengthWorld(), candidate['distance_mm'], abs_tol=1e-6, rel_tol=0):
        slicer_module.mrmlScene.RemoveNode(line)
        raise ValueError('Slicer 표시 거리가 저장된 좌표의 거리와 다릅니다.')
    return line


def _world_points_lps(line):
    if line.GetNumberOfControlPoints() != 2:
        raise ValueError('영상 위에 유효한 기준점 두 곳을 지정해 주세요.')
    points = []
    for index in range(2):
        if line.GetNthControlPointPositionStatus(index) != line.PositionDefined:
            raise ValueError('영상 위에 유효한 기준점 두 곳을 지정해 주세요.')
        point = [0., 0., 0.]
        line.GetNthControlPointPositionWorld(index, point)
        points.append([-point[0], -point[1], point[2]])
    return _points(points)


def load_candidate_for_session(session):
    """Validate in the installed CLI Python, outside Slicer's embedded runtime."""
    environment = os.environ.copy()
    # Slicer's launcher points these at its embedded Python installation.
    for name in ('PYTHONHOME', 'PYTHONPATH'):
        environment.pop(name, None)
    try:
        result = subprocess.run(
            [session['python'], '-X', 'utf8', '-m', 'medic', 'dicom', 'inspect-landmarks',
             '--candidate', session['candidate'], '--store', session['store']],
            cwd=str(Path(__file__).resolve().parent.parent), env=environment,
            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=90,
            shell=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError(f'로컬 후보 검증을 실행하지 못했습니다: {error}') from error
    if result.returncode:
        raise ValueError(result.stderr.strip() or '로컬 후보 검증에 실패했습니다.')
    return json.loads(result.stdout)


def run_session(session_path=None):
    """Load the validated candidate and show an explicit review/defer panel."""
    import qt
    import slicer

    session_file = Path(session_path or os.environ['MEDIC_LANDMARK_SESSION'])
    session = json.loads(session_file.read_text(encoding='utf-8'))
    candidate_path = str(Path(session['candidate']).absolute())
    session['candidate'] = candidate_path
    candidate = load_candidate_for_session(session)
    if candidate['reply']['status'] != 'CANDIDATE':
        raise ValueError('판단을 보류한 응답에는 표시할 기준점 후보가 없습니다.')
    manifest = json.loads(Path(candidate['manifest_path']).read_text(encoding='utf-8'))
    volume = load_series(manifest, candidate['series_uid'], session['workspace'])
    line = create_candidate_line(candidate, volume, candidate_path)
    slicer.util.setSliceViewerLayers(background=volume)
    slicer.util.resetSliceViews()
    center = [-(candidate['points_lps'][0][i] + candidate['points_lps'][1][i]) / 2
              if i < 2 else (candidate['points_lps'][0][i] + candidate['points_lps'][1][i]) / 2
              for i in range(3)]
    slicer.app.layoutManager().sliceWidget('Yellow').mrmlSliceNode().SetOrientationToSagittal()
    slicer.modules.markups.logic().JumpSlicesToLocation(*center, True)

    window = slicer.util.mainWindow()
    dock = qt.QDockWidget('MEDIC 기준점 후보 검토', window)
    widget = qt.QWidget(dock)
    layout = qt.QFormLayout(widget)
    dock.setWidget(widget)
    window.addDockWidget(qt.Qt.RightDockWidgetArea, dock)
    guide = qt.QLabel(f"{candidate['reply']['image_id']} · LLM 제안 · 검수 대기\n"
                     f"제안한 두 점 사이 거리: {candidate['distance_mm']:.2f} mm\n"
                     '원본 영상에서 두 기준점을 확인한 뒤 검수를 확정해 주세요.')
    guide.setWordWrap(True)
    layout.addRow(guide)
    fields = {}
    for key, label in [('first', '첫 기준점 정의'), ('second', '둘째 기준점 정의'),
                       ('plane', '검토한 단면과 위치 기준'), ('reviewer', '검수자 별칭')]:
        fields[key] = qt.QLineEdit()
        layout.addRow(label, fields[key])
    side = qt.QComboBox()
    for label, value in [('미확인', 'UNKNOWN'), ('왼쪽', 'LEFT'), ('오른쪽', 'RIGHT'), ('양쪽', 'BILATERAL')]:
        side.addItem(label, value)
    layout.addRow('확인한 좌우', side)
    confirmed = qt.QCheckBox('원본 영상과 최종 기준점 두 곳을 직접 확인했습니다.')
    layout.addRow(confirmed)
    edit = qt.QPushButton('후보 수정 / 잠금 해제')
    save = qt.QPushButton('승인 / 수정한 검수 결과 내보내기')
    defer = qt.QPushButton('검수하지 않고 보류')
    for button in (edit, save, defer):
        layout.addRow(button)
    status = qt.QLabel('잠긴 후보입니다. 검수 결과를 아직 내보내지 않았습니다.')
    status.setWordWrap(True)
    layout.addRow(status)
    state = {'deferred': False}

    def unlock():
        line.SetLocked(False)
        confirmed.setChecked(False)
        status.setText('수정할 수 있습니다. 최종 기준점을 다시 확인한 뒤 검수를 확정해 주세요.')

    def save_review():
        if state['deferred']:
            return
        original_metadata = line.GetAttribute('Medic.Metadata')
        original_provenance = line.GetAttribute('Medic.LandmarkProvenance')
        try:
            # Recheck persisted source/ledger binding before every export.
            current = load_candidate_for_session(session)
            if current != candidate:
                raise ValueError('저장된 후보가 변경되었습니다. 검토 화면을 다시 열어 주세요.')
            metadata = reviewed_metadata(candidate, candidate_path, _world_points_lps(line),
                reviewer=fields['reviewer'].text, landmarks=[fields['first'].text, fields['second'].text],
                plane_definition=fields['plane'].text, laterality=side.itemData(side.currentIndex),
                confirmed=bool(confirmed.checked))
            line.SetAttribute('Medic.Metadata', json.dumps(metadata, allow_nan=False))
            line.SetAttribute('Medic.LandmarkProvenance', json.dumps(metadata['llm_provenance'], allow_nan=False))
            path = export_review(manifest, volume, [line], session['workspace'])
        except (ValueError, OSError, KeyError, TypeError) as error:
            line.SetAttribute('Medic.Metadata', original_metadata)
            line.SetAttribute('Medic.LandmarkProvenance', original_provenance)
            status.setText(f'내보내기 실패: {error}')
            return
        line.SetLocked(True)
        review_state = metadata['llm_provenance']['review_state']
        label = '승인' if review_state == 'ACCEPTED' else '수정'
        line.SetName(f'LLM 기준점 - {label}')
        status.setText(f'{label}한 검수 결과를 내보냈습니다: {path}')
        print(f'MEDIC landmark review exported: {path}', flush=True)

    def defer_review():
        state['deferred'] = True
        line.SetLocked(True)
        edit.setEnabled(False)
        save.setEnabled(False)
        status.setText('보류했습니다. 추가 검수 결과를 내보내지 않았습니다.')
        dock.hide()

    edit.connect('clicked()', unlock)
    save.connect('clicked()', save_review)
    defer.connect('clicked()', defer_review)
    widget.setMinimumWidth(360)
    dock.show()
    # Keep PythonQt callbacks and the dock alive for the Slicer session.
    slicer.medicLandmarkSession = dict(dock=dock, line=line, volume=volume,
        candidate=candidate, save=save_review, edit=unlock, defer=defer_review)
    print('MEDIC candidate displayed; review requires explicit local confirmation.', flush=True)
    return slicer.medicLandmarkSession


if __name__ == '__main__':
    run_session()
