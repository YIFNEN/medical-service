"""CLI entry points for one-shot CT landmark candidates."""
import os
from pathlib import Path
import subprocess
import sys
import uuid

from .image_pilot import _save_pilot_json, _store
from .landmarks import analyze, load_candidate, prepare


LANDMARK_ACTIONS = ('prepare-landmarks', 'analyze-landmarks', 'recover-landmarks',
                    'launch-landmarks', 'inspect-landmarks')


def register(dicom):
    for action in LANDMARK_ACTIONS:
        parser = dicom.add_parser(action)
        parser.add_argument('--store', type=Path, default=Path('.medic'))
        if action == 'prepare-landmarks':
            parser.add_argument('--case', required=True)
            parser.add_argument('--manifest', type=Path, required=True)
            parser.add_argument('--series', required=True)
        elif action == 'analyze-landmarks':
            parser.add_argument('--input', type=Path, required=True)
            parser.add_argument('--input-sha256', required=True)
            parser.add_argument('--reviewer', required=True)
            parser.add_argument('--codex-calls', type=int, choices=(1,), required=True)
            parser.add_argument('--approve-transmission', action='store_true')
        elif action == 'recover-landmarks':
            parser.add_argument('--legacy-dir', type=Path, required=True)
            parser.add_argument('--legacy-scope-sha256', required=True)
            parser.add_argument('--input', type=Path, required=True)
        else:
            parser.add_argument('--candidate', type=Path, required=True)
            if action == 'launch-landmarks':
                parser.add_argument('--slicer', type=Path)
                parser.add_argument('--launch', action='store_true')


def execute(args):
    if args.command != 'dicom' or args.action not in LANDMARK_ACTIONS:
        return None
    root = _store(args.store)
    if args.action == 'prepare-landmarks':
        return 0, prepare(root, args.manifest, args.case, args.series)
    if args.action == 'analyze-landmarks':
        if not args.approve_transmission:
            raise PermissionError('separate image transmission approval required')
        from .config import ModelRegistry
        from .providers import build_live_gateways
        registry = ModelRegistry.for_cli()
        return 0, analyze(root, args.input, args.input_sha256, args.reviewer, registry,
                          build_live_gateways(registry, backend='codex')['openai'])
    if args.action == 'recover-landmarks':
        from .landmark_recovery import recover
        return 0, recover(root, args.legacy_dir, args.legacy_scope_sha256, args.input)
    candidate = load_candidate(root, args.candidate)
    if args.action == 'inspect-landmarks':
        return 0, candidate
    session = dict(store=str(root), candidate=str(args.candidate.absolute()),
                   python=sys.executable, workspace=str(root / 'imaging' / 'slicer-sessions' / uuid.uuid4().hex))
    path = _save_pilot_json(root, 'imaging/landmarks/sessions', session)
    result = dict(session=str(path), status='UNREVIEWED_LLM_CANDIDATE', launched=False,
                  candidate_sha256=candidate['candidate_sha256'])
    if args.launch:
        executable = args.slicer or os.environ.get('MEDIC_SLICER_EXECUTABLE')
        if not executable or not Path(executable).is_file() or Path(executable).name.lower() not in ('slicer.exe', 'slicer'):
            raise ValueError('explicit installed Slicer executable required')
        script = Path(__file__).resolve().parent.parent / 'scripts' / 'slicer_landmarks.py'
        process = subprocess.Popen([str(Path(executable).resolve()), '--no-splash', '--python-script', str(script)],
                                   env={**os.environ, 'MEDIC_LANDMARK_SESSION': str(path)},
                                   cwd=root, shell=False)
        result.update(launched=True, pid=process.pid, runtime_status='STARTED_NOT_VERIFIED')
    return 0, result
