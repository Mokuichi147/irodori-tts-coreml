"""Create the Irodori-TTS v5 distribution folder from a validated local bundle.

The source is the folder made by assemble_bundle.py. Files are APFS clones, the
manifest lists every file with its size and SHA-256, and the decoder and
watermark packages reused from the v4.1 distribution are checked against the
v4.1 manifest. Nothing is uploaded.

    python Conversion/v5/stage_v5.py stage --source artifacts/v5/bundle \
        --v41 "~/Library/Application Support/IrodoriTTSServer/Models/standard" \
        --checkpoint .../models--Aratako--Irodori-TTS-v5-Small-MF/snapshots/<rev> \
        --destination artifacts/v5/distribution
    python Conversion/v5/stage_v5.py verify artifacts/v5/distribution
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

REPOSITORY = Path(__file__).resolve().parents[2]
DOCUMENTS = REPOSITORY / 'Distribution/v5'
FORMAT = 'irodori-coreml-distribution-v5'
BUNDLE_VERSION = 'v5-0.1.0'
PACKAGE_FILES = ('Manifest.json', 'Data/com.apple.CoreML/model.mlmodel',
                 'Data/com.apple.CoreML/weights/weight.bin')
V5_COMPONENTS = ('text_encoder', 'caption_encoder', 'speaker_encoder', 'duration',
                 'context_kv_text', 'context_kv_caption', 'context_kv_speaker')
# Same codec and watermark as v4.1: copied unchanged from its published bundle.
REUSED_PACKAGES = ('dacvae_encode_stats', 'decoder_stage_0', 'decoder_stage_1_2d_fixed_w64',
                   'decoder_stage_1_2d_fixed_w57', 'decoder_stage_1_2d_w128',
                   'decoder_stage_2_2d_fixed_w256', 'decoder_stage_3_2d_w511',
                   'audioseal_generator', 'audioseal_detector')
REUSED_FILES = ('dacvae_encode_stats.json', 'decoder_stage_0.json', 'audioseal.json')
MIXED_DIT = 'dit_step_v5_mixed_linear.mlpackage'
FP32_DIT = 'dit_step_v5_fp32.mlpackage'
DATA_FILES = ('config.json', 'coreml-only.json', 'duration_bracket_codes.bin',
              'tokenizer/tokenizer.json', 'tokenizer/tokenizer_config.json')


def safe_file(root, relative):
    parts = relative.split('/')
    if not relative or any(x in ('', '.', '..') for x in parts) or '\\' in relative or ':' in relative:
        raise ValueError(f'Unsafe path: {relative}')
    current = root
    for part in parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f'Symlinks are not distribution files: {relative}')
    if not current.is_file():
        raise FileNotFoundError(relative)
    return current


def checksum(file):
    sha = hashlib.sha256()
    with file.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def entry(root, path):
    file = safe_file(root, path)
    if file.stat().st_size <= 0:
        raise ValueError(f'Empty file: {path}')
    return {'path': path, 'bytes': file.stat().st_size, 'sha256': checksum(file)}


def write_json(file, value):
    file.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def runtime_files(include_fp32):
    files = list(DATA_FILES) + list(REUSED_FILES) + [name + '.json' for name in V5_COMPONENTS]
    packages = list(V5_COMPONENTS) + list(REUSED_PACKAGES) + [MIXED_DIT[:-10]]
    if include_fp32:
        packages.append(FP32_DIT[:-10])
    files += [f'{name}.mlpackage/{file}' for name in packages for file in PACKAGE_FILES]
    return sorted(files)


def check_source(source, v41):
    core = json.loads(safe_file(source, 'coreml-only.json').read_text())
    if core.get('format') != 'irodori-coreml-only-v5' or core.get('dit') != MIXED_DIT:
        raise ValueError('The source must be a v5 bundle whose default DiT is the mixed-precision one')
    for name in V5_COMPONENTS:
        meta = json.loads(safe_file(source, name + '.json').read_text())
        if (meta.get('compute_precision') != 'float32' or not meta.get('inputs') or not meta.get('outputs')
                or meta.get('model') != 'Irodori-TTS-v5-Small-MF'):
            raise ValueError(f'Invalid component metadata: {name}')
    published = {row['path']: row for row in json.loads(safe_file(v41, 'manifest.json').read_text())['files']}
    reused = [f'{name}.mlpackage/{file}' for name in REUSED_PACKAGES for file in PACKAGE_FILES] + list(REUSED_FILES)
    for path in reused:
        row = entry(source, path)
        if published.get(path) != row:
            raise ValueError(f'Reused file differs from the published v4.1 bundle: {path}')
    v41_provenance = json.loads(safe_file(v41, 'provenance.json').read_text())
    return core, {
        'bundle': v41_provenance['distribution']['modelRepository'],
        'manifestSha256': checksum(safe_file(v41, 'manifest.json')),
        'bundleVersion': v41_provenance['bundleVersion'],
        'files': sorted(reused),
        'upstreamSources': v41_provenance['upstreamSources'],
        'watermarking': v41_provenance['watermarking'],
    }


def provenance(core, reused, checkpoint, include_fp32):
    upstream = REPOSITORY / 'artifacts/upstream'
    revision = subprocess.run(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], check=True,
                              capture_output=True, text=True).stdout.strip()
    weights = checkpoint / 'model.safetensors'
    return {
        'format': 'irodori-coreml-provenance-v1',
        'bundleVersion': BUNDLE_VERSION,
        'model': 'Irodori-TTS-v5-Small-MF',
        'upstreamSources': {
            'upstreamCode': {'repository': 'https://github.com/Aratako/Irodori-TTS.git', 'revision': revision},
            'checkpoint': {
                'id': 'Aratako/Irodori-TTS-v5-Small-MF',
                'revision': checkpoint.name,
                'files': [{'path': 'model.safetensors', 'bytes': weights.stat().st_size,
                           'sha256': checksum(weights.resolve())}],
            },
        },
        'reusedFromV41': reused,
        'precision': {
            'dit': 'mixed-linear (FP16 selected linear operations; FP32 remaining operations)'
                   + ('; dit_step_v5_fp32.mlpackage is also included' if include_fp32 else ''),
            'conditionEncodersAndDuration': 'FP32',
            'decoderStage0': 'FP32 (from v4.1)',
            'decoderStages1to3': 'FP16 (from v4.1)',
        },
        'samplingSteps': 4,
        'limits': core['limits'],
        'referenceEncoding': 'loudness normalized to -16 LUFS; deterministic posterior mean',
        'output': {'sampleRate': 48000, 'channels': 1, 'format': 'PCM16'},
        'runtimeBackends': ['CoreML'],
        'containsONNX': False,
        'containsReferenceAudio': False,
        'conversionTools': {'coremltools': '9.0', 'torch': '2.10.0'},
        'conversionRecipe': 'Conversion/v5/export_v5.py, Conversion/v5/validate_v5.py, '
                            'Conversion/v5/assemble_bundle.py, Conversion/v5/stage_v5.py',
        'licenseReview': {'humanReadable': 'THIRD_PARTY_NOTICES.md', 'componentLicenses': ['MIT', 'Apache-2.0'],
                          'clarification': 'https://huggingface.co/facebook/dacvae-watermarked/discussions/1'},
        'distribution': {
            'modelRepositoryId': 'Mokuichi147/Irodori-TTS-v5-Small-MF-CoreML',
            'codeRepository': 'https://github.com/Mokuichi147/irodori-tts-coreml',
            'codeBranch': 'v5',
        },
    }


def clone(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    # APFS clone: no extra disk space until either copy changes.
    subprocess.run(['cp', '-c', '-p', str(source), str(target)], check=True)


def stage(source, destination, v41, checkpoint, include_fp32):
    if destination.exists():
        raise FileExistsError(destination)
    core, reused = check_source(source, v41)
    rows = [entry(source, path) for path in runtime_files(include_fp32)]
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.irodori-v5-', dir=destination.parent))
    try:
        for row in rows:
            clone(safe_file(source, row['path']), staging / row['path'])
        for name in ('README.md', 'NOTICE', 'NOTICE-v4.1', 'THIRD_PARTY_NOTICES.md', 'VALIDATION.md'):
            shutil.copy2(DOCUMENTS / name, staging / name)
        shutil.copytree(REPOSITORY / 'LICENSES', staging / 'LICENSES')
        write_json(staging / 'provenance.json', provenance(core, reused, checkpoint, include_fp32))
        paths = sorted(p.relative_to(staging).as_posix() for p in staging.rglob('*') if p.is_file())
        manifest = {'format': FORMAT, 'bundleVersion': BUNDLE_VERSION,
                    'files': [entry(staging, path) for path in paths]}
        actual = {row['path']: row for row in manifest['files']}
        if any(actual[row['path']] != row for row in rows):
            raise ValueError('Copy changed an artifact')
        manifest['totalFileBytes'] = sum(row['bytes'] for row in manifest['files'])
        write_json(staging / 'manifest.json', manifest)
        staging.rename(destination)
        return manifest
    except BaseException:
        shutil.rmtree(staging)
        raise


def verify(root):
    manifest = json.loads(safe_file(root, 'manifest.json').read_text())
    if manifest.get('format') != FORMAT:
        raise ValueError('Wrong manifest format')
    paths = [row['path'] for row in manifest['files']]
    if len(set(paths)) != len(paths) or not set(runtime_files(False)).issubset(paths):
        raise ValueError('Incomplete manifest')
    for row in manifest['files']:
        if entry(root, row['path']) != row:
            raise ValueError(f"Checksum mismatch: {row['path']}")
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() or p.is_symlink()}
    if actual != set(paths) | {'manifest.json'}:
        raise ValueError('Unlisted files in distribution')
    if manifest.get('totalFileBytes') != sum(row['bytes'] for row in manifest['files']):
        raise ValueError('Wrong total size')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    pack = commands.add_parser('stage')
    pack.add_argument('--source', type=Path, required=True)
    pack.add_argument('--v41', type=Path, required=True, help='Published v4.1 standard bundle (with manifest.json)')
    pack.add_argument('--checkpoint', type=Path, required=True, help='Hugging Face snapshot folder of the v5 checkpoint')
    pack.add_argument('--destination', type=Path, required=True)
    pack.add_argument('--include-fp32-dit', action='store_true')
    check = commands.add_parser('verify')
    check.add_argument('directory', type=Path)
    args = parser.parse_args()
    if args.command == 'stage':
        manifest = stage(args.source.expanduser(), args.destination.expanduser(), args.v41.expanduser(),
                         args.checkpoint.expanduser(), args.include_fp32_dit)
        print(f"Staged {len(manifest['files'])} files, {manifest['totalFileBytes']} bytes.")
    else:
        manifest = verify(args.directory.expanduser())
        print(f"Verified {len(manifest['files'])} files, {manifest['totalFileBytes']} bytes.")


if __name__ == '__main__':
    main()
