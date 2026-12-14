# Archive #180: catch stale diagnostic launches before serving.
import json
from pathlib import Path

import pytest

from tools import build_internal_breakdown as builder


@pytest.mark.parametrize('manifest_soc', ['ascend910b4', 'wrong'])
def test_build_receipt_with_cmake_soc_and_cache(tmp_path, monkeypatch, manifest_soc):
    monkeypatch.setattr(builder, 'source_hashes', lambda: {'source': 'hash'})
    monkeypatch.setattr(builder, 'validate_schemas', lambda generation: None)
    monkeypatch.setattr(builder, 'discover_toolchain', lambda *args: (
        {'cmake': 'cmake', 'cann': '/toolkit', 'package_paths': {'torch_npu': '/torch_npu'}}, {}))
    calls = []
    checks = []
    monkeypatch.setattr(builder, 'check_linkage', lambda artifacts, **kw: checks.append(artifacts['library']) or 1)
    monkeypatch.setattr(builder, 'resolve_workers', lambda value: 17 if value is None else int(value))

    def phase(name, args, **kwargs):
        calls.append(name)
        if name == 'internal-generate':
            directory = Path(args[-1]); directory.mkdir(parents=True)
            (directory / 'generation.json').write_text(json.dumps({
                'schema_id': builder.SCHEMA_ID, 'operators': ['op'], 'operator_sources': {'op': 'source'}}))
        elif name == 'internal-compile':
            assert args[-2:] == ['--parallel', '17']
        elif name == 'internal-load':
            assert args[-1] == 'op'
            assert args[-3].endswith('kernel_library.so') and args[-2].endswith('library.so')
        elif name == 'internal-configure':
            directory = Path(args[args.index('-B') + 1]); directory.mkdir()
            artifacts = {'soc': manifest_soc}
            for key in ('library', 'kernel_library'):
                artifact = directory / (key + '.so'); artifact.write_bytes(b'fixture')
                artifacts[key] = str(artifact)
            (directory / 'build_manifest.json').write_text(json.dumps(artifacts))

    monkeypatch.setattr(builder, '_phase', phase)
    args = dict(output=tmp_path / 'receipt.json', log_dir=tmp_path / 'logs',
                output_dir=tmp_path / 'build')
    if manifest_soc == 'wrong':
        with pytest.raises(ValueError, match='SoC'):
            builder.build(**args)
        assert not args['output'].exists()
        return
    result = builder.build(**args)
    assert result['soc'] == 'ascend910b4' and result['status'] == 'built'
    assert json.loads(args['output'].read_text()) == result
    assert builder.build(**args) == result
    assert checks == [result['library']] * 2
    assert result['host_validation'] == {'linked_symbols': 1, 'loaded_operators': 1}
    assert result['device_validation'] == 'not_run'
    assert calls == ['internal-generate', 'internal-configure', 'internal-compile', 'internal-load', 'internal-load']
    def fail_load(name, command, **kwargs):
        assert name == 'internal-load'
        raise RuntimeError('cache cannot be loaded')
    monkeypatch.setattr(builder, '_phase', fail_load)
    with pytest.raises(RuntimeError, match='cache cannot be loaded'):
        builder.build(**{**args, 'output': tmp_path / 'cached.json'})
    assert not (tmp_path / 'cached.json').exists()


@pytest.mark.parametrize('imported', ['25store_aligned_int2_launchEPv', '36store_aligned_int2_launch_diagnosticEPvi'])
def test_missing_or_different_cpp_signature_fails_before_loading(monkeypatch, imported):
    def nm(argv, **kwargs):
        if argv[-1] == 'bindings':
            return f'_ZN12oscar_ascend{imported} U\n_ZN5torch3fooEv U\n'
        return '_ZN12oscar_ascend36store_aligned_int2_launch_diagnosticEPvl T 2000 32\n'
    monkeypatch.setattr(builder.subprocess, 'check_output', nm)
    with pytest.raises(ValueError, match='store_aligned_int2_launch'):
        builder.check_linkage({'library': 'bindings', 'kernel_library': 'kernels'}, env={}, timeout=5)
