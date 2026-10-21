"""Archive #94/#95/#125/#148: exercise diagnostic shell lifecycle locally.

Real child processes, fake health/build/benchmark boundaries; no network/NPU.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("bench_rc,report_rc,expected", [(0, 0, 0), (7, 0, 7), (0, 1, 1)])
def test_command_arms_after_health_stops_before_report_and_preserves_failures(tmp_path, bench_rc, report_rc, expected):
    scripts, shims = tmp_path / "scripts", tmp_path / "shims"
    scripts.mkdir(); shims.mkdir()
    shutil.copyfile(ROOT / "scripts/diagnose_longbench.sh", scripts / "diagnose_longbench.sh")
    def executable(path, source):
        path.write_text(source); path.chmod(0o755)
    executable(shims / "git", "#!/bin/sh\necho test-head\n")
    executable(shims / "sleep", f"#!{sys.executable}\nimport time\ntime.sleep(.02)\n")
    executable(shims / "python3", f'''#!{sys.executable}
import json, os, pathlib, sys
root = pathlib.Path(os.environ['TEST_DIAG_ROOT'])
args = sys.argv[1:]
if args[:1] == ['-c'] and 'urlopen' in args[1]:
    sys.exit(0 if (root/'ready').exists() else 1)
if args[:2] == ['-m', 'tools.accuracy_trace_report']:
    assert not (root/'service-live').exists(), 'report ran before service exit'
    assert not (pathlib.Path(os.environ['OSCAR_ACCURACY_TRACE_DIR'])/'ARMED').exists()
    out = pathlib.Path(args[args.index('--output')+1])
    out.write_text(json.dumps({{'status':'fixture','snapshots':1}}))
    (root/'report-ran').touch()
    sys.exit(int(os.environ['TEST_REPORT_RC']))
if args[:2] == ['-m', 'tools.collect_accuracy_evidence']:
    bundle = pathlib.Path(args[args.index('--bundle')+1])
    (bundle/'fixture.txt').write_text('local lifecycle test, no model')
    sys.exit(0)
os.execv(sys.executable, [sys.executable, *args])
''')
    (tmp_path / "service.py").write_text('''import os, pathlib, signal, time
root = pathlib.Path(os.environ['TEST_DIAG_ROOT'])
assert not (pathlib.Path(os.environ['OSCAR_ACCURACY_TRACE_DIR'])/'ARMED').exists()
(root/'startup-unarmed').touch()
def stop(*_):
    (root/'service-live').unlink(missing_ok=True)
    raise SystemExit(0)
signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGTERM, stop)
(root/'service-live').touch()
(root/'ready').touch()
print('local fake service ready', flush=True)
while True: time.sleep(.02)
''')
    executable(scripts / "install_serve.sh", '#!/bin/sh\nexec python3 service.py\n')
    (tmp_path / "bench.py").write_text('''import os, pathlib
root = pathlib.Path(os.environ['TEST_DIAG_ROOT'])
assert (pathlib.Path(os.environ['OSCAR_ACCURACY_TRACE_DIR'])/'ARMED').is_file()
assert (root/'ready').exists()
(root/'benchmark-armed').touch()
print("'accuracy': 42.0", flush=True)
raise SystemExit(int(os.environ['TEST_BENCH_RC']))
''')
    env = {**os.environ, "PATH": str(shims)+os.pathsep+os.environ["PATH"],
           "TEST_DIAG_ROOT": str(tmp_path), "TEST_BENCH_RC": str(bench_rc),
           "TEST_REPORT_RC": str(report_rc), "OSCAR_DIAG_PORT": "8989", "OSCAR_DIAG_TIMEOUT": "10"}
    result = subprocess.run(["bash", str(scripts / "diagnose_longbench.sh"),
                             "--bench-cmd", "python3 bench.py"],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == expected, result.stdout + result.stderr
    assert (tmp_path / "startup-unarmed").is_file()
    assert (tmp_path / "benchmark-armed").is_file()
    assert (tmp_path / "report-ran").is_file()
    assert not (tmp_path / "service-live").exists()
    assert len(list((tmp_path / "reports").glob("*.tar.gz"))) == 1
    assert "bundle ready" in result.stdout
