# 档案 #27/#28/#69/#77/#110/#140；H01/H02/H05/H09：扫描可执行语法，
# 跟踪原生 CPU 元数据镜像和独立诊断的读取点，禁止生产路径新增设备回读。
import ast
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def test_production_cannot_import_test_oracle():
    for path in (ROOT / "oscar_ascend").rglob("*.py"):
        if path.name == "reference.py":
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").endswith("reference"), path
            if isinstance(node, ast.Import):
                assert all(not item.name.endswith("reference") for item in node.names), path


def test_no_silent_exception_swallowing():
    for folder in ("oscar_ascend", "tools"):
        for path in (ROOT / folder).rglob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler):
                    assert not all(isinstance(statement, ast.Pass) for statement in node.body), path


def test_online_hooks_do_not_copy_device_data_to_host():
    # Pin the source of each permitted CPU mirror as well as its consumer.
    mirrors = {
        ("current_attention.py", "current_cumulative_lengths", "starts"):
            "metadata.query_start_loc_cpu",
        ("mixed_decode_split.py", "plan_mixed_decode", "starts"):
            "metadata.query_start_loc_cpu",
        ("mixed_decode_split.py", "_slice_metadata", "cpu"):
            "metadata.query_start_loc_cpu[request_begin:request_end + 1] - token_begin",
        ("current_only_dispatch.py", "dispatch_current_suffix", "cpu_starts"):
            "metadata.query_start_loc_cpu[:r + 1]",
        ("metadata.py", "from_common", "cpu_starts"):
            "getattr(common, 'query_start_loc_cpu', None) if read_current_cpu else None",
        ("metadata.py", "from_common", "upper"):
            "getattr(common, 'seq_lens_cpu_upper_bound', None)",
    }
    diagnostic = {
        ("_compare", "torch.all(original_args[13] == 0).item()"),
        ("wrap", "ticks.cpu().tolist()"),
        ("wrap", "ticks.cpu()"),
    }
    for path in (ROOT / "oscar_ascend/integration").rglob("*.py"):
        tree = ast.parse(path.read_text())
        owners = {node: fn for fn in tree.body if isinstance(fn, ast.FunctionDef)
                  for node in ast.walk(fn)}
        if path.name == "c16_breakdown.py":
            # Only this separate, opt-in pass reads status and the tiny tick bank.
            source = ast.unparse(tree)
            assert "if not os.environ.get('OSCAR_C16_BREAKDOWN_DIR')" in source
            assert "if not eligible(layer, metadata, tokens=tokens):" in source
            assert "if torch.npu.is_current_stream_capturing():" in source
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                owner = owners.get(node)
                if (path.name == "c16_breakdown.py" and owner is not None
                        and (owner.name, ast.unparse(node)) in diagnostic):
                    diagnostic.remove((owner.name, ast.unparse(node)))
                    continue
                if node.func.attr == "tolist":
                    assert owner is not None, path
                    value = node.func.value
                    assert isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name)
                    name = value.value.id
                    key = (path.name, owner.name, name)
                    assert key in mirrors, (path, node.lineno)
                    assignments = [a for a in ast.walk(owner)
                                   if isinstance(a, ast.Assign) and a.lineno < node.lineno
                                   and any(isinstance(t, ast.Name) and t.id == name for t in a.targets)]
                    expected = mirrors.pop(key)
                    assert assignments and ast.unparse(max(assignments, key=lambda a: a.lineno).value) == expected
                    if name in {"starts", "upper"}:
                        assert f"{name}.device.type != 'cpu'" in ast.unparse(owner)
                else:
                    assert node.func.attr not in {"cpu", "numpy", "item"}, path
                if node.func.attr == "to":
                    args = [*node.args, *(kw.value for kw in node.keywords if kw.arg == "device")]
                    values = [a.value for a in args if isinstance(a, ast.Constant)]
                    assert "cpu" not in values, path
    assert not mirrors and not diagnostic


def test_shell_scripts_do_not_copy_or_modify_native_sources():
    for path in (ROOT / "scripts").glob("*.sh"):
        source = path.read_text()
        assert "set -euo pipefail" in source
        assert not re.search(r"(?:^|[;\s])cp(?:\s|$)", source), path
        assert not any("<<" in line and "|" in line for line in source.splitlines()), path


def test_source_headers_trace_archive():
    # Archive and D.4 traceability applies to the production AscendC tree.
    # The runs writer's private launch and generated codec headers inherit
    # the trace from the translation unit that actually includes them.
    csrc = ROOT / "csrc"
    paths = [*csrc.glob("*.cpp"), csrc / "CMakeLists.txt"]
    for folder in ("kernels", "include"):
        paths += [p for p in (csrc / folder).rglob("*") if p.suffix in {".cpp", ".h", ".cmake"}]
    writer = csrc / "kernels/store_aligned_int2_runs.cpp"
    includes = {(writer.parent / name).resolve()
                for name in re.findall(r'^#include "([^"]+)"', writer.read_text(), re.M)}
    inherited = {csrc / "kernels/aligned_writer_quantizer.h",
                 csrc / "include/oscar_aligned_store_runs_launch.h"}
    assert inherited <= includes
    for path in paths:
        source = writer if path in inherited else path
        header = "\n".join(source.read_text().splitlines()[:18])
        assert any(word in header for word in ("档案", "Archive", "archive")), f"missing historical fault trace: {path}"
