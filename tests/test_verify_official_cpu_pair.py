"""CPU-only checks for the paired kernel fixtures. No SDK or device needed."""
import struct

import pytest

from tools.verify_official_cpu_pair import (
    CASES, c16_baseline_mask, case_arms, check_c16_stats, check_c16_tasks, check_q1_tiles, compare,
)


@pytest.mark.parametrize("heads,ends", [(12, (330,)), (12, (153, 242, 330)), (8, (330,))])
def test_full_q1_requires_visible_tile_and_six_heads(tmp_path, heads, ends):
    (tmp_path / "shape.txt").write_text(f"2 {heads} 2 256 330 64 8 3 128 3 32 36864 2 1 1 3\n")
    records = []
    for head in range(2):
        begin = 64
        for split, end in enumerate(ends):
            records.append(struct.pack("<16q", 0, 1, head, begin, end, 0, split, 0, 330, 0, *([0] * 6)))
            begin = end
    (tmp_path / "tasks.bin").write_bytes(b"".join(records))
    if heads == 12 and ends == (330,):
        check_q1_tiles(tmp_path, tmp_path)
    else:
        with pytest.raises(ValueError, match="coverage missing"):
            check_q1_tiles(tmp_path, tmp_path)


def test_c16_baseline_uses_control_features_across_revisions():
    preset = "FEATURE_FLAGS = {**extra, 'legacy': 'existing'} # experimental_c16_early_pv"
    assert c16_baseline_mask(preset) == 15
    preset = preset.replace("**extra,", "**extra, 'scan': 'experimental_c16_task_prefilter',")
    assert c16_baseline_mask(preset) == 31
    preset = preset.replace("**extra,", "'pv': 'experimental_c16_early_pv',")
    assert c16_baseline_mask(preset) == 63
    for field, expected in [("zero_skip", 127), ("pipeline", 255), ("direct", 511)]:
        preset = preset.replace("{", "{'" + field + "': 'experimental_c16_current_" + field + "',")
        assert c16_baseline_mask(preset) == expected


def test_only_pipeline_c16_gets_current_kv_ablations_on_one_port_build():
    paired = {"c16:0:serving", "c16:0:fault:serving", "c16:0:two:serving", "c16:0:hk2:serving",
              "c16:1:multi:serving", "c16:1:multi:fault:serving"}
    assert paired <= set(CASES)
    for case in CASES:
        if case in paired:
            ports = {"port_off": ("port", 15), "port_prefilter": ("port", 31),
                     "port_early_pv": ("port", 47), "port": ("port", 511)}
            for mask in (63, 127, 191, 255, 319, 383, 447):
                ports[f"port_mask_{mask}"] = ("port", mask)
            assert case_arms(case) == {"base": ("base", 15), **ports}
            assert case_arms(case, 31) == {"base": ("base", 31), **ports}
        else:
            mask = 15 if case == "c4:0:serving" else None
            assert case_arms(case) == case_arms(case, 31) == {
                "base": ("base", mask), "port": ("port", mask)}


def c16_tasks(clusters=1, context=96, heads=1):
    tasks = bytearray()
    active = 336 * clusters + 1
    for index in range(active + 1):
        count = min(21, active - index) if index % 21 == 0 else 0
        for head in range(heads):
            for kind in range(3):
                begin, end = (context, context + index + count) if kind == 2 else (64, context)
                tasks += struct.pack("<16q", index, -1 if index == active else count, head, begin, end, 0,
                                     kind, kind, context, *([0] * 7))
    return tasks


def test_hk2_requires_both_current_heads_and_their_first_full_tile(tmp_path):
    case = "c16:0:hk2:serving"
    tasks = c16_tasks(heads=2)
    path = tmp_path / "tasks.bin"
    path.write_bytes(tasks)
    check_c16_tasks(tmp_path, case)
    first_full_head1 = (252 * 2 + 1) * 3 + 2
    struct.pack_into("<q", tasks, first_full_head1 * 128 + 32, 96 + 255)
    path.write_bytes(tasks)
    with pytest.raises(ValueError, match="current range/ownership.*252 head 1"):
        check_c16_tasks(tmp_path, case)
    stats = struct.pack("<8q", 1, 16, 1, 1, 15, 1, 16, 1)
    (tmp_path / "cluster_stats.bin").write_bytes(stats * 2)
    check_c16_stats(tmp_path, case)


@pytest.mark.parametrize("token,wrong", [(0, 0), (20, 1), (336, 0), (337, 0)])
def test_c16_requires_followers_and_nonzero_tail_and_padding(tmp_path, token, wrong):
    tasks = c16_tasks()
    path = tmp_path / "tasks.bin"
    path.write_bytes(tasks)
    check_c16_tasks(tmp_path)
    struct.pack_into("<q", tasks, (token * 3 + 1) * 128 + 8, wrong)
    path.write_bytes(tasks)
    with pytest.raises(ValueError, match="coverage missing"):
        check_c16_tasks(tmp_path)


@pytest.mark.parametrize("case,clusters,context,stats", [
    ("c16:0:serving", 1, 96, [(1, 16, 1, 1, 15, 1, 16, 1), (0,) * 8]),
    ("c16:0:two:serving", 2, 576, [(2, 32, 1, 4, 60, 2, 32, 2)]),
    ("c16:1:multi:serving", 1, 640, [(1, 16, 0, 3, 45, 0, 16, 1), (0, 0, 1, 0, 0, 3, 0, 0)]),
    ("c16:1:multi:fault:serving", 1, 640, [(1, 16, 1, 3, 45, 3, 16, 1), (0,) * 8]),
])
def test_c16_needs_matching_history_ranges_and_actual_cluster_rounds(tmp_path, case, clusters, context, stats):
    tasks = c16_tasks(clusters, context)
    (tmp_path / "tasks.bin").write_bytes(tasks)
    check_c16_tasks(tmp_path, case)
    # Last full member has the correct qcount but loses its final KV row.
    struct.pack_into("<q", tasks, ((clusters * 16 - 1) * 21 * 3) * 128 + 32, context - 1)
    (tmp_path / "tasks.bin").write_bytes(tasks)
    with pytest.raises(ValueError, match="history range/ownership"):
        check_c16_tasks(tmp_path, case)
    payload = bytearray(b"".join(struct.pack("<8q", *row) for row in stats))
    (tmp_path / "cluster_stats.bin").write_bytes(payload)
    check_c16_stats(tmp_path, case)
    struct.pack_into("<q", payload, 3 * 8, 0)
    (tmp_path / "cluster_stats.bin").write_bytes(payload)
    with pytest.raises(ValueError, match="actual cluster/tile counters"):
        check_c16_stats(tmp_path, case)


@pytest.mark.parametrize("case", ["c16:0:serving", "c16:0:fault:serving"])
@pytest.mark.parametrize("arm", [arm for arm in case_arms("c16:0:serving") if arm != "base"])
def test_c16_compares_all_exports_including_cluster_stats(tmp_path, case, arm):
    names = {"tasks", "partial", "lse", "status", "cluster_stats"}
    if "fault" not in case:
        names.update(("output", "output_lse"))
    for directory in case_arms(case):
        (tmp_path / directory).mkdir()
        for name in names:
            (tmp_path / directory / f"{name}.bin").write_bytes(b"\x00")
    assert set(compare(tmp_path, case)) == names
    for name in names:
        path = tmp_path / arm / f"{name}.bin"
        path.write_bytes(b"\x01")
        with pytest.raises(ValueError, match=f"{arm} {name}:"):
            compare(tmp_path, case)
        path.write_bytes(b"\x00")
