"""CPU-only checks for the paired kernel fixtures. No SDK or device needed."""
import struct

import pytest

from tools.verify_official_cpu_pair import CASES, case_arms, check_c16_tasks, check_q1_tiles, compare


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


def test_only_pipeline_c16_gets_two_modes_on_one_port_build():
    paired = {"c16:0:serving", "c16:0:fault:serving"}
    assert paired <= set(CASES)
    for case in CASES:
        if case in paired:
            assert case_arms(case) == {"base": ("base", 15), "port_off": ("port", 15),
                                       "port": ("port", 31)}
        else:
            mask = 15 if case == "c4:0:serving" else None
            assert case_arms(case) == {"base": ("base", mask), "port": ("port", mask)}


@pytest.mark.parametrize("token,wrong", [(0, 0), (20, 1), (336, 0), (337, 0)])
def test_c16_requires_followers_and_nonzero_tail_and_padding(tmp_path, token, wrong):
    tasks = bytearray()
    for index in range(338):
        count = min(21, 337 - index) if index % 21 == 0 else 0
        for kind in range(3):
            tasks += struct.pack("<16q", index, -1 if index == 337 else count, 0, 0, 0, 0,
                                 kind, kind, *([0] * 8))
    path = tmp_path / "tasks.bin"
    path.write_bytes(tasks)
    check_c16_tasks(tmp_path)
    struct.pack_into("<q", tasks, (token * 3 + 1) * 128 + 8, wrong)
    path.write_bytes(tasks)
    with pytest.raises(ValueError, match="coverage missing"):
        check_c16_tasks(tmp_path)


@pytest.mark.parametrize("case", ["c16:0:serving", "c16:0:fault:serving"])
@pytest.mark.parametrize("arm", ["port_off", "port"])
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
