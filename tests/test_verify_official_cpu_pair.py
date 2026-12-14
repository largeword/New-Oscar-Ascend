"""CPU-only checks for the Q1 comparison fixture. No SDK or device needed."""
import struct

import pytest

from tools.verify_official_cpu_pair import check_q1_tiles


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
