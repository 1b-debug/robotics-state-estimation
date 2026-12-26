from io import StringIO

import pytest
from analysis.reproduce import design, write_rows, read_rows


def test_development_replay():
    plan, levels = design()
    plan["seeds"] = [51, 52]
    levels = levels[:1] + levels[-1:]
    f = StringIO()
    write_rows(f, plan, levels, plan["seeds"])
    rows = f.getvalue().splitlines(keepends=True)
    assert len(rows) == 5

    def read(lines):
        return read_rows(StringIO("".join(lines)), plan, levels)

    assert read(rows)["pairs"] == 4
    with pytest.raises(ValueError, match="重复"):
        read(rows + rows[1:2])
    with pytest.raises(ValueError, match="不全"):
        read(rows[:-1])
    rows[-1] = rows[-1].rsplit(",", 1)[0] + ",nan\n"
    with pytest.raises(ValueError, match="无效误差"):
        read(rows)
    rows[-1] = rows[-1].replace(",nan", ",failed")
    result = read(rows)
    assert result == {"planned": 4, "pairs": 3, "inference": None}
