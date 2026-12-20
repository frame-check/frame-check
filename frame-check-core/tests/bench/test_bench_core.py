from pathlib import Path

import pytest
from frame_check_core.checker import Checker


@pytest.mark.benchmark
def test_long_benchmark():
    benchmark_file = Path(__file__).parent / "long_pandas.py"
    Checker.check(benchmark_file)


@pytest.mark.benchmark
def test_repeated_drops_on_wide_frame():
    columns = [f"col{i}" for i in range(1500)]
    source = f"import pandas as pd\ndf = pd.DataFrame(columns={columns!r})\n"
    source += "".join(f"df = df.drop(columns={col!r})\n" for col in columns[:200])
    checked = Checker.check(source)
    assert not checked.diagnostics
    assert checked.dfs["df"].order == tuple(columns[200:])
