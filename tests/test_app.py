from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "space" / "app.py"


@pytest.mark.skipif(not (APP.parent / "data" / "candidates.parquet").exists(), reason="run shadow.export_space first")
def test_dashboard_runs_and_planner_responds(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.syspath_prepend(str(APP.parent))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    before = at.metric[0].value
    at.slider[0].set_value(50).run()
    assert not at.exception and at.metric[0].value != before
    at.selectbox[0].select_index(1).run()
    at.selectbox[1].select_index(2).run()
    assert not at.exception
