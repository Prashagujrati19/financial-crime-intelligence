import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = """
import fs from 'node:fs';
const { prepare, plan } = await import(process.argv[1]);
const d = JSON.parse(fs.readFileSync(process.argv[2])), m = prepare(d), out = [];
for (const goal of ['count', 'usd']) for (const B of [50, 100, 200, 400]) for (const k of ['overlap', 'value', 'risk']) {
  const r = plan(m, k, goal, B); out.push([goal, B, k, r.chosen.length, r.expected, r.found, r.hours]); }
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_browser_planner_matches_python_results():
    r = subprocess.run(["node", "--input-type=module", "-e", SCRIPT, (ROOT / "web" / "planner.js").as_uri(),
                        str(ROOT / "web" / "data.json")], capture_output=True, text=True, check=True)
    ref = {(c["goal"], c["budget"], c["plan"]): c for c in json.loads((ROOT / "artifacts" / "cases.json").read_text())}
    goals = {"count": "transactions", "usd": "capped USD"}
    plans = {"overlap": "greedy, overlap-aware", "value": "value per hour", "risk": "highest risk first"}
    rows = json.loads(r.stdout)
    assert len(rows) == 24
    for goal, budget, kind, n, expected, found, hours in rows:
        c = ref[goals[goal], budget, plans[kind]]
        assert n == c["accounts"] and hours <= budget + 1e-6, (goal, budget, kind)
        assert expected == pytest.approx(c["expected"], rel=1e-5) and found == pytest.approx(c["realised"], rel=1e-5)
