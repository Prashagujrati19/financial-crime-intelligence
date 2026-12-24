import re

import pandas as pd
import pytest

from shadow.paths import ARTIFACTS, ROOT
from shadow.report import D, check, documents, example, render
from shadow.tune import GNN_SPACE, XGB_SPACE, draws


@pytest.mark.skipif(not (ARTIFACTS / "rolling.json").exists(), reason="run the pipeline first")
def test_documents_match_the_results_files():
    for path, text in documents().items():
        assert path.read_text(encoding="utf8") == text, f"{path.name} is stale: run python -m shadow.report"


def test_placeholders_format_values():
    assert render("[[x|.2f]] and [[pct(y)]] of [[n.a|,d]]", dict(x=0.5, y=0.257, pct=lambda v: f"{v:.0%}", n=type("N", (), {"a": 1234})))\
        == "0.50 and 26% of 1,234"


def test_search_starts_from_the_default_and_never_repeats():
    for space in (XGB_SPACE, GNN_SPACE):
        default = {k: v[0] for k, v in space.items()}
        c = draws(space, {**default, "unrelated": 1})
        assert c[0] == default and len(c) == 8 and len({tuple(x.items()) for x in c}) == 8
        assert all(x[k] in space[k] for x in c for k in space)
        assert draws(space, default) == c   # same seed, same candidates


def test_a_claim_the_results_no_longer_support_stops_the_documents():
    check(D(claims={"holds": True}))
    with pytest.raises(AssertionError, match="fell apart"):
        check(D(claims={"holds": True, "fell apart": False}))


def test_result_names_cannot_shadow_dict_methods():
    assert D(a=1).a == 1
    with pytest.raises(KeyError):
        D(clear=3)   # would read back as the dict method, and print as one in a document


def test_example_plan_counts_a_shared_payment_once():
    # account 0 is paid by 1 and 2; account 3 is paid by 2. Opening 0 already covers both of its payments.
    cand = pd.DataFrame(dict(a=[1, 2, 2], b=[0, 0, 3], p=[0.9, 0.8, 0.5], laundering=[1, 1, 0], usd=[100.0, 200.0, 300.0],
                             time=pd.to_datetime(["2022-09-09 10:00"] * 3), why=["payment size (+1.2); payment format (+0.4)"] * 3))
    acct = pd.DataFrame(dict(account=["A", "B", "C", "D"], hours=[1.0, 1.0, 1.0, 1.0]))
    ex = example(cand, acct, budget=2)
    assert (ex.account, ex.accounts, ex.found, ex.n_case) == ("A", 2, 2, 2)
    plan = ex.t_plan.splitlines()[2:]
    assert plan[0] == "| 1 | `A` | 1.0 | 2 | 1.7 | 2 |"
    assert plan[1].split(" | ")[3:] == ["1", "0.5", "0 |"]   # the second account adds only the payment not yet covered
    assert "from `B` | $100 | 09 Sep 10:00 | Laundering | payment size +1.2, payment format +0.4 |" in ex.t_case


def test_readme_images_exist():
    text = (ROOT / "docs" / "templates" / "README.md").read_text(encoding="utf8")
    images = re.findall(r'(?:src|srcset)="(docs/img/[^"]+)"', text)
    assert len(images) >= 14 and all((ROOT / i).exists() for i in images)


def test_readme_quotes_the_real_number_of_tests():
    text = (ROOT / "docs" / "templates" / "README.md").read_text(encoding="utf8")
    written = sum(len(re.findall(r"^def test_", f.read_text(encoding="utf8"), re.M)) for f in (ROOT / "tests").glob("test_*.py"))
    assert int(re.search(r"(\d+) passed", text).group(1)) == written
