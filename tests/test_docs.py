import pytest

from shadow.paths import ARTIFACTS
from shadow.report import D, check, documents, render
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
