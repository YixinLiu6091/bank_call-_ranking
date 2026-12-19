import io
import json
import zipfile

import pandas as pd

from bankcall.data import add_timeline, check_timeline
from bankcall.download import _find_in_zip
from bankcall.macro import decode_jsonstat


def _toy(months, cpis):
    return pd.DataFrame({"month": months, "cons.price.idx": cpis})


def test_year_increments_when_month_goes_down():
    df = add_timeline(_toy(["nov", "dec", "mar", "mar", "apr"], [1, 2, 3, 3, 4]))
    assert df["period"].tolist() == ["2008-11", "2008-12", "2009-03", "2009-03", "2009-04"]
    assert df["month_index"].tolist() == [0, 1, 2, 2, 3]


def test_check_timeline_flags_varying_cpi():
    df = add_timeline(_toy(["may", "may", "nov"], [1.0, 2.0, 3.0]))
    problems = check_timeline(df)
    assert any("cons.price.idx" in p for p in problems)


def test_find_csv_in_nested_zip():
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("bank-additional/bank-additional-full.csv", "a;b\n1;2\n")
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr("bank-additional.zip", inner.getvalue())
    with zipfile.ZipFile(io.BytesIO(outer.getvalue())) as z:
        assert _find_in_zip(z, "bank-additional-full.csv") == b"a;b\n1;2\n"


def test_decode_jsonstat():
    payload = json.loads("""{
      "id": ["geo", "time"], "size": [1, 3],
      "dimension": {"geo": {"category": {"index": {"PT": 0}}},
                    "time": {"category": {"index": {"2008M01": 0, "2008M02": 1, "2008M03": 2}}}},
      "value": {"0": 7.9, "2": 8.1}
    }""")
    df = decode_jsonstat(payload)
    assert df["time"].tolist() == ["2008M01", "2008M03"]
    assert df["value"].tolist() == [7.9, 8.1]
