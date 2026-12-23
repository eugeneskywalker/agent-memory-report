"""Репетиция на истории, без чтения полей теста."""
from pathlib import Path
from unittest.mock import patch
import sys

import data
import measure
import query

sample = data.history().tail(100)
fake = dict(questions=sample.text.tolist(), answers=sample.y.astype(str).tolist())
with patch.object(data, "column", side_effect=fake.__getitem__) as spy:
    if sys.argv[1]=="fetch":
        query.fetch()
        assert [c.args[0] for c in spy.call_args_list]==["questions"]
    else:
        measure.score()
        assert [c.args[0] for c in spy.call_args_list]==["answers"]
        assert (Path("results")/"scored.csv").is_file()
