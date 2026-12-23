"""Чтение и контроль разметки до доступа к вопросам."""
import json
from pathlib import Path

from data import history

df = history()
assert df.block.is_monotonic_increasing and df.groupby("y").size().eq(122).all()
assert df.text.nunique() == 7470
df[["block", "y"]].to_csv("data/feedback.csv", index=False)
Path("data/texts.jsonl").write_text("".join(json.dumps(x) + "\n" for x in df.text))
print("rows per block", df.groupby("block").size().to_list())
