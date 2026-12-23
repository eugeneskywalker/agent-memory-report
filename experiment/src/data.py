"""Раздельное чтение полей единственной истории NLU."""
import hashlib
import os
import re
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REV = "7ea066982b140a19337e17e60d45d4076e042faf"
URL = f"https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/resolve/{REV}/data/Test_Time_Learning-00000-of-00001.parquet"
SHA = "5338753be48f925d03318eed66117286e3489025fabe050a547bd086cd7d79c0"
SOURCE = "icl_nlu_8296shot_balance"
FILE = Path(os.getenv("MAB_DATA", "data/ttl.parquet"))
# Границы до склейки предложений по MemoryAgentBench 5380260, utils/eval_other_utils.py.
ENDS = [14014, 27246, 41546, 55889, 70185, 83659, 97544, 111844, 126065, 139794, 153563, 167739, 181828, 195972, 208560, 222438, 236538, 250522, 264537, 278634, 292798, 307029, 320841, 334495, 348593, 362262, 369249]


def column(name):
    """Проверка целостности файла до декодирования одного столбца."""
    if not FILE.exists():
        FILE.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=120) as r:
            raw = r.read()
        if hashlib.sha256(raw).hexdigest() != SHA:
            raise ValueError("Не совпадает SHA-256 датасета")
        FILE.write_bytes(raw)
    assert hashlib.sha256(FILE.read_bytes()).hexdigest() == SHA
    pf = pq.ParquetFile(FILE)
    names = pf.read(columns=["metadata.source"])["metadata"].combine_chunks().field("source").to_pylist()
    assert names.count(SOURCE) == 1
    return pf.read(columns=[name])[name][names.index(SOURCE)].as_py()


def history():
    """Включаем запись, когда её метка целиком доступна."""
    raw = column("context")
    rows = list(re.finditer(r"^([^\n]+)\nlabel: (\d+)$", raw, re.M))
    assert "\n\n".join(r[0] for r in rows) == raw and len(raw) == ENDS[-1]
    b = 1 + np.searchsorted(ENDS, [r.end() for r in rows])
    df = pd.DataFrame(dict(block=b, text=[r[1] for r in rows], y=[int(r[2]) for r in rows]))
    assert len(df) == 8296 and df.y.nunique() == 68
    return df
