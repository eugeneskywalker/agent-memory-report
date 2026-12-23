"""Изолированные стадии NLU. Запуск из нового каталога через этот файл."""
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUT = Path("results")
CPU, GPU = (os.getenv(k, sys.executable) for k in ("CPU","GPU"))
os.environ.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                  PYTHONPATH=str(ROOT/"src"), TOKENIZERS_PARALLELISM="false")
SOURCES = ["run.py","protocol.md","requirements.txt"] + sorted("src/"+p.name for p in (ROOT/"src").glob("*.py"))


def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def source():
    return {file:digest(ROOT/file) for file in SOURCES}


def model():
    path = Path(os.environ["MODEL"])
    keys = ["model.safetensors","config.json","tokenizer_config.json","tokenizer.json"]
    return {k:digest(path/k) for k in keys}


def check(stage, expected):
    path = OUT/(stage+".lock")
    if not expected or digest(path)!=expected:
        raise ValueError("Недействительный хеш "+stage)
    info = json.loads(path.read_text())
    if info["code"] != source() or info["stage"] != stage:
        raise ValueError("Изменены условия")
    for name, value in info["files"].items():
        if digest(name)!=value:
            raise ValueError("Изменён "+name)
    if info["previous"]:
        check("history" if stage=="blind" else "blind",info["previous"])
    return info


def record(stage, previous, **extra):
    files = [p for d in ("data","results") for p in sorted(Path(d).iterdir())
             if p.is_file() and p.suffix!=".lock" and p.name!="ttl.parquet"]
    info = dict(stage=stage, job=os.getenv("SLURM_JOB_ID"), utc=datetime.now(timezone.utc).isoformat(),
                code=source(),files={str(p):digest(p) for p in files},previous=previous,**extra)
    stamp = OUT/(stage+".lock")
    with stamp.open("x") as f:
        json.dump(info,f,indent=2)
    print(stage,digest(stamp),flush=True)
    return digest(stamp)


def script(python, name, *args):
    subprocess.run([python,"-u",str(ROOT/"src"/(name+".py")),*args],check=True)


def invoke(python, statement):
    subprocess.run([python,"-c",statement],check=True)


def history():
    Path("data").mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    if any(OUT.iterdir()) or any(p.name!="ttl.parquet" for p in Path("data").iterdir()):
        raise FileExistsError("Требуется пустой рабочий каталог")
    weights = model()
    script(CPU,"prepare")
    script(GPU,"check")
    script(GPU,"encode")
    script(CPU,"lexical")
    script(GPU,"pilot")
    invoke(CPU,"import measure; measure.history()")
    return record("history",None,model=weights)


def blind(expected, fixture=False):
    info = check("history",expected)
    if info["model"]!=model():
        raise ValueError("Изменился энкодер")
    with (OUT/"blind.start").open("x") as f:
        f.write(expected)
    if fixture:
        script(CPU,"fixture","fetch")
    else:
        invoke(CPU,"import query; query.fetch()")
    invoke(GPU,"import query; query.predict()")
    invoke(CPU,"import measure; measure.blind()")
    check("history",expected)
    return record("blind",expected,fixture=fixture)


def score(expected, fixture=False):
    info = check("blind",expected)
    if info["fixture"]!=fixture:
        raise ValueError("Режим не совпадает")
    with (OUT/"score.start").open("x") as f:
        f.write(expected)
    if fixture:
        script(CPU,"fixture","score")
    else:
        invoke(CPU,"import measure; measure.score()")
    check("blind",expected)
    return record("score",expected,fixture=fixture)


def rehearsal():
    h=history()
    b=blind(h,True)
    try:
        score("broken",True)
    except ValueError:
        assert not (OUT/"score.start").exists()
        print("wrong hash rejected before scoring")
    else:
        raise AssertionError("invalid digest passed")
    s=score(b,True)
    check("score",s)
    assert json.loads((OUT/"blind.json").read_text())["duplicates"]==100
    print("history-only fixture OK")


if __name__=="__main__":
    stages=dict(rehearsal=rehearsal,history=history,blind=blind,score=score)
    stages[sys.argv[1]](*sys.argv[2:])
