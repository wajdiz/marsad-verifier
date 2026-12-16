"""A hardened notebook: the conventional notebook (validate/baseline.py) plus the extra checks a very careful researcher
can write by hand: file hashes against a manifest the researcher keeps, the label schema, the snapshot line on each
prediction file, the reported table recomputed and compared, and a fingerprint of the original texts. It shows what it
takes to get MARSAD's protection without MARSAD; the extra code is counted (EXTRA_LINES) for the paper.
  python3 -m validate.baseline_hardened <snapshot folder>       (exit 0 = scored, 1 = refused)
"""
import hashlib, json, os, sys
from validate.baseline import run as basic_run

# --- extra checks start (counted)
def extra_checks(folder):
    man = json.load(open(os.path.join(folder, "manifest.json"), encoding="utf-8"))
    for f, h in man["sha256"].items():
        if hashlib.sha256(open(os.path.join(folder, f), "rb").read()).hexdigest() != h:
            raise ValueError("hash mismatch: " + f)
    import pandas as pd
    lab = pd.read_csv(os.path.join(folder, "labels.csv"), dtype=str, keep_default_na=False)
    if not set(lab["gold"]) <= set(man["schema"]):
        raise ValueError("gold label outside the schema")
    src = "\n".join(i + "\t" + t for i, t in sorted(zip(lab["id"], lab["text"]), key=lambda x: (len(x[0]), x[0])))
    if man.get("source_text_sha256") and hashlib.sha256(src.encode()).hexdigest() != man["source_text_sha256"] and not man.get("transforms"):
        raise ValueError("texts changed without a recorded transform")
    for m, f in man["models"].items():
        first = open(os.path.join(folder, f), encoding="utf-8").readline().strip()
        if first != "# snapshot: " + man["snapshot"]:
            raise ValueError(m + ": predictions for another snapshot")
        pr = pd.read_csv(os.path.join(folder, f), dtype=str, comment="#", keep_default_na=False)
        if not set(pr["pred"]) <= set(man["schema"]):
            raise ValueError(m + ": predicted label outside the schema")
    return man


def compare_table(folder, out):
    t = json.load(open(os.path.join(folder, "table.json"), encoding="utf-8"))
    for m, r in out.items():
        for k in ("accuracy", "macro_f1"):
            if abs(float(t[m][k]) - r[k]) > 1e-6 or round(r[k], 3) != float(t[m][k + "_rounded"]):
                raise ValueError(m + ": reported " + k + " does not match")
        if [str(x) for x in t[m]["errors"]] != r["errors"]:
            raise ValueError(m + ": reported error ids do not match")
# --- extra checks end


def run(folder):
    extra_checks(folder)
    out = basic_run(folder)
    compare_table(folder, out)
    return out


def extra_lines():
    src = open(__file__, encoding="utf-8").read()
    body = src.split("# --- extra checks start (counted)")[1].split("# --- extra checks end")[0]
    return sum(1 for l in body.splitlines() if l.strip() and not l.strip().startswith("#"))


if __name__ == "__main__":
    try:
        print(json.dumps(run(sys.argv[1]))); sys.exit(0)
    except Exception as e:
        print(json.dumps({"refused": "%s: %s" % (type(e).__name__, e)})); sys.exit(1)
