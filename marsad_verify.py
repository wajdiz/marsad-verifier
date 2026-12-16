#!/usr/bin/env python3
"""marsad_verify: an offline check of a MARSAD results table. Standard library only; it imports nothing from MARSAD and
needs no server, so a reviewer can run it anywhere:   python3 marsad_verify.py example/v1

A snapshot folder holds:
  manifest.json      snapshot id, label schema (the allowed labels and their order), the SHA-256 of every file, the
                     model files, and the dataset revision the predictions must belong to
  labels.csv         id,text,gold          (the gold labels of this snapshot)
  predictions_<M>.csv  id,pred  + a first line "# snapshot: <id>" naming the snapshot the predictions were made for
  table.json         the table MARSAD reported: per model accuracy and macro F1 (exact fractions as text, or numbers),
                     rounded values as shown, error ids

It recomputes every number from labels and predictions and refuses to score when:
  a file's hash differs (tampering), an id is missing, repeated or unknown, a label is not in the schema (a swapped or
  new encoding), the predictions belong to another snapshot, or the reported table does not match (exact values, and
  rounded values must equal the exact value rounded), or the texts differ from the source snapshot's fingerprint
  (manifest "source_text_sha256": SHA-256 of "id<TAB>text" lines in id order) while no transform is recorded in
  manifest "transforms". Texts are compared as stored: no normalisation.
Exit 0 = everything matches, 1 = a mismatch or refusal (the reasons are printed), 2 = the folder cannot be read.
"""
import csv, hashlib, json, os, sys
from collections import Counter
from fractions import Fraction

VERSION = "marsad-verify-1"


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_csv(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        lines = [l for l in f.read().splitlines(True)]
    meta = {}
    while lines and lines[0].startswith("#"):
        k, _, v = lines.pop(0)[1:].partition(":")
        meta[k.strip()] = v.strip()
    return meta, list(csv.DictReader(lines))


def score(gold, pred, schema):
    n = len(gold)
    acc = Fraction(sum(1 for i in gold if gold[i] == pred[i]), n)
    f1 = []
    for c in schema:
        tp = sum(1 for i in gold if gold[i] == c and pred[i] == c)
        fp = sum(1 for i in gold if gold[i] != c and pred[i] == c)
        fn = sum(1 for i in gold if gold[i] == c and pred[i] != c)
        f1.append(Fraction(2 * tp, 2 * tp + fp + fn) if (2 * tp + fp + fn) else Fraction(0))
    per = {c: {"tp": sum(1 for i in gold if gold[i] == c and pred[i] == c), "gold": sum(1 for i in gold if gold[i] == c),
               "pred": sum(1 for i in gold if pred[i] == c), "f1": str(f)} for c, f in zip(schema, f1)}
    errs = sorted((i for i in gold if gold[i] != pred[i]), key=lambda x: (len(x), x))
    return {"accuracy": acc, "macro_f1": sum(f1, Fraction(0)) / len(f1), "errors": errs, "per_class": per, "n": n}


def text_digest(rows):
    return hashlib.sha256("\n".join(r["id"] + "\t" + r["text"] for r in sorted(rows, key=lambda r: (len(r["id"]), r["id"]))).encode("utf-8")).hexdigest()


def as_frac(v):
    return Fraction(str(v))


def verify(folder):
    problems, out = [], {}
    mp = os.path.join(folder, "manifest.json")
    if not os.path.isfile(mp):
        return None, ["no manifest.json in " + folder]
    man = json.load(open(mp, encoding="utf-8"))
    for f, h in man.get("sha256", {}).items():
        p = os.path.join(folder, f)
        if not os.path.isfile(p):
            problems.append("missing file %s" % f)
        elif sha(p) != h:
            problems.append("hash mismatch for %s (the file was changed after the manifest)" % f)
    schema = [str(x) for x in man["schema"]]
    _, lab = read_csv(os.path.join(folder, "labels.csv"))
    ids = [r["id"] for r in lab]
    dup = sorted(i for i, n in Counter(ids).items() if n > 1)
    if dup:
        problems.append("duplicate ids in labels: %s" % ", ".join(dup))
    gold = {r["id"]: r["gold"] for r in lab}
    src = man.get("source_text_sha256")
    if src:
        now = text_digest(lab)
        if now != src and not man.get("transforms"):
            problems.append("texts differ from the source snapshot and no transform is recorded (keep the original text, or list the transform in the manifest)")
        elif now != src:
            out["_transforms"] = man["transforms"]
    bad = sorted({v for v in gold.values() if v not in schema})
    if bad:
        problems.append("gold labels outside the schema %s: %s" % (schema, ", ".join(bad)))
    table = json.load(open(os.path.join(folder, "table.json"), encoding="utf-8")) if os.path.isfile(os.path.join(folder, "table.json")) else None
    for model, fname in man["models"].items():
        meta, rows = read_csv(os.path.join(folder, fname))
        if meta.get("snapshot") != man["snapshot"]:
            problems.append("%s: predictions are for snapshot %r, this is %r" % (model, meta.get("snapshot"), man["snapshot"])); continue
        pids = [r["id"] for r in rows]
        pd = sorted(i for i, n in Counter(pids).items() if n > 1); unk = sorted(set(pids) - set(gold)); miss = sorted(set(gold) - set(pids))
        for what, ks in (("duplicate ids", pd), ("unknown ids", unk), ("missing predictions for ids", miss)):
            if ks:
                problems.append("%s: %s %s" % (model, what, ", ".join(ks)))
        pred = {r["id"]: r["pred"] for r in rows}
        badp = sorted({v for v in pred.values() if v not in schema})
        if badp:
            problems.append("%s: predicted labels outside the schema %s: %s (map the encoding explicitly)" % (model, schema, ", ".join(badp)))
        if pd or unk or miss or badp or dup or bad:
            continue                                     # incomplete or ambiguous: no score at all
        s = score(gold, pred, schema)
        out[model] = {"accuracy": str(s["accuracy"]), "macro_f1": str(s["macro_f1"]), "errors": s["errors"], "per_class": s["per_class"], "n": s["n"]}
        if table is not None:
            t = table.get(model)
            if t is None:
                problems.append("%s: not in the reported table" % model); continue
            for k in ("accuracy", "macro_f1"):
                if as_frac(t[k]) != s[k] and abs(float(t[k]) - float(s[k])) > 1e-6:
                    problems.append("%s: reported %s %s, recomputed %s" % (model, k, t[k], s[k]))
                r = t.get(k + "_rounded")
                if r is not None:
                    d = len(str(r).split(".")[1]) if "." in str(r) else 0
                    if round(float(s[k]), d) != float(r):
                        problems.append("%s: rounded %s %s does not come from %s" % (model, k, r, s[k]))
            if [str(x) for x in t.get("errors", [])] != s["errors"]:
                problems.append("%s: reported error ids %s, recomputed %s" % (model, t.get("errors"), s["errors"]))
    return out, problems


def main(argv):
    if len(argv) < 2:
        print(__doc__); return 2
    try:
        res, problems = verify(argv[1])
    except (OSError, KeyError, ValueError) as e:
        print("cannot read %s: %s" % (argv[1], e)); return 2
    if res is None:
        print(problems[0]); return 2
    print(json.dumps({"verifier": VERSION, "folder": argv[1], "results": res, "problems": problems}, ensure_ascii=False, indent=1))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
