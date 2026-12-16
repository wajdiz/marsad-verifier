"""The conventional workflow MARSAD is compared with: what a careful researcher writes in a notebook after exporting
labels from an annotation tool. pandas and scikit-learn, with the checks a competent notebook has:
  * predictions joined to labels on the id column, pandas merge(validate="one_to_one") (refuses duplicate ids)
  * the number of joined rows must equal the number of labels (catches missing and unknown ids)
  * accuracy and macro F1 from scikit-learn, its own table
It does not read the manifest, hashes, the snapshot line or a label schema, because a typical notebook does not; it
makes its own table, so faults in a reported table do not apply to it ("not applicable", never counted either way).
Baseline wins and ties are reported as they are.
  python3 -m validate.baseline <snapshot folder>       (exit 0 = scored, 1 = refused)
"""
import json, os, sys

APPLIES = {"fault.rounding": False, "fault.table": False, "fault.table_rehashed": False, "combo.shuffle+rounding": False}


def run(folder):
    import pandas as pd
    from sklearn.metrics import accuracy_score, f1_score
    man = json.load(open(os.path.join(folder, "manifest.json"), encoding="utf-8"))   # only to find the files
    lab = pd.read_csv(os.path.join(folder, "labels.csv"), dtype=str, keep_default_na=False)
    out = {}
    for m, f in man["models"].items():
        pr = pd.read_csv(os.path.join(folder, f), dtype=str, comment="#", keep_default_na=False)
        df = lab.merge(pr, on="id", how="inner", validate="one_to_one")
        if len(df) != len(lab):
            raise ValueError("%s: %d of %d labels have a prediction" % (m, len(df), len(lab)))
        out[m] = {"accuracy": float(accuracy_score(df["gold"], df["pred"])),
                  "macro_f1": float(f1_score(df["gold"], df["pred"], average="macro", zero_division=0)),
                  "errors": sorted(df.loc[df["gold"] != df["pred"], "id"].tolist(), key=lambda x: (len(x), x))}
    return out


if __name__ == "__main__":
    try:
        print(json.dumps(run(sys.argv[1]))); sys.exit(0)
    except Exception as e:
        print(json.dumps({"refused": "%s: %s" % (type(e).__name__, e)})); sys.exit(1)
