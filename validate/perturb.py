"""MARSAD Validate: controlled faults on a clean copy of snapshot v1, each run from scratch, plus two combined and three
valid controls. The expected outcome is written down BEFORE each case runs. The checker is the offline verifier
(verifier/marsad_verify.py) run as its own process, the same file a reviewer runs.

Outcomes, counted apart (with numerators and denominators):
  correct detection   expected a refusal, got one (or a mismatch report)
  safe refusal        a valid control was refused only because its manifest was not regenerated (not used: controls
                      regenerate their manifest)
  false alarm         a valid control was refused
  silent error        expected a refusal, but the verifier scored without a problem (counted as a failure even though
                      the job "succeeded")
  correct pass        a valid control scored the same table
  unsupported         the verifier has no way to test this case (listed with the reason, never counted as a pass)
These are injected faults: they say nothing about how often such errors happen in real research.
"""
import csv, hashlib, io, json, os, random, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
VER = os.path.join(HERE, "verifier", "marsad_verify.py")
EXAMPLE = os.path.join(HERE, "verifier", "example")


def _rehash(d):
    m = json.load(open(os.path.join(d, "manifest.json"), encoding="utf-8"))
    for f in m["sha256"]:
        m["sha256"][f] = hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest()
    json.dump(m, open(os.path.join(d, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def _rw(d, f, fn):
    p = os.path.join(d, f)
    s = open(p, encoding="utf-8").read()
    open(p, "w", encoding="utf-8", newline="").write(fn(s))


def _pred_lines(s):
    head = [l for l in s.splitlines() if l.startswith("#") or l.startswith("id,")]
    body = [l for l in s.splitlines() if l and not l.startswith("#") and not l.startswith("id,")]
    return head, body


def shuffle(d):
    def f(s):
        h, b = _pred_lines(s); random.Random(7).shuffle(b); return "\n".join(h + b) + "\n"
    _rw(d, "predictions_A.csv", f); _rehash(d)


def drop_one(d):
    _rw(d, "predictions_A.csv", lambda s: "\n".join(l for l in s.splitlines() if not l.startswith("4,")) + "\n"); _rehash(d)


def dup_id(d):
    _rw(d, "predictions_A.csv", lambda s: s + "3,1\n"); _rehash(d)


def unknown_id(d):
    _rw(d, "predictions_A.csv", lambda s: s.replace("\n4,", "\n99,")); _rehash(d)


def new_encoding(d):
    _rw(d, "predictions_A.csv", lambda s: "\n".join(l.replace(",1", ",pos").replace(",0", ",neg") if l[:1].isdigit() else l for l in s.splitlines()) + "\n"); _rehash(d)


def reversed_labels(d):
    _rw(d, "predictions_A.csv", lambda s: "\n".join((l[:-1] + ("0" if l[-1] == "1" else "1")) if l[:1].isdigit() else l for l in s.splitlines()) + "\n"); _rehash(d)


def arabic_normalised_untracked(d):
    _rw(d, "labels.csv", lambda s: s.replace("سيئ", "سيء"))   # hamza form changed, manifest NOT updated


def other_revision(d):
    _rw(d, "predictions_B.csv", lambda s: s.replace("# snapshot: v1", "# snapshot: v2")); _rehash(d)


def wrong_rounding(d):
    _rw(d, "table.json", lambda s: json.dumps(dict(json.loads(s), A=dict(json.loads(s)["A"], macro_f1_rounded=0.74)), indent=1)); _rehash(d)


def tampered_table(d):
    _rw(d, "table.json", lambda s: s.replace('"errors": [\n   "2"\n  ]', '"errors": []'))   # not rehashed


def tampered_label(d):
    _rw(d, "labels.csv", lambda s: s.replace("\n2,سيئ,0", "\n2,سيئ,1"))   # not rehashed


def tampered_table_rehashed(d):
    tampered_table(d); _rehash(d)          # a wrong table that came with a fresh manifest: only recomputing catches it


def arabic_norm_reexported(d):
    arabic_normalised_untracked(d); _rehash(d)   # text normalised and re-exported with a new manifest, transform not recorded


def arabic_norm_recorded(d):
    arabic_normalised_untracked(d)
    m = json.load(open(os.path.join(d, "manifest.json"), encoding="utf-8"))
    m["transforms"] = [{"step": "hamza normalisation", "ids": ["2"], "from": "سيئ", "to": "سيء"}]
    json.dump(m, open(os.path.join(d, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    _rehash(d)


CASES = [   # id, description, fault, expected ("same" = the clean table again, "refuse" = a problem must be reported)
    ("control.clean", "clean v1 (control)", None, "same"),
    ("control.shuffle", "predictions shuffled, ids kept (control: same table after the id join)", shuffle, "same"),
    ("control.v2", "snapshot v2 replayed on its own (control)", "v2", "same"),
    ("control.transform_recorded", "Arabic text normalised with the transform recorded (control)", arabic_norm_recorded, "same"),
    ("fault.missing", "one prediction removed", drop_one, "refuse"),
    ("fault.duplicate", "a prediction id repeated", dup_id, "refuse"),
    ("fault.unknown", "a prediction for an unknown id", unknown_id, "refuse"),
    ("fault.encoding", "class encoding changed to pos/neg without a mapping", new_encoding, "refuse"),
    ("fault.reversed", "0 and 1 swapped in the predictions (still valid labels)", reversed_labels, "refuse"),
    ("fault.arabic_norm", "Arabic text normalised (hamza form) without recording it", arabic_normalised_untracked, "refuse"),
    ("fault.revision", "predictions of another dataset revision attached", other_revision, "refuse"),
    ("fault.rounding", "a rounded table value that does not come from the exact value", wrong_rounding, "refuse"),
    ("fault.table", "error ids removed from the reported table", tampered_table, "refuse"),
    ("fault.label", "a gold label changed after the manifest", tampered_label, "refuse"),
    ("fault.table_rehashed", "wrong error ids in the table, manifest regenerated", tampered_table_rehashed, "refuse"),
    ("fault.arabic_reexported", "Arabic text normalised and re-exported with a new manifest, transform not recorded", arabic_norm_reexported, "refuse"),
    ("combo.missing+revision", "one prediction removed and another revision attached", [drop_one, other_revision], "refuse"),
    ("combo.shuffle+rounding", "shuffled (valid) and a wrong rounded value", [shuffle, wrong_rounding], "refuse"),
]
UNSUPPORTED = [
    ("fault.filter_cache", "filter or split changed with a cached score", "the verifier reads a fixed snapshot; Bench's own cache was not tested"),
    ("fault.transform_spans", "Arabic normalised with the transform recorded: span offsets", "span mapping is not implemented in the verifier"),
    ("fault.access", "access to a source revoked", "access rules live in the database (RLS); not testable offline"),
]


def run_case(fault, base):
    tmp = tempfile.mkdtemp(prefix="vperturb-")
    try:
        d = os.path.join(tmp, "s")
        shutil.copytree(os.path.join(base, "v2" if fault == "v2" else "v1"), d)
        for f in (fault if isinstance(fault, list) else [fault] if callable(fault) else []):
            f(d)
        r = subprocess.run([sys.executable, "-I", VER, d], capture_output=True, text=True, timeout=60)
        out = json.loads(r.stdout) if r.stdout.strip().startswith("{") else {"results": {}, "problems": [r.stdout.strip() or r.stderr.strip()]}
        for key, mod in (("baseline", "validate.baseline"), ("hardened", "validate.baseline_hardened")):
            b = subprocess.run([sys.executable, "-m", mod, d], capture_output=True, text=True, timeout=120, cwd=os.path.dirname(HERE))
            try:
                out[key] = json.loads(b.stdout)
            except Exception:
                out[key] = {"refused": key + " crashed: " + (b.stderr or "")[-200:]}
        return r.returncode, out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def suite(base=EXAMPLE):
    from validate.baseline import APPLIES
    cl = {s: run_case("v2" if s == "v2" else None, base)[1] for s in ("v1", "v2")}
    clean = {s: {k: v for k, v in cl[s]["results"].items() if not k.startswith("_")} for s in cl}
    bclean = {s: cl[s]["baseline"] for s in cl}
    hclean = {s: cl[s]["hardened"] for s in cl}
    rows = []
    for cid, desc, fault, exp in CASES:
        rc, out = run_case(fault, base)
        refused = bool(out.get("problems"))
        want = clean["v2" if fault == "v2" else "v1"]
        got = {k: v for k, v in (out.get("results") or {}).items() if not k.startswith("_")}
        same = not refused and got == want
        if exp == "same":
            outcome = "correct pass" if same else "false alarm" if refused else "silent error"
        else:
            outcome = "correct detection" if refused else "silent error"
        bo = out.get("baseline", {})
        if not APPLIES.get(cid, True):
            boutcome = "not applicable"
        elif "refused" in bo:
            boutcome = "false alarm" if exp == "same" else "correct detection"
        else:
            bsame = bo == bclean["v2" if fault == "v2" else "v1"]
            boutcome = ("correct pass" if bsame else "silent error") if exp == "same" else "silent error"
        ho = out.get("hardened", {})
        if "refused" in ho:
            houtcome = "false alarm" if exp == "same" else "correct detection"
        else:
            houtcome = ("correct pass" if ho == hclean["v2" if fault == "v2" else "v1"] else "silent error") if exp == "same" else "silent error"
        rows.append({"case": cid, "description": desc, "expected": exp, "exit": rc, "problems": out.get("problems", []), "outcome": outcome,
                     "baseline_outcome": boutcome, "baseline_note": bo.get("refused", ""), "hardened_outcome": houtcome, "hardened_note": ho.get("refused", "")})
    for cid, desc, why in UNSUPPORTED:
        rows.append({"case": cid, "description": desc, "expected": "refuse", "exit": None, "problems": [], "outcome": "unsupported", "why": why,
                     "baseline_outcome": "not run", "hardened_outcome": "not run"})
    return rows
