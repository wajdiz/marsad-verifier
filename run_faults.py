#!/usr/bin/env python3
"""Replays the planted-fault experiment of the MARSAD demo paper: 14 faults and 4 valid controls on snapshot v1, each
checked by the offline verifier, the basic notebook and the hardened notebook. Needs pandas and scikit-learn for the
two notebooks (the verifier itself needs only the standard library).   python3 run_faults.py"""
import collections, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from validate import perturb

rows = perturb.suite()
w = max(len(r["case"]) for r in rows)
print(f"{'case':<{w}}  {'MARSAD verifier':<18} {'basic notebook':<18} hardened notebook")
for r in rows:
    print(f"{r['case']:<{w}}  {r['outcome']:<18} {r.get('baseline_outcome',''):<18} {r.get('hardened_outcome','')}")
for k, name in (("outcome", "MARSAD verifier"), ("baseline_outcome", "basic notebook"), ("hardened_outcome", "hardened notebook")):
    print(name + ":", dict(collections.Counter(r.get(k) for r in rows)))
