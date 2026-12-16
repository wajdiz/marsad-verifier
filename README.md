# MARSAD offline verifier

This repository accompanies the paper *MARSAD: An Integrated Multilingual NLP Workbench from Data Discovery to Reproducible Research* (ACL System Demonstrations). It holds the parts of MARSAD's evaluation that anyone can run without MARSAD.

## Check a results table

`marsad_verify.py` uses only the Python standard library. It recomputes accuracy, macro F1 and the wrong item ids from a snapshot folder and refuses to score when anything does not match.

```
python3 marsad_verify.py example/v1
python3 marsad_verify.py example/v2
```

Exit 0 means every number matches. Exit 1 prints the reasons for a refusal. Exit 2 means the folder could not be read. Edit any file in `example/v1` and run it again to see a refusal.

A snapshot folder holds `manifest.json` (snapshot id, label schema, SHA-256 of every file, source text fingerprint), `labels.csv`, one `predictions_<model>.csv` per model (first line `# snapshot: <id>`) and `table.json` (the reported table). The examples are a four-item bilingual fixture; the label change in v2 is contrived and exists only for testing.

## Replay the planted-fault experiment

```
pip install pandas scikit-learn
python3 run_faults.py
```

This applies 14 faults and 4 valid controls to clean copies of `v1` and checks each with three workflows:

- the MARSAD verifier,
- `validate/baseline.py`, a conventional pandas and scikit-learn notebook with a one-to-one join and a row count check,
- `validate/baseline_hardened.py`, the same notebook with the extra checks written by hand.

Expected output: the verifier and the hardened notebook detect 14 of 14 with no false alarm; the basic notebook detects 4 and passes 6 silently, and 4 faults about a reported table do not apply to it. Three further cases are listed as unsupported.

## Licence

MIT. See `LICENSE`.
