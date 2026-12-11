# s6_train_audit 20261210_175023

status: done

## summary
```
{
 "part": 1,
 "items_answered": 481,
 "choices": {
  "A": 216,
  "B": 233,
  "neither": 4,
  "both": 28
 },
 "confidence_hist": {
  "1": 3,
  "2": 100,
  "3": 200,
  "4": 154,
  "5": 24
 },
 "conf_4_or_5": 178,
 "controls": "none listed by task",
 "score": "not computed by agent; user scores with judges/score_train_audit.py"
}
```

## notes
All 481 PART-1 items (T0000-T0480) answered once, in file order, one line each; verified no duplicates or gaps. Only class_definitions.csv and lines 1-481 of train_audit_items.jsonl were read (plus agentlog.py source to learn the logging API). No violations. Deviations: (1) reattach wrapper runctl.py used because Run() always creates a new folder; (2) items were read in batches of ~40 and their answers appended per item by script, not written strictly between reading items. Consistency rules applied throughout: drum-machine samples (TR-909, bent toy drum machine) -> 'both' for is-p vs is-e; faucets/sinks/flushes -> fx-o over fx-n; a single named animal -> fx-a, multi-species/habitat -> ss-n. Many items are genuinely ambiguous from text alone (confidence 1-2 on a large share); no accuracy claim is made.

## files
- artifacts/answer.py  sha256[:16]=882ea511c813cb29
- artifacts/audit_answers.jsonl  sha256[:16]=64103ec1536945aa
- artifacts/verification.json  sha256[:16]=be0343bc7ad5be09
- artifacts/view.py  sha256[:16]=fee9ffdf12ee461e
- class_notes.md  sha256[:16]=614576c28a01109d
- runctl.py  sha256[:16]=dd8a32e3225b9b4e
