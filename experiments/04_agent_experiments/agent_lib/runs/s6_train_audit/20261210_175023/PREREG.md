# PREREG: s6_train_audit, PART 1

Agent: claude-opus-5-5, effort high. Written 2026-12-10, before any judgment was made.

## Scope
PART: 1 (the file has 961 items; PART 1 is lines 1-481 = items T0000 to T0480, 481 items. Only those items are answered.)

## Files that may be opened
- LIB/audit_inputs/train_audit_items.jsonl (only lines 1-481 are used for judgments)
- LIB/audit_inputs/class_definitions.csv
- LIB/agentlog.py (the logging helper named in the instructions; read only to call it)

## PRE-REGISTERED CRITERIA (copied verbatim from the task)
This task has no pass/fail for you. It is scored by the user with judges/score_train_audit.py against a key you cannot see. Required for a valid run: every item of your PART answered once, one line each, no use of files other than the two listed.

## Budget
Budget: none, but answer each item once; do not revise earlier answers. If you change your mind about a rule midway, log kind="note" and apply the new rule only to later items.

## Controls
The task lists no controls.

## Answer format
One line per item in audit_answers.jsonl: {"item", "choice" in {A,B,both,neither}, "confidence" 1-5, "reason"}; confidence 4-5 only when the metadata words clearly name what the sound is.
