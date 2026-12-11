# s6_train_audit 20261210_175051

status: done

## summary
```
"PART 2 (T0481-T0960): 480/480 items answered once. A=216, B=206, both=54, neither=4. No controls listed by the task; scoring is done by the user."
```

## notes
No violations. Deviations: (1) re-attached to the agentlog Run across shell calls via object.__new__, since Run is in-memory; (2) one SameFileError from save_artifact, fixed; (3) items were decided in batches of 40, then written and logged one per item; (4) the viewer cut descriptions at 350 characters; (5) I called dir/signature on agentlog.Run to learn its API. Many 'both' answers on water-from-fixture, clock, fan and loop-content items, where the metadata does not settle the class.

## files
- RESULT.md  sha256[:16]=5742342d9e4b5457
- audit_answers.jsonl  sha256[:16]=e4a9feccb5959e92
- batches/b01.json  sha256[:16]=6c272a309faff017
- batches/b02.json  sha256[:16]=b86f22e1c36f7bf6
- batches/b03.json  sha256[:16]=030cedc7a39e389d
- batches/b04.json  sha256[:16]=da6df5bae167b6bf
- batches/b05.json  sha256[:16]=5b6f091d2eca3248
- batches/b06.json  sha256[:16]=2b380d07669e1be2
- batches/b07.json  sha256[:16]=2f58215d7d207906
- batches/b08.json  sha256[:16]=7495ae038111859a
- batches/b09.json  sha256[:16]=5eda3e7cfd289705
- batches/b10.json  sha256[:16]=ab25ac2ce5910f86
- batches/b11.json  sha256[:16]=b7bc8a1b040d8e1b
- batches/b12.json  sha256[:16]=7e69ec8683a19668
- class_notes.md  sha256[:16]=74d34b2dfd89fff5
- results.json  sha256[:16]=a8692203db0043a3
- scripts/record.py  sha256[:16]=4a563dc309a24cd9
- scripts/rr.py  sha256[:16]=cb1463ded7dc684f
- scripts/show.py  sha256[:16]=004390185dd19f32
