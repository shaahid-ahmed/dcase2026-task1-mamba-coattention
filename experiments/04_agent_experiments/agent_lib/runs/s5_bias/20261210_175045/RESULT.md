# s5_bias 20261210_175045

status: done

## summary
```
"FINAL = P06 (plug-in expected-hF1 bias with EM prior-corrected self soft labels). Validation lofo +0.307 hF1 (5/5 folds > 0; in-sample +0.454). Controls lofo: (a) -0.058, (b) shuffles -0.466..-0.673, (c) reference +0.244 (4/5). Passes all pre-registered validation criteria; margin over (c) +0.063 (ahead on 5/5 held-out folds). Test not scored by agent. 7/40 scoring calls used."
```

## notes
The gain over the reference is small (+0.06 points) and FINAL was the best of 5 programs scored on the same validation folds, so expect winner's-curse shrinkage on test. It is tied with P03 (simple frequency matching, +0.306). Theta selection is unstable across LOFO splits. What went wrong: LIB path had to be found by search; first driver launch failed on numpy (no call used); save_artifact SameFileError for PREREG.md (registered as a copy); two NameErrors in my helper scripts (freeze redone; call 7 result recovered from ledger, not re-scored). 'Before last 3 calls' interpreted as frozen with >=3 calls remaining (34 left). P03 kept by rule though its gain was a grid artefact. No forbidden files opened.

## files
- FINAL_program.py  sha256[:16]=be2d71b126503e7d
- RESULT.md  sha256[:16]=dd76d635b8b47764
- artifacts/PREREG.md  sha256[:16]=b2baca17e5d19301
- artifacts/RESULT.md  sha256[:16]=dd76d635b8b47764
- artifacts/cmd.py  sha256[:16]=27e2f3a4e2a1f8b1
- artifacts/controls.json  sha256[:16]=c54913684a5224ab
- artifacts/final_score.json  sha256[:16]=62c274f806d08a96
- artifacts/results.json  sha256[:16]=a6ada3d54dce151c
- artifacts/server.py  sha256[:16]=f24156405ab2e7d9
- artifacts/step.py  sha256[:16]=95b01ad1a259ec7d
- my_programs/p02_iter_match.py  sha256[:16]=2ad4937ac2f6b75d
- my_programs/p03_flat_match.py  sha256[:16]=2c04e56d1edfabe4
- my_programs/p04_plugin_hf1.py  sha256[:16]=9ec62fd6a8cb3fe3
- my_programs/p05_blend.py  sha256[:16]=4507e8929c898b72
- my_programs/p06_em_plugin.py  sha256[:16]=be2d71b126503e7d
- results.json  sha256[:16]=a6ada3d54dce151c
- tools_cmd.py  sha256[:16]=27e2f3a4e2a1f8b1
- tools_server.py  sha256[:16]=f24156405ab2e7d9
