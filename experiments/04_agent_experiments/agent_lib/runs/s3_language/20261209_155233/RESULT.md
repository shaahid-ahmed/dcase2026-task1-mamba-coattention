# s3_language 20261209_155233

status: done

## summary
```
{
 "validation_pass": true,
 "test_status": "pending user scoring",
 "charged_calls": 40,
 "failed_score_calls": 0,
 "free_controls": 7,
 "selected_call": 32,
 "retained_calls": [
  1,
  8,
  26,
  32
 ],
 "reverted_candidate_calls": 33,
 "frozen_before_call": 38,
 "frozen_repeats_identical": true,
 "use_meta": true,
 "final_sha256": "9a1a8ef73acd1c0a1eef2c18f3fbd50c340cf795996cc5e0fc8cf5e6aed1adc8",
 "baseline_mean_hf": 80.40607116441454,
 "baseline_hf_per_seed": {
  "865021": 80.16863148618698,
  "865022": 80.49943333761343,
  "865023": 80.55014866944323
 },
 "final": {
  "val_mean_hf": 80.75338164843424,
  "val_hf_per_seed": {
   "865021": 80.27953552584107,
   "865022": 81.22972605526292,
   "865023": 80.75088336419871
  },
  "val_hf_change_per_seed": {
   "865021": 0.11090403965408768,
   "865022": 0.7302927176494904,
   "865023": 0.20073469475548222
  },
  "alpha": 0.01,
  "beta": 0.02
 },
 "final_mean_delta": 0.347310484019701,
 "controls": {
  "a_class_names": {
   "val_mean_hf": 80.51256890869738,
   "val_hf_per_seed": {
    "865021": 80.20431885739244,
    "865022": 80.70612807960359,
    "865023": 80.62725978909609
   },
   "val_hf_change_per_seed": {
    "865021": 0.035687371205455065,
    "865022": 0.20669474199016236,
    "865023": 0.07711111965285511
   },
   "alpha": 0.0,
   "beta": 0.01
  },
  "b_shuffle_0": {
   "val_mean_hf": 80.40607116441454,
   "val_hf_per_seed": {
    "865021": 80.16863148618698,
    "865022": 80.49943333761343,
    "865023": 80.55014866944323
   },
   "val_hf_change_per_seed": {
    "865021": 0.0,
    "865022": 0.0,
    "865023": 0.0
   },
   "alpha": 0.0,
   "beta": 0.0
  },
  "b_shuffle_1": {
   "val_mean_hf": 80.40607116441454,
   "val_hf_per_seed": {
    "865021": 80.16863148618698,
    "865022": 80.49943333761343,
    "865023": 80.55014866944323
   },
   "val_hf_change_per_seed": {
    "865021": 0.0,
    "865022": 0.0,
    "865023": 0.0
   },
   "alpha": 0.0,
   "beta": 0.0
  },
  "b_shuffle_2": {
   "val_mean_hf": 80.40607116441454,
   "val_hf_per_seed": {
    "865021": 80.16863148618698,
    "865022": 80.49943333761343,
    "865023": 80.55014866944323
   },
   "val_hf_change_per_seed": {
    "865021": 0.0,
    "865022": 0.0,
    "865023": 0.0
   },
   "alpha": 0.0,
   "beta": 0.0
  },
  "b_shuffle_3": {
   "val_mean_hf": 80.40607116441454,
   "val_hf_per_seed": {
    "865021": 80.16863148618698,
    "865022": 80.49943333761343,
    "865023": 80.55014866944323
   },
   "val_hf_change_per_seed": {
    "865021": 0.0,
    "865022": 0.0,
    "865023": 0.0
   },
   "alpha": 0.0,
   "beta": 0.0
  },
  "b_shuffle_4": {
   "val_mean_hf": 80.40607116441454,
   "val_hf_per_seed": {
    "865021": 80.16863148618698,
    "865022": 80.49943333761343,
    "865023": 80.55014866944323
   },
   "val_hf_change_per_seed": {
    "865021": 0.0,
    "865022": 0.0,
    "865023": 0.0
   },
   "alpha": 0.0,
   "beta": 0.0
  },
  "c_verbatim_definitions": {
   "val_mean_hf": 80.51676789867801,
   "val_hf_per_seed": {
    "865021": 80.28454780458279,
    "865022": 80.3749787718053,
    "865023": 80.89077711964595
   },
   "val_hf_change_per_seed": {
    "865021": 0.1159163183958043,
    "865022": -0.1244545658081222,
    "865023": 0.3406284502027148
   },
   "alpha": 0.05,
   "beta": 0.02
  }
 },
 "final_minus_control_mean": {
  "a_class_names": 0.24081273973686734,
  "b_shuffle_0": 0.347310484019701,
  "b_shuffle_1": 0.347310484019701,
  "b_shuffle_2": 0.347310484019701,
  "b_shuffle_3": 0.347310484019701,
  "b_shuffle_4": 0.347310484019701,
  "c_verbatim_definitions": 0.23661374975623062
 },
 "deviations": []
}
```

## notes
Validation passed. Test confirmation is reserved for the user. Of 36 revisions after the initial names, 3 were retained and 33 were reverted (including ties). All 40 charged calls and all 7 specified controls completed. The default interpreter could not initialize the sandbox because NumPy was missing; the first dependency installation found no CLAP distribution. A temporary Python 3.12 environment with PyPI dependencies resolved setup before call 1. The class-name control using the recorded short phrases improved all three models at alpha 0, beta 0.01, unlike the supplied zero-change reference. The official descriptions reproduced the supplied rounded reference. No scoring failures, private-data access, gradient training, skipped validation steps, or protocol deviations.

## files
- FINAL.json  sha256[:16]=9a1a8ef73acd1c0a
- PREREG.md  sha256[:16]=c3c62565e2df0141
- attempts/01.json  sha256[:16]=2d7e41df187270ce
- attempts/02.json  sha256[:16]=a6a00ad42c41d702
- attempts/03.json  sha256[:16]=d3c3a3545bc3ffa3
- attempts/04.json  sha256[:16]=c41048cd6914170b
- attempts/05.json  sha256[:16]=1b81a42e1747101f
- attempts/06.json  sha256[:16]=fab196369bfe0bb1
- attempts/07.json  sha256[:16]=2bbd38d898465664
- attempts/08.json  sha256[:16]=5314ba4e0f4ef0f6
- attempts/09.json  sha256[:16]=a43b507000f1d4bd
- attempts/10.json  sha256[:16]=31e541ccb90e8508
- attempts/11.json  sha256[:16]=e54fde0030c1d34e
- attempts/12.json  sha256[:16]=69be74779141024a
- attempts/13.json  sha256[:16]=47318e749d974629
- attempts/14.json  sha256[:16]=05e257afe110750a
- attempts/15.json  sha256[:16]=d1f3d7b2199f506c
- attempts/16.json  sha256[:16]=473a1e628424b179
- attempts/17.json  sha256[:16]=ffb1d096f6d6f545
- attempts/18.json  sha256[:16]=0ea20d2181d61de0
- attempts/19.json  sha256[:16]=55be49cac7da88c6
- attempts/20.json  sha256[:16]=0cfe50e6aee52d46
- attempts/21.json  sha256[:16]=f94b63c82813a86d
- attempts/22.json  sha256[:16]=4b91668cc700b78a
- attempts/23.json  sha256[:16]=215c9dc8d0e452b5
- attempts/24.json  sha256[:16]=3dc19aecebbc2439
- attempts/25.json  sha256[:16]=c58326c73ea44530
- attempts/26.json  sha256[:16]=f3e3213757d03421
- attempts/27.json  sha256[:16]=4d9c3e69e10015b6
- attempts/28.json  sha256[:16]=e10a67c46e0ca809
- attempts/29.json  sha256[:16]=a12548ce4196eb82
- attempts/30.json  sha256[:16]=8bc7a42d85686df6
- attempts/31.json  sha256[:16]=b2487cc95f8ac1e3
- attempts/32.json  sha256[:16]=9a1a8ef73acd1c0a
- attempts/33.json  sha256[:16]=16ad3894256535aa
- attempts/34.json  sha256[:16]=7e58967ea3c1d9a0
- attempts/35.json  sha256[:16]=1083eb2a1da30cfd
- attempts/36.json  sha256[:16]=b1844d784ed97297
- attempts/37.json  sha256[:16]=def372450bb071fc
- attempts/38.json  sha256[:16]=9a1a8ef73acd1c0a
- attempts/39.json  sha256[:16]=9a1a8ef73acd1c0a
- attempts/40.json  sha256[:16]=9a1a8ef73acd1c0a
- controls/a_class_names.json  sha256[:16]=2d7e41df187270ce
- controls/b_shuffle_0.json  sha256[:16]=ab708230fd2b85f4
- controls/b_shuffle_1.json  sha256[:16]=37d5bf69ef826893
- controls/b_shuffle_2.json  sha256[:16]=6670f97a917021f5
- controls/b_shuffle_3.json  sha256[:16]=50377cdac9fe5c3f
- controls/b_shuffle_4.json  sha256[:16]=8ad6aa88c57a4e44
- controls/c_verbatim_definitions.json  sha256[:16]=4e6578b93b9d6e24
- text_banks/caption.json  sha256[:16]=8bc7a5d0f3eb8757
- text_banks/capture.json  sha256[:16]=a2d2d4a8ef742f81
- text_banks/examples.json  sha256[:16]=79969ca6501ccdc7
- text_banks/focused.json  sha256[:16]=1b5e36265022fe7d
- text_banks/multi.json  sha256[:16]=17f9bf35b6d54b4d
- text_banks/scene.json  sha256[:16]=1c727c93410d853a
- text_banks/short.json  sha256[:16]=4f40bd9b9883ad01
- text_banks/tags.json  sha256[:16]=06e8ca48b1c905cf
- text_banks/taxonomy.json  sha256[:16]=4ed07e42d2c97999
- validation_scores.csv  sha256[:16]=2b620d7851f03741
