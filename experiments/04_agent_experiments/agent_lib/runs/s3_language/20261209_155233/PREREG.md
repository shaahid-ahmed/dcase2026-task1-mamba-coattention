# s3_language pre-registration

Budget: 40 scoring calls, including failed calls. The seven specified control calls are free.

Pass on validation = FINAL raises hF1 on all 3 models and beats control (a), all 5 shuffles of control (b), and control (c) on mean val hF1. The user then scores FINAL once on test with judges/score_s3_test.py; the claim holds only if test hF1 also rises on all 3 models. Anything else is a null.
