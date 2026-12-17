# Ranked SSD quality regression: diagnosis

## Established evidence

The current eight-page actual-Q consumer is not the previously qualified
sink/recent attention policy. The qualified corpus configuration used 128
historical pages; the experiment uses eight ranked pages, plus the 32-token
sink, the partial historical page and the current GPU-produced tail.
This is a 16-fold reduction in the configurable historical page budget.
It is not merely a different transport of the same attention inputs.

For documentation, literature and code, all first 105 candidate NLLs match the
qualified sink/recent report **exactly**. The first NLL difference is position
106 on all three corpora. For the corpus schedule (one prompt token followed
by width-eight teacher batches), that is the first batch with 105 committed
tokens: 13 full pages plus one token. Four sink pages plus eight ranked full
pages can no longer cover all 13 full pages. At the preceding batch, 97
committed tokens have only 12 full pages, which all fit.

This strongly localizes the regression onset to **first page omission**, not
the mere use of split command buffers. Prefix evidence:
`~/kv-cache-validation/ranked-diagnosis-prefix-evidence.json`.
This verifies per-position NLL equality, not a stored full-logit comparison
against the old qualified prefix.

Preload and index-only full-logit SHA256 match for all three completed
DFlash2 corpus pairs. Thus asynchronous cache warming is not the cause of
their numerical difference from the qualified consumer.

## Why actual-Q ranking is not exact attention selection

`native_ssd_slot.c:select_row` scores pages with
`dot(actual_query, mean_of_eight_keys)`, retaining the largest page means.
It does not compute the attention mass of those eight individual keys.
Mean cancellation can hide an important token. It also does not include the
relative-position score that the attention kernel subsequently adds. Beyond
the sink and partial page it does not guarantee a recent-token window.

The native CPU counterexample in `tests/ssd/test_ssd_ranking_failure_modes.py` constructs
a page containing one key with component 20 and seven with component -4,
so its mean is -1. Another page has all keys .5. With query component 8, the
native top-one selector picks the .5 page and omits **99.998601%** of the
full token-level softmax attention mass (dimension 128, zero positional bias).
This is a demonstrated failure mode of the actual C selector, not a measured
attention-mass percentage on the real model.

```
.venv/bin/python -m unittest tests.ssd.test_ssd_ranking_failure_modes
Ran 2 tests
OK
mean-key counterexample: selected=[8], omitted attention mass=0.99998601
```

## Controlled follow-up

`diagnose_ssd_ranked_quality.py` prepares two full-code-corpus ablations:
ranked top-16 and sink/recent top-eight, with no drafting or advisory reads.
They isolate budget sensitivity and selection policy while leaving target
arithmetic and weights unchanged. Run only after the existing serialized
qualification job completes; never overlap GPU jobs.

No promotion or quality recovery is claimed. Increasing budget may help but
does not make mean-key selection equivalent to dense attention. The safest
production fallback remains the previously qualified sink/recent policy.

## Completed fixed-budget qualification

The serialized qualification job completed successfully as a test run:
`~/kv-cache-validation/ranked-qualification-summary.json` records
`full_corpus_quality_passed=false`, `retrieval_passed=true`,
`promotion_allowed=false`, and `production_qualified=false`.
All documentation/literature/code pairs and both drafter retrieval pairs are
present. Passing the single 2048-token retrieval fixture does not override the
failed corpus gates or constitute a broad retrieval-suite qualification.
These results apply to the fixed eight-page ranked consumer, not the new
standalone adaptive/streaming components.
