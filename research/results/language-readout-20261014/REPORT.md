# Offline language readout on consumed 74000 questions

Frozen e1df3c5; same prior fixed diagnostic and hyperparameters, with only the
22 consumed test strings changed. The existing body-coordinates intent_probe.py
was imported, PLAN/OUT set to this protocol/output, then main() called. Protocol:
research/tasks/language-readout-20261014.json. No controller training or runtime
change. No fresh dialogue acceptance claim.

Unique306 training query strings,11 annotated types, one weight per string.
Train-only L2 normalization/centering, dual ridge alpha1, prior intercept;
ten fixed label permutations per representation. Ancestor and every model state
remain exact. Offline labels are authored task-type annotations, not learned
semantic ground truth or hidden world affordances.

Embedding-mean:304/306 train,21/22 consumed queries; shuffled counts
1,1,5,1,2,1,1,2,0,5. The missed need query is predicted as tried. Both outcome
queries are correct. Contextual-mean:300/306 train,20/22 queries; shuffled
0,3,1,1,3,1,0,4,0,3. Misses one see→clarify and one happened→tried.

Thus current-query distinctions are mostly accessible in these features; this
does not establish decoder use, robust semantics, causal localization or a
backbone capacity ceiling. A query-type classifier is not installed in runtime.
The following separately frozen binding experiment tests continuous feature
interaction; an offline conditioning oracle isolates the word-conditioning path
without rewriting the actual language-model text/history.
