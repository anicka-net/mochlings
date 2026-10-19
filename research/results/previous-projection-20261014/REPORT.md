# Previous-word constrained projection

Completed frozenaf780c1 after the positive previous-only offline oracle. Fixed
ridge0.01 correction fits148 training queries to canonical previous-role
conditioning, orthogonal to158 protected queries/rank158. Current-word half and
all nonword states remain exact. No runtime query classifier or lookup is added.

Numerical MSE improves7.197033→1.457951, protected maximum drift1.062267e-6.
The predeclared numerical/rehearsal preflight gate PASSES. This fact is preserved.
However, teacher-forced contrast response fit drops8267→7621/8560, losing646 known
responses; rehearsal remains7905/7915. This stronger behavioral regression is the
reason not to advance this candidate to fresh scoring. No fresh fixture consumed,
extra optimization, alpha retuning or post-hoc relabeling of the proxy gate.

The executed source checks ordinary-loader state roundtrip,28 raw language losses,
24 motor cases and54 protected payload tensors. Candidate SHA is recorded in the
raw receipt and artifact manifest. These are source-run checks, not an additional
independent numerical solve. No accepted candidate or runtime change.
