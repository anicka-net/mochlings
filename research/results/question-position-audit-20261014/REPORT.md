# Training wording and prefix position association — 2026-10-14

All34 new state/hunger/sleepiness phrasings in the corrected training data are each confined to one prefix index and one source-history variant. The11 need phrasings span all six indices and both variants. This identifies a corpus-design confound; its effect on measured failures remains untested.

The broader generator uses a fixed cyclic question order. Twelve questions per kind align exactly with six prefix indices times two source-history variants in every training world. Removing two unsuitable degree questions preserves this alignment for the surviving11 hunger and11 sleepiness questions. Source-history variants at index0 share empty actual history; the position association still holds there.

The audit reconstructs all5,538 new-row metadata records from frozen legitimate training episodes/transcripts and the original phrase plan. Question, previous question, target and kind match every archived broader row in order. Exact subset indices identify the5,361 retained new rows. No model generation or optimization occurs. [audit.json](audit.json) records the position sets; full token-prefix reconstruction is required before any subsequent data treatment.

The next discriminating test permutes existing current questions within each world/kind, preserving each question's world frequency, each row's target/observation/memories/prior history, all original contrasts and exact sampling schedules. Hash-ordered world ranks drive Latin rotations independently of simulation-family ordering. Existing warm Hi anchors stay fixed; rows with an unsuitable question anywhere in full prior history stay fixed to avoid revealing previously truncated unsuitable text after a shorter current question. This intervention adds no examples, runtime rules or model capacity.

The confound does not establish that the model uses this shortcut or explain all failures. The need category provides a control against a single-cause explanation. Future acceptance must use fresh worlds/questions under unchanged gates; consumed development examples remain excluded from training, and reserved scoring remains closed.
