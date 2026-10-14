# Existing speech-readout adaptation with residual retention — 2026-10-14

Adapting existing speech modules improves some cold answers but leaves full-dialogue gates unsatisfied. Neither added stage improves complete-episode performance over its saved initialization.

| Model | Fresh /240 | Complete /48 | Cold /240 | Warm /48 | Original /120 | Original complete /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved soft initialization | 207 | 25 | 223 | 48 | 120 | 24 |
| Word-only stage | 205 | 24 | 223 | 48 | 120 | 24 |
| Existing speech-readout stage | 208 | 24 | 226 | 48 | 120 | 24 |

Prospective3dd9b57; fresh70000–70047/22 phrasings now consumed. Both stages start from the identical saved soft-retention endpoint68562fa8..., rather than the original E3 checkpoint. Both use fresh AdamW, identical2,048-step schedules,7,915 rehearsal+8,098 counterbalanced contrasts, frozen feature caches and65,536 response presentations. This is4,096 cumulative model-training steps after the prior2,048 soft stage, not prior-AdamW-state continuation. No semantic-alignment objective is used.

Both share coefficient1.0 canonical word-conditioning MSE toward the soft initialization and coefficient1.0 speech-residual MSE toward frozen copies of its four small speech modules on all sampled valid reply+EOS tokens. The residual target is512-dimensional before vocabulary projection; no vocabulary-sized teacher cache or second ancestor model is needed. Live padding is excluded. The only matched factor is the trainable parameter set:65,536 word scalars versus141,632 existing speech scalars. Wordlr3e-4 in both; readoutlr3e-5, sensory/body final layers3e-4 in the treatment. Body first layer, language backbone, perception, memory and motor remain frozen. No model topology, parameter count or runtime operation is added.

Before either optimization, copied residual algebra and teacher values match the native decoder exactly. Augmented live/cache losses and gradients agree for rehearsal and contrasts: one trainable tensor in word, eight in readout. Frozen parameter counts130 and123 respectively remain exact. Both preserve28 raw language losses,24 matched motor cases and54 payload tensors. Independent endpoint checks reproduce15 serialized replies per arm, match unregularized nonempty live/cache losses and gradients, verify all frozen values, and verify actual AdamW stage2048 with CPU state. Full CPU420 passed, four existing expected failures,64.66s.

Word optimization124.012s; readout127.483s. Teacher-forced complete response+EOS fit: word7,902/7,915 rehearsal+7,873/8,098 contrasts (97.22%); readout7,905+7,918 (97.78%). Better fit does not establish broad generalization. Readout cold226/240 passes the aggregate threshold and every cold type reaches80% (hunger84% versus word72%). Fresh hunger56%, happened56.25% and why65.625% still fail; complete24/48 remains far below39. All original and warm gates pass. [Summary](summary.json) recomputes integer counts and gates from raw outcomes.

Cold why deliberately expects clarification, `Why what?`, rather than an explanation of a nonexistent previous answer. Thus aggregate cold/full differences are not a clean history ablation. A separate [faithful history diagnostic](../why-gold-replay-20261014/REPORT.md) reproduces32 word-stage baselines and replaces prior replies by source gold answers:18→21/32 explanation accuracy, three rescues/no harms. It does not eliminate most errors. Its inference overlaps readout generation after optimization and fixed-input benchmarking, so those generated timings are not isolated latency measurements. The matched fixed-input benchmark was completed beforehand.

A [generic conceptual Gemini advisory](../generic-transfer-advice-20261014/REPORT.md) completed and was checked locally; the submitted prompts contained no project source, transcripts, checkpoints, identifiers or exact measurements. The scratch working-directory name included a project abbreviation. The optional additional Codex reviewer was rejected by automatic approval review for potentially unauthorized provider credits and was not run or retried. There is no two-member committee consensus.

Parent/default/MCP/rollback unchanged. Reserved22000–22063 remains closed and hash-identical. All endpoints fail at least one required dialogue gate; no promotion. No GPU, direct paid API configuration, public publication or live-service change.
