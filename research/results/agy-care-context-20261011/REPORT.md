# agy delegated diagnostic pilot — 2026-10-11

Anna requested direct Gemini Flash CLI delegation, then the four-job plan.
Gemini3.8FlashMedium produced the diagnostic code through agy; Codex reviewed,
corrected the malformed diff's finalmaincall, applied it and executed the pilot.
Native tool-agent attempts did not complete: terminal permission denial returned
emptySUCCESS, and edit-onlyretry loopedwithoutedits. They are not successfuljobs.
Patch-only sourcebundle hadzero toolcalls and returned a132linehunk/133linefile.
Sessioninitmetadata verifiesgemini-3.8-flash-medium, not modelself-description.

Consumed diagnostic seed11201, layered_habitat, CPU2threads: care-v3feed/toy/touch
3/3 each;dialoguefeed/touch3/3,toy2/3. Onlyhello→Hi!toy failed; baselinehello
respondedHungry. Two checkpointcopies were SHAverified. At6realtoy-stage
observations eachwithactualcapturedcontextandemptycontext, all24rawverb/target
logitcomparisons betweenbrains arebit-identical wheninputsmatch, memoryprefix
explicitlyabsent. All33sharednon-speechcheckpointtensors match. This narrows the
regression toward changedinputhistory; it doesnotshowclosed-loopcareparity,
isolate anindividualword'seffect or establishgeneralization. No thresholds changed.

Run fromrepo with cachedancestor andactualbaseline/candidate files:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python -m mochi.experiments.terrarium_context_comparison \
  --baseline /path/to/care-v3.pt --candidate /path/to/dialogue.pt \
  --output /path/to/new-output-directory --seeds 11201
```

Fullinputs/traces/logits andtool-events retained locallyunder
runs/agy-plan-20261011/job1; compacthash-boundevidence inVALIDATION.json.
No training,externalteacher/judge,GPU,push/liveinterruption for the pilot itself.
The four-job implementation is ongoing; see research/tasks/agy-plan-20261011.md.
