"""Diagnostic for the S1 anomaly (protocol amendment A3): is the huge probability jump caused by
absolute slot position, or by the broken ascending-distance order?

S1 moves an entity's whole token (shape, colour, rel_x, rel_y, distance) to another absolute
position. That breaks the "slots are sorted by distance" invariant. This diagnostic separates them:

  A  reversed contents (cue + geometry travel together)      -> S1 as run
  B  reversed cues only, geometry left in place              -> position-only move
  C  cues in place, geometry reversed                        -> distance-only move

If C reproduces most of A's jump, the effect is the distance feature, not the absolute position.
Read-only diagnostic; not a declared arm, and no claim is made from it beyond explaining S1.
"""
import copy, gzip, json, statistics, sys
from pathlib import Path
import torch
sys.path.insert(0, "/tmp/wt-main")
from mochi.brain.causal import MochiCausalBrain
from mochi.checkpoints import resolve_checkpoint
from mochi.memory.engram import Engram, EngramContent, EngramMetadata
from mochi.perception.encoder import EncodedSensoryBatch

HERE = Path(__file__).resolve().parent; ARTIFACT_DIR = HERE.parent; CAP = ARTIFACT_DIR / "captures"
CKPT = "03b754aa1179c046b416e8acf701ab1e7caeda587c2a7877fa09e8b163d63abb"

def mk(p):
    t = lambda k, d: torch.tensor(p[k], dtype=d)
    return EncodedSensoryBatch(shape_ids=t("shape_ids", torch.long), color_ids=t("color_ids", torch.long),
        spatial_features=t("spatial_features", torch.float32), entity_mask=t("entity_mask", torch.bool),
        body_vector=t("body_vector", torch.float32), working_vector=t("working_vector", torch.float32),
        caretaker_vector=t("caretaker_vector", torch.float32), caretaker_mask=t("caretaker_mask", torch.bool),
        slot_to_entity_id=(p.get("slot_to_entity_id") or [[]])[0])

def engrams(memories):
    out = []
    for e in memories:
        c = e["content"]
        out.append(Engram(id=e["id"], key=list(e["key"]), content=EngramContent(
            perceptual_features=list(c["perceptual_features"]), body_state_before=dict(c["body_state_before"]),
            action_verb=c["action_verb"], outcome_delta=dict(c["outcome_delta"]),
            target_id=c.get("target_id"), social_context=c.get("social_context")),
            metadata=EngramMetadata(timestamp=0)))
    return out

def probs(brain, batch, memories):
    es = engrams(memories)
    emb, mm = brain.memory_projector.project_engrams([es], max_memories=4, device="cpu") if es else (None, None)
    ins, am, pos = brain.build_prefix_inputs(batch, memory_embeds=emb, memory_mask=mm)
    h = brain.model.base_model(inputs_embeds=ins, attention_mask=am, position_ids=pos).last_hidden_state
    q = brain.target_query_proj(h[:, -1, :]).unsqueeze(1)
    k = brain.target_entity_proj(h[:, 1:9, :])
    s = (q * k).sum(-1) / (brain.d_model ** 0.5)
    s = s.masked_fill(~batch.entity_mask, -1e9)
    return torch.softmax(torch.cat([brain.null_target_logit.expand(1, 1), s], dim=1)[0].detach(), -1).tolist()

def argmax(v): return max(range(len(v)), key=lambda i: v[i])

def main():
    brain = MochiCausalBrain("qyxu1994/instanton-childes-heavy", device="cpu", seed=1)
    brain.load_bridge_checkpoint(resolve_checkpoint(checkpoint_id="mvp-0.11", allow_download=False))
    assert (getattr(brain, "checkpoint_identity", {}) or {}).get("sha256") == CKPT
    rows = []
    for seed in (161, 163, 165, 168):
        caps = json.load(gzip.open(CAP / f"seed-{seed}-A.json.gz", "rt"))
        for cap in caps[:30]:
            base = cap["batch"]; slot_map = base["slot_to_entity_id"][0]; mask = base["entity_mask"][0]
            live = [s for s in range(8) if mask[s] and slot_map[s]]
            if len(live) < 3: continue
            mem = cap["memories"] or []
            A = copy.deepcopy(base); B = copy.deepcopy(base); C = copy.deepcopy(base)
            for src, dst in zip(live, reversed(live)):
                A["shape_ids"][0][dst] = base["shape_ids"][0][src]; A["color_ids"][0][dst] = base["color_ids"][0][src]
                A["spatial_features"][0][dst] = list(base["spatial_features"][0][src])
                B["shape_ids"][0][dst] = base["shape_ids"][0][src]; B["color_ids"][0][dst] = base["color_ids"][0][src]
                C["spatial_features"][0][dst] = list(base["spatial_features"][0][src])
            p_own = probs(brain, mk(base), mem); pa = probs(brain, mk(A), mem)
            pb = probs(brain, mk(B), mem); pc = probs(brain, mk(C), mem)
            rows.append({"own": argmax(p_own), "A": argmax(pa), "B": argmax(pb), "C": argmax(pc),
                         "own_p_at_A": p_own[argmax(pa)] if argmax(pa) else None,
                         "A_p_at_A": pa[argmax(pa)], "B_p_at_B": pb[argmax(pb)] if argmax(pb) else None,
                         "C_p_at_C": pc[argmax(pc)] if argmax(pc) else None,
                         "max_abs_own_A": max(abs(a-b) for a,b in zip(p_own,pa)),
                         "max_abs_own_B": max(abs(a-b) for a,b in zip(p_own,pb)),
                         "max_abs_own_C": max(abs(a-b) for a,b in zip(p_own,pc))})
    def med(k): return round(statistics.median(r[k] for r in rows if r[k] is not None), 5)
    out = {"rows": len(rows),
           "median_max_abs_delta_A_cues_plus_geometry": med("max_abs_own_A"),
           "median_max_abs_delta_B_cues_only": med("max_abs_own_B"),
           "median_max_abs_delta_C_geometry_only": med("max_abs_own_C"),
           "note": "Diagnostic for A3. Compares how much of S1's effect comes from the cue move, the geometry move, or both."}
    (ARTIFACT_DIR / "s1_diagnostic.json").write_text(json.dumps({"summary": out, "records": rows}, indent=1, sort_keys=True)+"\n")
    print(json.dumps(out, indent=1)); print("wrote", ARTIFACT_DIR / "s1_diagnostic.json")

if __name__ == "__main__":
    main()
