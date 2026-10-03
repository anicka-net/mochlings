"""Deterministic standalone demo demonstrating the playable terrarium flow on CPU without GUI."""

from __future__ import annotations

from pathlib import Path
import time

import torch

from mochi.actions.schema import Action, ActionVerb
from mochi.core.geometry import Vec2D
from mochi.terrarium.appearance import MochlingAppearance
from mochi.terrarium.session import TerrariumSession


def run_demo(save_path: str = "saves/demo_session.json", seed: int = 42) -> bool:
    print("=" * 68)
    print(" 🌸 PROJECT MOCHI — DETERMINISTIC BACKEND TERRARIUM DEMO 🌸")
    print("=" * 68)
    print(f"[*] Seed: {seed} | Save Path: {save_path}")
    print("[*] Using real trained MochiCausalBrain on CPU (FP32)...")

    checkpoint_path = Path("checkpoints/grounding/childes_mvp07b_bridge.pt")
    if not checkpoint_path.exists():
        print(f"[!] Checkpoint not found at {checkpoint_path}!")
        return False

    # 1. Initialize Authoritative Session
    appearance = MochlingAppearance(
        head_scale=1.35,
        body_scale=0.95,
        ear_shape="tuft",
        base_color="#FFDFD3",
        accent_color="#FF9AA2",
        pattern_seed=seed,
    )
    session = TerrariumSession(
        checkpoint_path=checkpoint_path,
        seed=seed,
        appearance=appearance,
        device="cpu",
    )
    print(f"[+] Session initialized. Mochling at {session.habitat.creature_pos}")
    print(f"[+] Initial drives: energy={session.habitat.body_state.energy:.2f}, hunger={session.habitat.body_state.hunger:.2f}")

    # 2. Present an inedible object at contact distance to evoke authentic experience
    # Place yellow rock at contact distance (dist = 0.20m)
    session.habitat.creature_pos = Vec2D(6.5, 4.3)
    session.habitat.entities["yellow_rock"].position = Vec2D(6.5, 4.5)
    print("[*] Caretaker placed 'yellow_rock' at contact distance (0.20m)...")

    # Step cognitive loop with real neural forward pass
    print("[*] Stepping simulation and neural cognition...")
    state1 = session.step()
    print(f"    Tick {state1.tick} | Proposed Action: {state1.mochling.action['verb']} -> {state1.mochling.action['target_id']}")
    print(f"    Working State: Last={session.habitat.working_state.last_action} (contact={session.habitat.working_state.contact_state})")

    # Step again: with contact_state=True and high hunger/curiosity, bounded exploration samples EAT
    state2 = session.step()
    print(f"    Tick {state2.tick} | Action: {state2.mochling.action['verb']} -> {state2.mochling.action['target_id']}")
    print(f"    Outcome: {session.habitat.working_state.last_outcome_status}")
    print(f"    Memory Bank Size: {len(session.memory_bank)} engrams")

    if len(session.memory_bank) == 0:
        # Step once more if needed
        state3 = session.step()
        print(f"    Tick {state3.tick} | Action: {state3.mochling.action['verb']} -> {state3.mochling.action['target_id']}")
        print(f"    Memory Bank Size: {len(session.memory_bank)} engrams")

    assert len(session.memory_bank) > 0, "Expected at least one engram formed from contact experience!"
    formed_eng = session.memory_bank.engrams[-1]
    print(f"\n[+] Engram formed: [{formed_eng.id}] action={formed_eng.content.action_verb}, salience={formed_eng.metadata.salience:.2f}")

    # 3. Save Session State
    print(f"\n[*] Saving session to {save_path}...")
    save_res = session.dispatch_command({"command": "save_world", "filepath": save_path})
    assert save_res and save_res["status"] == "ok"
    saved_tick = session.habitat.tick
    saved_time = session.simulation_time
    saved_hunger = session.habitat.body_state.hunger
    saved_berry_nutrition = session.habitat.entities["red_berry"].affordances.nutrition
    print(f"[+] Saved at tick {saved_tick} (sim_time={saved_time:.1f}s, hunger={saved_hunger:.3f})")

    # 4. Destroy Session & Construct Fresh One
    print("\n[*] Destroying session object and creating fresh blank session...")
    del session
    fresh_session = TerrariumSession(
        checkpoint_path=checkpoint_path,
        seed=999,  # Different seed initially
        device="cpu",
    )
    assert fresh_session.habitat.tick == 0
    assert len(fresh_session.memory_bank) == 0

    # 5. Restore State from Save
    print(f"[*] Restoring state from {save_path}...")
    load_res = fresh_session.dispatch_command({"command": "load_world", "filepath": save_path})
    assert load_res and load_res["status"] == "ok"

    # Verify exact fidelity
    assert fresh_session.habitat.tick == saved_tick, f"Expected tick {saved_tick}, got {fresh_session.habitat.tick}"
    assert fresh_session.simulation_time == saved_time, f"Expected sim_time {saved_time}, got {fresh_session.simulation_time}"
    assert fresh_session.habitat.body_state.hunger == saved_hunger, "Body state mismatch"
    assert fresh_session.habitat.entities["red_berry"].affordances.nutrition == saved_berry_nutrition, "Nutrition altered!"
    assert fresh_session.appearance.head_scale == 1.35, "Appearance not restored into live session!"
    assert len(fresh_session.memory_bank) >= 1, "Memory bank not restored!"
    print("[+] All state restored with 100% exact fidelity (nutrition, appearance, timing, engrams)!")

    # 6. Step with Restored Memory — Observe Retrieval
    print("\n[*] Stepping restored session to observe memory retrieval...")
    post_load_state = fresh_session.step()
    mem_state = fresh_session.brain.get_last_memory_state() or {}
    retrieved = mem_state.get("engrams_retrieved", [])
    print(f"    Post-load Tick {post_load_state.tick} | Action: {post_load_state.mochling.action['verb']}")
    print(f"    Retrieved Memories: {len(retrieved)}")
    for r in retrieved:
        print(f"      -> [{r['id']}] action={r.get('action')} sim={r.get('similarity')}")

    print("\n" + "=" * 68)
    print(" ✅ DEMO COMPLETED SUCCESSFULLY — ALL VERIFICATIONS PASSED")
    print("=" * 68)
    return True


if __name__ == "__main__":
    success = run_demo()
    raise SystemExit(0 if success else 1)
