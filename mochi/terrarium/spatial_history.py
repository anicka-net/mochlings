"""Passive spatial history: what physically happened where, for later rendering.

This module is an **observer**. It reads the audit snapshots the runtime already
produces and writes down physical events with an explicit provenance field. It
never chooses, rewards, gates, spawns, regrows or reseeds anything: it holds no
RNG, mutates no world or actor state, and is off unless a caller attaches one.

The design rule is that an event says *what happened, where, when and to whom*,
never what a creature intended. Categories are kept separate on purpose — actor
activity, resource availability, resource use, object movement, caretaker
activity and family events are different histories, and combining them into one
"how much this place matters" number would invent a claim the data cannot
support.

Boundedness: every structure is bounded, not only the event ring. Events live in a
fixed-size ring (`max_events`); cell aggregates live on a grid whose size is the
habitat divided by `cell`; routes are capped at `max_routes` with the lowest-count
pairs dropped first; actor identities are pruned to actors still present in the
world and hard-capped per cell; family events are remembered in a set pruned to the
runtime's own bounded event ring; and completed timeline windows live in a deque of
8. `dropped_events` records what the ring forgot, so a truncated window is visible
rather than silent.

Schema: ``mochi-spatial-history-v1`` (see :meth:`SpatialHistory.snapshot`).
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, Iterable, List, Optional, Tuple

HISTORY_SCHEMA = "mochi-spatial-history-v1"
DEFAULT_MAX_EVENTS = 4096
DEFAULT_CELL = 1.0
#: Distinct cell-to-cell routes kept. A 36x14 habitat has 504 cells, so the pair
#: space is 254k entries; without a cap a long world could accumulate all of them.
DEFAULT_MAX_ROUTES = 512
#: Hard safety cap on the actor identities remembered per cell. The recorder also
#: prunes identities of actors no longer present in the world, so this only fires
#: if a caller feeds it synthetic ids that never leave.
DEFAULT_MAX_ACTORS_PER_CELL = 32

# Free-moving decorative stimuli. The wandering mote drifts every frame and is not
# a world object a creature can manipulate, so it is ambience, not history.
AMBIENT_ENTITY_IDS = ("wandering_mote",)

# Event kinds. These are *physical* categories, not intentions.
ACTOR_ACTIVITY = "actor_activity"
RESOURCE_USE = "resource_use"
RESOURCE_AVAILABILITY = "resource_availability"
OBJECT_MOVEMENT = "object_movement"
CARETAKER_ACTIVITY = "caretaker_activity"
FAMILY_EVENT = "family_event"

EVENT_KINDS = (
    ACTOR_ACTIVITY,
    RESOURCE_USE,
    RESOURCE_AVAILABILITY,
    OBJECT_MOVEMENT,
    CARETAKER_ACTIVITY,
    FAMILY_EVENT,
)

# Aggregate categories kept as separate counters (never summed into one score).
GRID_COUNTERS = (
    "actor_decisions",
    "actor_still",
    "distinct_actors",
    "resource_use",
    "resource_availability",
    "object_arrivals",
    "object_departures",
    "caretaker",
    "family",
    "nutrition_consumed",
)


def _cell_of(position: Dict[str, float] | Tuple[float, float], cell: float) -> Tuple[int, int]:
    if isinstance(position, dict):
        x, y = float(position.get("x") or 0.0), float(position.get("y") or 0.0)
    else:
        x, y = float(position[0]), float(position[1])
    return int(math.floor(x / cell)), int(math.floor(y / cell))


def _centre(cell_xy: Tuple[int, int], cell: float) -> Tuple[float, float]:
    return (round((cell_xy[0] + 0.5) * cell, 4), round((cell_xy[1] + 0.5) * cell, 4))


class SpatialHistory:
    """Bounded, deterministic record of where physical events happened.

    Parameters
    ----------
    max_events:
        Ring-buffer size for the detailed event log. The aggregate grid keeps
        counting after the buffer is full; ``dropped_events`` records the loss.
    cell:
        Grid resolution in metres. Also the aggregation key for every query.
    """

    def __init__(self, *, max_events: int = DEFAULT_MAX_EVENTS,
                 cell: float = DEFAULT_CELL, max_routes: int = DEFAULT_MAX_ROUTES,
                 max_actors_per_cell: int = DEFAULT_MAX_ACTORS_PER_CELL) -> None:
        if max_events < 1:
            raise ValueError("max_events must be positive")
        if cell <= 0:
            raise ValueError("cell must be positive")
        if max_routes < 1:
            raise ValueError("max_routes must be positive")
        if max_actors_per_cell < 1:
            raise ValueError("max_actors_per_cell must be positive")
        self.max_events = int(max_events)
        self.max_routes = int(max_routes)
        self.max_actors_per_cell = int(max_actors_per_cell)
        self.cell = float(cell)
        self.events: deque = deque(maxlen=self.max_events)
        self.dropped_events = 0
        self.total_events = 0
        self._grid: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._routes: Dict[Tuple[Tuple[int, int], Tuple[int, int]], int] = {}
        self._last: Dict[str, Dict[str, Any]] = {}
        self._tick: Optional[int] = None
        self._epoch: Optional[int] = None
        self.first_tick: Optional[int] = None
        self.last_tick: Optional[int] = None
        # Family events live in the runtime's own bounded ring (24 entries), so
        # remembering which ids are already recorded is bounded too: the set is pruned
        # to what the ring still holds every frame. Identity, not tick, is the key,
        # because a runtime family event does not carry a tick of its own.
        self._family_seen: set = set()
        # Caretaker feeding is tracked by player sequence, not by list length: the
        # care-event list is a 24-entry ring buffer, so its length stops growing and
        # a count-based cursor would never see another event.
        self._caretaker_seq: Optional[int] = None
        self._feed_watermark: Optional[int] = None
        # Care events that carry no player sequence cannot be ordered against the
        # watermark, so they are deduped by their own identity instead. The set is
        # pruned to the runtime's 24-entry ring, so it stays bounded.
        self._caretaker_unsequenced: set = set()
        # Set by adopt(): the epoch whose existing history has already been adopted, so
        # the epoch-change branch does not clear the watermarks the session just set.
        self._adopted_epoch: Optional[int] = None

        # Completed windows (one per timeline epoch). Bounded: a reset starts a new
        # timeline and the old one is summarised, never merged into the new aggregate.
        self.windows: deque = deque(maxlen=8)

    # -- passive observation -------------------------------------------------

    def observe(self, audits: Dict[str, Dict[str, Any]],
                family_events: Optional[List[Dict[str, Any]]] = None,
                epoch: Optional[int] = None) -> None:
        """Record the physical events of the boundary these audits describe.

        `audits` is the runtime's own ``last_step_audits`` mapping. Each audit
        carries the *pre-action* world snapshot for one actor; the recorder uses
        the snapshot once per boundary (the first audit in actor order) and never
        writes back to it. `family_events` is the runtime's family event ring (it
        lives on the runtime, not in the world snapshot).

        A new timeline epoch (after a reset or a load) starts a fresh window: the
        old one is summarised into ``windows`` and its aggregate is cleared, so two
        timelines are never silently merged.
        """
        if not audits:
            return
        audit = audits[next(iter(audits))]
        tick = audit.get("tick")
        if tick is None:
            return
        if epoch is None:
            epoch = audit.get("timeline_epoch")
        if self._epoch is not None and epoch != self._epoch:
            self.windows.append({"epoch": self._epoch, "first_tick": self.first_tick,
                                 "last_tick": self.last_tick,
                                 "events_recorded": self.total_events,
                                 "events_dropped": self.dropped_events})
            self.events.clear()
            self.dropped_events = 0
            self.total_events = 0
            self._grid.clear()
            self._routes.clear()
            self._last.clear()
            self._entities = None
            # The previous timeline's executed actions must never be used to
            # attribute an entity change in the new timeline.
            self._last_executed = {}
            if self._adopted_epoch != epoch:
                # A window whose history the session has not adopted starts empty: the
                # previous window's events are gone with the aggregate, and nothing in
                # the new one has been seen yet.
                self._family_seen = set()
                self._caretaker_seq = None
                self._feed_watermark = None
            self._adopted_epoch = None
            self.first_tick = None
            self._tick = None
        self._epoch = epoch
        if self._tick is not None and tick <= self._tick:
            return  # stale frame: the boundary has not advanced
        world = audit.get("world_state") or {}
        entities = world.get("entities") or {}
        actors = world.get("actors") or {}
        executed = {}
        for actor_id, entry in audits.items():
            action = dict(entry.get("executed_action") or {})
            # A meal is what the body actually gained, not what the action was
            # called. Zero-gain eats must never be counted as resource use.
            action["nutrition_gained"] = float(
                (entry.get("outcome") or {}).get("nutrition_gained") or 0.0)
            executed[actor_id] = action

        if self.first_tick is None:
            self.first_tick = tick
        self.last_tick = tick

        # Entity changes observed between the previous boundary and this one are the
        # physical effects of the actions executed AT the previous boundary, so the
        # attribution must use the previous boundary's executed actions and the
        # event tick must be the previous boundary's tick.
        effect_tick = self._tick if self._tick is not None else tick
        previous_executed = getattr(self, "_last_executed", {}) or {}

        self._record_actors(tick, actors, executed)
        self._record_entity_changes(effect_tick, world, entities, previous_executed)
        self._last_executed = executed
        self._record_caretaker(tick, world)
        if family_events is not None:
            self._record_family(tick, world, family_events)
        # Pruning runs after every helper, and knows about the actors those helpers
        # named: a child delivered on this boundary is not in the pre-action actor
        # table yet, but the birth event names it, and it must not be pruned from the
        # cell it was born in.
        born = {event.get("child_id") for event in (family_events or [])
                if event.get("child_id")}
        self._prune_actor_tracking(actors, extra_live=born)
        self._tick = tick

    def _emit(self, tick: int, kind: str, position: Dict[str, float],
              actor_id: Optional[str] = None, subject_id: Optional[str] = None,
              **extra: Any) -> None:
        if kind not in EVENT_KINDS:
            raise ValueError(f"unknown history event kind {kind!r}")
        cell = _cell_of(position, self.cell)
        event = {"tick": int(tick), "epoch": self._epoch, "kind": kind,
                 "position": {"x": round(float(position["x"]), 4),
                              "y": round(float(position["y"]), 4)},
                 "cell": list(cell),
                 "actor_id": actor_id, "subject_id": subject_id}
        event.update(extra)
        self.events.append(event)
        self.total_events += 1
        if self.total_events > self.max_events:
            self.dropped_events += 1
        self._bump(cell, kind, actor_id, extra)

    def _bump(self, cell: Tuple[int, int], kind: str, actor_id: Optional[str],
              extra: Dict[str, Any]) -> None:
        slot = self._grid.setdefault(cell, {"cells": cell, "actors": set(),
                                            **{name: 0 for name in GRID_COUNTERS}})
        if kind == ACTOR_ACTIVITY:
            slot["actor_decisions"] += 1
            if extra.get("still"):
                slot["actor_still"] += 1
        elif kind == RESOURCE_USE:
            slot["resource_use"] += 1
            slot["nutrition_consumed"] = round(
                slot["nutrition_consumed"] + float(extra.get("nutrition") or 0.0), 6)
        elif kind == RESOURCE_AVAILABILITY:
            slot["resource_availability"] += 1
        elif kind == OBJECT_MOVEMENT:
            if extra.get("arrived"):
                slot["object_arrivals"] += 1
            if extra.get("departed"):
                slot["object_departures"] += 1
        elif kind == CARETAKER_ACTIVITY:
            slot["caretaker"] += 1
        elif kind == FAMILY_EVENT:
            slot["family"] += 1
        if actor_id and actor_id != "caretaker":
            slot["actors"].add(actor_id)
            if len(slot["actors"]) > self.max_actors_per_cell:
                # Safety cap only: live actors are pruned by _prune_actor_tracking,
                # so this cannot fire in a real world. Keep the lexicographically
                # smallest ids so the result is deterministic, and mark it.
                for dropped in sorted(slot["actors"])[self.max_actors_per_cell:]:
                    slot["actors"].discard(dropped)
                slot["actors_capped"] = True
            slot["distinct_actors"] = len(slot["actors"])

    def _prune_routes(self) -> None:
        """Keep the most-travelled routes when the pair space would grow without bound."""
        if len(self._routes) <= self.max_routes:
            return
        ordered = sorted(self._routes.items(), key=lambda item: (-item[1], item[0]))
        self._routes = dict(ordered[:self.max_routes])

    def _prune_actor_tracking(self, actors: Dict[str, Dict[str, Any]],
                              extra_live: Optional[set] = None) -> None:
        """Forget actor identities that are no longer in the world.

        Actor ids are minted at birth and persist while the actor exists, so pruning
        to the current world bounds both `_last` and every cell's identity set. A
        long lineage chain cannot grow these structures without limit.
        """
        live = set(actors) | set(extra_live or ())
        for actor_id in [key for key in self._last
                         if key != "__caretaker__" and key not in live]:
            del self._last[actor_id]
        for slot in self._grid.values():
            tracked = slot.get("actors") or set()
            for actor_id in [a for a in tracked if a != "caretaker" and a not in live]:
                tracked.discard(actor_id)
            slot["distinct_actors"] = len(tracked)

    #: Verbs that can physically move or remove a world object. Looking at an object
    #: or walking toward it is attention and locomotion; it must never be recorded as
    #: the cause of a movement, and a bystander's `look` must not make a real pusher
    #: ambiguous.
    MANIPULATIVE_VERBS = ("push",)

    @staticmethod
    def _actions_by_target(executed: Dict[str, Dict[str, Any]]
                           ) -> Dict[str, List[Dict[str, Any]]]:
        """Group the previous boundary's executed actions by target, with provenance."""
        by_target: Dict[str, List[Dict[str, Any]]] = {}
        for actor_id, action in executed.items():
            target = action.get("target_id")
            if not target:
                continue
            by_target.setdefault(target, []).append({
                "actor_id": actor_id,
                "verb": action.get("verb"),
                "status": action.get("status"),
                "source": action.get("source"),
                "nutrition_gained": float(action.get("nutrition_gained") or 0.0),
            })
        return by_target

    def _record_actors(self, tick: int, actors: Dict[str, Dict[str, Any]],
                       executed: Dict[str, Dict[str, Any]]) -> None:
        for actor_id in sorted(actors):
            state = actors[actor_id] or {}
            position = state.get("position") or {}
            action = executed.get(actor_id) or {}
            last = self._last.get(actor_id)
            here = _cell_of(position, self.cell)
            still = bool(last and last["cell"] == here)
            if last and last["cell"] != here:
                pair = (last["cell"], here)
                self._routes[pair] = self._routes.get(pair, 0) + 1
                self._prune_routes()
            self._emit(tick, ACTOR_ACTIVITY, position, actor_id=actor_id,
                       verb=action.get("verb"), target_id=action.get("target_id"),
                       status=action.get("status"), source=action.get("source"),
                       still=still, cell_changed=bool(last and last["cell"] != here))
            self._last[actor_id] = {"cell": here, "position": position}

    def _unseen_hand_feeds(self, world: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """Caretaker feeds that no earlier frame has explained yet, by entity id.

        `world["care_events"]` is a ring buffer holding *every* hand-feed still in
        memory, not just this frame's. Matching a feeding by entity id alone would
        therefore credit a creature's meal to a caretaker who fed a previous entity
        with the same id long ago, so only feeds at or after the watermark count, and
        consuming one moves the watermark past it.
        """
        feeds: Dict[str, Dict[str, Any]] = {}
        for event in world.get("care_events") or []:
            if str(event.get("kind") or "") != "hand_feed" or not event.get("entity_id"):
                continue
            seq = int(event.get("player_seq") or 0)
            if self._feed_watermark is not None and seq <= self._feed_watermark:
                continue
            feeds[str(event["entity_id"])] = event
        return feeds

    def _record_entity_changes(self, tick: int, world: Dict[str, Any],
                               entities: Dict[str, Dict[str, Any]],
                               executed: Dict[str, Dict[str, Any]]) -> None:
        """Attribute entity changes to the boundary whose actions caused them.

        A change seen between two audits is the effect of an action executed at the
        *earlier* boundary, so attribution must use that boundary's executed actions
        — and only those that actually succeeded and actually changed the body. An
        entity that disappeared is recorded as consumed only if exactly one actor's
        `eat` succeeded on it with a positive nutrition gain; if several did, the
        event is marked ambiguous with every candidate named; if none did, the
        disappearance is an object departure with an explicit cause, never a guessed
        eater.
        """
        previous = getattr(self, "_entities", None)
        if previous is None:
            self._entities = entities
            return
        by_target = self._actions_by_target(executed)
        hand_feeds = self._unseen_hand_feeds(world)

        for entity_id in sorted(set(previous) - set(entities)):
            if entity_id in AMBIENT_ENTITY_IDS:
                continue
            before = previous[entity_id]
            affordances = before.get("affordances") or {}
            position = before.get("position") or {}
            shape = before.get("shape")
            color = before.get("color")
            entity_type = before.get("entity_type")
            nutrition = float(affordances.get("nutrition") or 0.0)

            # A caretaker hand-feed consumes real food. It is a resource use, but it
            # is not the creature's action, so it is marked with its own source.
            feed = hand_feeds.get(entity_id)
            if feed is not None:
                self._emit(tick, RESOURCE_USE, position,
                           actor_id=feed.get("mochling_id"), subject_id=entity_id,
                           entity_type=entity_type, shape=shape, color=color,
                           nutrition=float(feed.get("nutrition") or nutrition),
                           source="caretaker", ambiguous=False)
                seq = int(feed.get("player_seq") or 0)
                self._feed_watermark = seq if self._feed_watermark is None \
                    else max(self._feed_watermark, seq)
                continue

            successes = [action for action in by_target.get(entity_id, [])
                         if action.get("status") == "success"]
            eaters = sorted({action["actor_id"] for action in successes
                             if action.get("verb") == "eat"
                             and float(action.get("nutrition_gained") or 0.0) > 0.0})
            if affordances.get("is_edible") and eaters:
                single = len(eaters) == 1
                chosen = next((action for action in successes
                               if action.get("verb") == "eat"
                               and action["actor_id"] == eaters[0]), {})
                gained = float(chosen.get("nutrition_gained") or 0.0) if single else nutrition
                self._emit(tick, RESOURCE_USE, position,
                           actor_id=eaters[0] if single else None,
                           subject_id=entity_id, entity_type=entity_type,
                           shape=shape, color=color,
                           nutrition=round(gained if gained > 0.0 else nutrition, 6),
                           source=chosen.get("source") if single else "ambiguous",
                           ambiguous=not single,
                           candidate_actors=eaters)
                continue

            # Not a successful meal: the entity left for another reason. Record what
            # was actually seen, and never invent an eater.
            movers = sorted({action["actor_id"] for action in successes
                             if action.get("verb") in self.MANIPULATIVE_VERBS})
            verb = next((action.get("verb") for action in successes
                         if action.get("verb") in self.MANIPULATIVE_VERBS), None)
            self._emit(tick, OBJECT_MOVEMENT, position,
                       actor_id=movers[0] if len(movers) == 1 else None,
                       subject_id=entity_id, departed=True, arrived=False,
                       entity_type=entity_type,
                       cause=str(verb) if verb else "unattributed",
                       ambiguous=len(movers) > 1,
                       candidate_actors=movers)

        for entity_id in sorted(set(entities) - set(previous)):
            after = entities[entity_id]
            if entity_id in AMBIENT_ENTITY_IDS:
                continue
            kind = (RESOURCE_AVAILABILITY if after.get("entity_type") == "food"
                    else OBJECT_MOVEMENT)
            self._emit(tick, kind, after.get("position") or {},
                       subject_id=entity_id,
                       entity_type=after.get("entity_type"),
                       nutrition=float((after.get("affordances") or {}).get("nutrition") or 0.0),
                       shape=after.get("shape"), color=after.get("color"),
                       arrived=True)

        for entity_id in sorted(set(entities) & set(previous)):
            if entity_id in AMBIENT_ENTITY_IDS:
                continue
            before_pos = previous[entity_id].get("position") or {}
            after_pos = entities[entity_id].get("position") or {}
            if (abs(float(before_pos.get("x") or 0) - float(after_pos.get("x") or 0)) <= 1e-6
                    and abs(float(before_pos.get("y") or 0) - float(after_pos.get("y") or 0)) <= 1e-6):
                continue
            successes = [action for action in by_target.get(entity_id, [])
                         if action.get("status") == "success"
                         and action.get("verb") in self.MANIPULATIVE_VERBS]
            movers = sorted({action["actor_id"] for action in successes})
            verb = next((action.get("verb") for action in successes), None)
            before_cell = _cell_of(before_pos, self.cell)
            after_cell = _cell_of(after_pos, self.cell)
            if before_cell != after_cell:
                # A departure counter without a second event: the move is one motion,
                # but it left one cell and entered another, and both must be visible.
                self._bump(before_cell, OBJECT_MOVEMENT, None, {"departed": True})
            self._emit(tick, OBJECT_MOVEMENT, after_pos,
                       actor_id=movers[0] if len(movers) == 1 else None,
                       subject_id=entity_id, arrived=True, moved_from=before_pos,
                       entity_type=entities[entity_id].get("entity_type"),
                       cause=str(verb) if verb else "unattributed",
                       ambiguous=len(movers) > 1,
                       candidate_actors=movers)
        self._entities = entities

    def _record_caretaker(self, tick: int, world: Dict[str, Any]) -> None:
        """Caretaker actions, tracked by player sequence rather than list length.

        The care-event list is a ring buffer capped at 24 entries, so its length
        stops growing after the 24th event; a count-based cursor would silently stop
        recording new caretaker actions at that point. The highest player sequence
        already seen is a stable cursor regardless of trimming.
        """
        caretaker = world.get("caretaker") or {}
        position = caretaker.get("position") or {}
        seq = caretaker.get("last_applied_player_seq")
        events = world.get("care_events") or []
        seen = self._caretaker_seq or 0
        highest = seen
        present = set()
        for event in events:
            raw = event.get("player_seq")
            if raw is None:
                # A hand-made or legacy event has no sequence to order against the
                # watermark. It must not look "already seen", so it is deduped by its
                # own identity, within the runtime's bounded event list.
                key = (event.get("kind"), event.get("entity_id"), event.get("tick"))
                present.add(key)
                if key in self._caretaker_unsequenced:
                    continue
                self._caretaker_unsequenced.add(key)
                event_seq = seq
            else:
                event_seq = int(raw)
                if event_seq <= seen:
                    continue
                highest = max(highest, event_seq)
            self._emit(tick, CARETAKER_ACTIVITY, position, actor_id="caretaker",
                       command=event.get("command") or event.get("kind"),
                       target_id=event.get("target_id") or event.get("entity_id"),
                       player_seq=event_seq)
        self._caretaker_unsequenced &= present
        if highest != seen:
            self._caretaker_seq = highest
        # Every feed still in the ring has now been accounted for: either its entity
        # disappeared in this frame and was attributed above, or it disappeared in an
        # earlier frame and is already history. Moving the attribution watermark past
        # it stops a stale feed from claiming a later creature meal on a reused id.
        if self._feed_watermark is None:
            self._feed_watermark = highest if highest else None
        elif highest and highest > self._feed_watermark:
            self._feed_watermark = highest

    def _record_family(self, tick: int, world: Dict[str, Any],
                       family_events: List[Dict[str, Any]]) -> None:
        """Family events, each recorded once and remembered inside a bounded set.

        `runtime.family.events` is a ring buffer (`FAMILY_EVENT_LIMIT`), so the set of
        ids already recorded can be pruned to what the ring still holds and stays
        bounded. Deduplication is by event identity, not by tick: a real family event
        carries `sim_time`, not `tick`, and keying on the frame's tick would re-record
        every event in the ring on every boundary for the rest of the timeline. An
        event that does carry a tick is recorded at that tick.
        """
        nest = world.get("nest_pos") or {"x": 0.0, "y": 0.0}
        present = {(event.get("id"), event.get("kind")) for event in family_events}
        for event in family_events:
            key = (event.get("id"), event.get("kind"))
            if key in self._family_seen:
                continue
            self._family_seen.add(key)
            event_tick = event.get("tick")
            position = event.get("position") or nest
            self._emit(int(event_tick) if event_tick is not None else tick,
                       FAMILY_EVENT, position,
                       actor_id=event.get("child_id"),
                       subject_id=event.get("id"),
                       family_kind=event.get("kind"),
                       parent_ids=list(event.get("parent_ids") or []))
        # Forget ids the ring has already dropped: bounded by the ring, not by history.
        self._family_seen &= present

    def adopt(self, world: Dict[str, Any],
              family_events: Optional[List[Dict[str, Any]]] = None,
              epoch: Optional[int] = None) -> None:
        """Treat the history a loaded world already carries as already seen.

        A loaded save (or a world rebuilt by a reset) arrives with the previous
        timeline's care events and family events still in memory. Recording them at
        the new window's first tick would invent events that happened before the
        window began, so the session calls this at load/reset time: the watermarks
        move past the existing history without emitting anything. Explicit is better
        than inferring it from an epoch change, because a command can add a *real*
        new event before the first boundary of the new window, and that event must
        not be swallowed.
        """
        events = list(family_events or [])
        self._family_seen = {(event.get("id"), event.get("kind")) for event in events}
        feeds = [int(event.get("player_seq") or 0)
                 for event in (world.get("care_events") or [])]
        seq = int((world.get("caretaker") or {}).get("last_applied_player_seq") or 0)
        highest = max(feeds + [seq]) if (feeds or seq) else None
        self._caretaker_seq = highest
        self._feed_watermark = highest
        self._adopted_epoch = epoch

    def seal(self, entities: Dict[str, Dict[str, Any]],
             world: Optional[Dict[str, Any]] = None) -> None:
        """Record the effects of the last boundary, for a dump written at shutdown.

        Audits carry the *pre-action* world snapshot, so the effects of the final
        boundary are only visible after it. Sealing records them once, attributed to
        the last observed boundary's executed actions, so a sidecar cannot silently
        omit the last meal or spawn of a session. Sealing twice is harmless: after the
        first seal the recorder's snapshot *is* the live world, so nothing looks
        changed.
        """
        if self._tick is None or not isinstance(entities, dict):
            return
        self._record_entity_changes(self._tick, world or {}, entities,
                                    getattr(self, "_last_executed", {}) or {})
        # The sealed boundary's actions have now been used once. If anything moves
        # before the next observation, no observed action caused it, and it must not
        # be attributed to that boundary a second time.
        self._last_executed = {}

    @property
    def epoch(self) -> Optional[int]:
        """Timeline epoch of the window currently held (not the session's)."""
        return self._epoch

    # -- renderer-facing queries --------------------------------------------

    def _cells(self, counter: str, minimum: int = 1) -> List[Dict[str, Any]]:
        rows = []
        for cell, slot in self._grid.items():
            if int(slot.get(counter) or 0) >= minimum:
                rows.append({"cell": list(cell), "centre": list(_centre(cell, self.cell)),
                             "count": int(slot[counter]),
                             "distinct_actors": int(slot["distinct_actors"])})
        rows.sort(key=lambda row: (-row["count"], row["cell"]))
        return rows

    def routes(self, minimum: int = 2) -> List[Dict[str, Any]]:
        """Observed cell-to-cell traversals (a route, not a path-finding plan)."""
        rows = [{"from_cell": list(a), "to_cell": list(b), "count": count}
                for (a, b), count in self._routes.items() if count >= minimum]
        rows.sort(key=lambda row: (-row["count"], row["from_cell"], row["to_cell"]))
        return rows

    def gathering(self, minimum_actors: int = 2, minimum_decisions: int = 5) -> List[Dict[str, Any]]:
        """Cells where several creatures actually spent time (observed, not social roles)."""
        rows = []
        for cell, slot in self._grid.items():
            if int(slot["distinct_actors"]) >= minimum_actors and \
                    int(slot["actor_decisions"]) >= minimum_decisions:
                rows.append({"cell": list(cell), "centre": list(_centre(cell, self.cell)),
                             "distinct_actors": int(slot["distinct_actors"]),
                             "actor_decisions": int(slot["actor_decisions"]),
                             "actors": sorted(slot["actors"])})
        rows.sort(key=lambda row: (-row["distinct_actors"], -row["actor_decisions"]))
        return rows

    def snapshot(self) -> Dict[str, Any]:
        """Renderer-independent data contract for later visual design.

        Every category is reported separately. Nothing here is a score, a role or
        an intention; a renderer decides how to show the histories, and this module
        never turns them into physics, food or survival rules.
        """
        return {
            "schema": HISTORY_SCHEMA,
            "grid": {"cell": self.cell},
            "window": {
                "epoch": self._epoch,
                "previous_windows": list(self.windows),
                "first_tick": self.first_tick,
                "last_tick": self.last_tick,
                "events_recorded": self.total_events,
                "events_retained": len(self.events),
                "events_dropped": self.dropped_events,
                "bounded": True,
                "max_events": self.max_events,
            },
            "categories": {
                "actor_activity": {
                    "description": "where bodies actually were; still counts decisions "
                                   "that did not change the grid cell",
                    "cells": self._cells("actor_decisions"),
                },
                "resource_availability": {
                    "description": "where a food entity appeared (spawn or regrowth)",
                    "cells": self._cells("resource_availability"),
                },
                "resource_use": {
                    "description": "where food was actually consumed by a creature",
                    "cells": self._cells("resource_use"),
                    "nutrition_consumed": round(
                        sum(float(slot["nutrition_consumed"]) for slot in self._grid.values()), 6),
                },
                "object_history": {
                    "description": "where objects arrived or left (moved, deposited, removed)",
                    "arrived": self._cells("object_arrivals"),
                    "departed": self._cells("object_departures"),
                },
                "caretaker_activity": {
                    "description": "where the caretaker actually acted",
                    "cells": self._cells("caretaker"),
                },
                "family": {
                    "description": "where family events were recorded",
                    "cells": self._cells("family"),
                },
            },
            "routes": self.routes(),
            "gathering": self.gathering(),
            "events": list(self.events),
        }

    def to_dict(self) -> Dict[str, Any]:
        """Compact persistable form (sidecar only; never part of the game save)."""
        return {
            "schema": HISTORY_SCHEMA,
            "cell": self.cell,
            "max_events": self.max_events,
            "events": list(self.events),
            "aggregate": self._grid_rows(),
            "routes": self.routes(minimum=1),
            "first_tick": self.first_tick,
            "last_tick": self.last_tick,
            "epoch": self._epoch,
            "total_events": self.total_events,
            "dropped_events": self.dropped_events,
        }

    def _grid_rows(self) -> List[Dict[str, Any]]:
        rows = []
        for cell, slot in sorted(self._grid.items()):
            row = {name: int(slot[name]) for name in GRID_COUNTERS if name != "nutrition_consumed"}
            row["nutrition_consumed"] = round(float(slot["nutrition_consumed"]), 6)
            row["cell"] = list(cell)
            row["actors"] = sorted(slot["actors"])
            rows.append(row)
        return rows


def events_of_kind(history: Iterable[Dict[str, Any]], kind: str) -> List[Dict[str, Any]]:
    """Filter an event stream by physical category (helper for renderers/tests)."""
    return [event for event in history if event.get("kind") == kind]
