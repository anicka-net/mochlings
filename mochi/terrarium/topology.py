"""Deterministic 2D layered habitat topology and surface navigation for Project Mochi.

Provides the authoritative physical substrate for multi-level side-view habitats,
including surfaces, gentle connectors/ramps, zones, and continuous surface routing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

from mochi.core.geometry import Vec2D


@dataclass(frozen=True)
class HabitatZone:
    """A semantic place in the habitat (used for world layout and visual identity)."""

    id: str
    name: str
    level: int  # 0: lower, 1: middle, 2: upper
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    description: str = ""

    def contains(self, pos: Vec2D) -> bool:
        return self.x_min <= pos.x <= self.x_max and self.y_min <= pos.y <= self.y_max

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class HabitatSurface:
    """A physical walkable surface in the habitat (flat floor, ledge, or sloped ramp)."""

    id: str
    x_start: float
    x_end: float
    y_start: float
    y_end: float
    level: int  # 0: lower, 1: middle, 2: upper
    zone_id: str
    is_ramp: bool = False

    def __post_init__(self) -> None:
        if self.x_start > self.x_end:
            # Ensure x_start <= x_end
            self.x_start, self.x_end = self.x_end, self.x_start
            self.y_start, self.y_end = self.y_end, self.y_start

    @property
    def length(self) -> float:
        dx = self.x_end - self.x_start
        dy = self.y_end - self.y_start
        return math.sqrt(dx * dx + dy * dy)

    def contains_x(self, x: float, margin: float = 0.05) -> bool:
        return (self.x_start - margin) <= x <= (self.x_end + margin)

    def get_y_at(self, x: float) -> float:
        """Linear interpolate y along surface for a given x."""
        if abs(self.x_end - self.x_start) < 1e-6:
            return self.y_start
        t = (x - self.x_start) / (self.x_end - self.x_start)
        t = max(0.0, min(1.0, t))
        return self.y_start + t * (self.y_end - self.y_start)

    def clamp_x(self, x: float) -> float:
        return max(self.x_start, min(self.x_end, x))

    def project_point(self, point: Vec2D) -> Vec2D:
        """Project a 2D point onto this surface segment."""
        cx = self.clamp_x(point.x)
        cy = self.get_y_at(cx)
        return Vec2D(cx, cy)

    def distance_to_point(self, point: Vec2D) -> float:
        proj = self.project_point(point)
        return point.distance_to(proj)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "x_start": self.x_start,
            "x_end": self.x_end,
            "y_start": self.y_start,
            "y_end": self.y_end,
            "level": self.level,
            "zone_id": self.zone_id,
            "is_ramp": self.is_ramp,
        }


@dataclass(frozen=True)
class HabitatConnector:
    """A traversable junction connecting two adjacent surfaces."""

    id: str
    surface_a_id: str
    surface_b_id: str
    junction_x: float
    junction_y: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HabitatTopology:
    """Authoritative topology graph representing the physical structure of a layered habitat."""

    def __init__(
        self,
        width: float = 36.0,
        height: float = 14.0,
        surfaces: Optional[List[HabitatSurface]] = None,
        connectors: Optional[List[HabitatConnector]] = None,
        zones: Optional[List[HabitatZone]] = None,
    ) -> None:
        self.width = width
        self.height = height
        self.surfaces: Dict[str, HabitatSurface] = {s.id: s for s in (surfaces or [])}
        self.connectors: List[HabitatConnector] = list(connectors or [])
        self.zones: Dict[str, HabitatZone] = {z.id: z for z in (zones or [])}
        self._build_adjacency_graph()

    def _build_adjacency_graph(self) -> None:
        """Build bidirectional surface adjacency graph for navigation."""
        self.adj: Dict[str, List[Tuple[str, Vec2D]]] = {s_id: [] for s_id in self.surfaces}
        for conn in self.connectors:
            pos = Vec2D(conn.junction_x, conn.junction_y)
            if conn.surface_a_id in self.adj and conn.surface_b_id in self.adj:
                self.adj[conn.surface_a_id].append((conn.surface_b_id, pos))
                self.adj[conn.surface_b_id].append((conn.surface_a_id, pos))

    def get_surface(self, surface_id: str) -> Optional[HabitatSurface]:
        return self.surfaces.get(surface_id)

    def has_line_of_sight(self, origin: Vec2D, target: Vec2D) -> bool:
        """Return False if a solid flat terrace lies strictly between origin's eye and target.

        Ramps are open sloped walkways and do not occlude vision. Entities on
        the same terrace or visible around the edge of a shelf remain visible.
        """
        p0_x, p0_y = origin.x, origin.y - 0.5
        p1_x, p1_y = target.x, target.y - 0.3
        dy = p1_y - p0_y
        if abs(dy) < 0.8:
            return True
        y_lo = min(p0_y, p1_y) + 0.15
        y_hi = max(p0_y, p1_y) - 0.15
        for surf in self.surfaces.values():
            if surf.is_ramp:
                continue
            sy = 0.5 * (surf.y_start + surf.y_end)
            if y_lo < sy < y_hi:
                t = (sy - p0_y) / dy
                ix = p0_x + t * (p1_x - p0_x)
                if (surf.x_start + 0.15) <= ix <= (surf.x_end - 0.15):
                    return False
        return True

    def find_surface_at(self, pos: Vec2D, max_dist: float = 3.5) -> Optional[HabitatSurface]:
        """Find the most appropriate surface for an entity at pos."""
        # 1. Filter surfaces whose x-span contains pos.x
        candidates = [s for s in self.surfaces.values() if s.contains_x(pos.x, margin=0.5)]
        if not candidates:
            # Fall back to any closest surface
            candidates = list(self.surfaces.values())
        if not candidates:
            return None

        # Sort by vertical proximity (favor surfaces beneath or near pos)
        def _surface_distance(surf: HabitatSurface) -> float:
            proj = surf.project_point(pos)
            dx = abs(pos.x - proj.x)
            dy = pos.y - proj.y  # positive if pos is below surf, negative if pos is above surf
            # Prefer surfaces directly below the point (support surfaces)
            return dx * 1.5 + abs(dy)

        candidates.sort(key=_surface_distance)
        best = candidates[0]
        if best.distance_to_point(pos) <= max_dist:
            return best
        return best

    def settle_position(self, pos: Vec2D) -> Vec2D:
        """Snap a position onto a valid habitat surface (used when dropping/spawning objects)."""
        clamped_x = max(1.0, min(self.width - 1.0, pos.x))
        # Find candidate surfaces containing clamped_x
        containing = [s for s in self.surfaces.values() if s.contains_x(clamped_x, margin=0.2)]
        if not containing:
            containing = list(self.surfaces.values())

        # Find closest surface by perpendicular distance
        best_surf = min(containing, key=lambda s: s.distance_to_point(pos))
        proj = best_surf.project_point(Vec2D(clamped_x, pos.y))
        return proj

    def get_zone_at(self, pos: Vec2D) -> Optional[HabitatZone]:
        """Determine which zone pos resides in."""
        for zone in self.zones.values():
            if zone.contains(pos):
                return zone
        # Fall back to finding zone via nearest surface
        surf = self.find_surface_at(pos)
        if surf and surf.zone_id in self.zones:
            return self.zones[surf.zone_id]
        return None

    def find_path(self, start_pos: Vec2D, target_pos: Vec2D) -> List[Tuple[str, Vec2D]]:
        """Compute surface waypoints from start_pos to target_pos using Dijkstra shortest-path search.

        Returns a list of (surface_id, waypoint_position) tuples leading to target_pos.
        If start and target are on the same surface, returns [(start_surf.id, proj_target)].
        If unreachable, returns empty list.
        """
        start_surf = self.find_surface_at(start_pos)
        target_surf = self.find_surface_at(target_pos)

        if not start_surf or not target_surf:
            return []

        proj_start = start_surf.project_point(start_pos)
        proj_target = target_surf.project_point(target_pos)

        if start_surf.id == target_surf.id:
            return [(start_surf.id, proj_target)]

        import heapq

        counter = 0
        start_node = ("START", start_surf.id)
        goal_node = ("GOAL", target_surf.id)
        queue: List[Tuple[float, int, Tuple[Any, ...], Vec2D, List[Tuple[str, Vec2D]]]] = [
            (0.0, counter, start_node, proj_start, [])
        ]
        visited: Dict[Tuple[Any, ...], float] = {}

        while queue:
            cost, _, node_id, curr_pos, path = heapq.heappop(queue)
            if node_id == goal_node:
                return path

            if node_id in visited and visited[node_id] <= cost + 1e-6:
                continue
            visited[node_id] = cost

            curr_surf_id = str(node_id[1])

            # If on target surface, can transition to goal
            if curr_surf_id == target_surf.id:
                goal_cost = cost + curr_pos.distance_to(proj_target)
                if goal_node not in visited or visited[goal_node] > goal_cost + 1e-6:
                    counter += 1
                    new_path = path + [(target_surf.id, proj_target)]
                    heapq.heappush(queue, (goal_cost, counter, goal_node, proj_target, new_path))

            for neighbor_id, junction_pos in self.adj.get(curr_surf_id, []):
                neighbor_surf = self.surfaces.get(neighbor_id)
                if not neighbor_surf:
                    continue
                walk_cost = curr_pos.distance_to(junction_pos)
                proj_j_neighbor = neighbor_surf.project_point(junction_pos)
                trans_cost = junction_pos.distance_to(proj_j_neighbor)
                total_step_cost = walk_cost + trans_cost
                next_node = ("JUNCTION", neighbor_id, curr_surf_id, round(junction_pos.x, 4), round(junction_pos.y, 4))
                total_cost = cost + total_step_cost
                if next_node not in visited or visited[next_node] > total_cost + 1e-6:
                    counter += 1
                    new_path = path + [(curr_surf_id, junction_pos)]
                    heapq.heappush(
                        queue,
                        (total_cost, counter, next_node, proj_j_neighbor, new_path)
                    )

        return []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "surfaces": [s.to_dict() for s in self.surfaces.values()],
            "connectors": [c.to_dict() for c in self.connectors],
            "zones": [z.to_dict() for z in self.zones.values()],
        }


def create_default_layered_topology(
    width: float = 36.0, height: float = 14.0
) -> HabitatTopology:
    """Construct the canonical 3-level, 7-zone Project Mochi layered habitat topology.

    Layout Structure:
    -----------------
    Level 0 (Lower floor, y ≈ 12.0 - 12.5 m):
      - nest_nook   : x ∈ [1.0, 7.0], y = 12.2 (sheltered nest alcove)
      - main_floor  : x ∈ [7.0, 25.0], y = 12.5 (broad common area)
      - alcove      : x ∈ [25.0, 35.0], y = 12.2 (quiet rock nook)

    Level 1 (Middle ledge, y ≈ 7.6 - 8.0 m):
      - nursery     : x ∈ [2.0, 13.0], y = 8.0 (toy & block ledge)
      - bridge      : x ∈ [13.0, 25.0], y = 7.6 (wooden central shelf)

    Level 2 (Upper terrace, y ≈ 3.5 - 4.0 m):
      - lookout     : x ∈ [3.0, 13.0], y = 4.0 (quiet sunlit canopy)
      - garden      : x ∈ [14.0, 31.0], y = 3.5 (lush fruit & herb terrace)

    Gentle Ramps & Connectors:
      - ramp_lower_mid_center : connects main_floor (x=16.5, y=12.5) to nursery (x=11.5, y=8.0)
      - ramp_mid_lower_east   : connects bridge (x=24.5, y=7.6) to alcove (x=29.0, y=12.2)
      - ramp_mid_upper_east   : connects bridge (x=20.0, y=7.6) to garden (x=25.5, y=3.5)
      - ramp_upper_mid_west   : connects lookout (x=5.5, y=4.0) to nursery (x=2.5, y=8.0)
    """
    zones = [
        HabitatZone(
            id="nest_nook",
            name="Nest Nook",
            level=0,
            x_min=0.5,
            x_max=7.0,
            y_min=10.0,
            y_max=13.5,
            description="Warm, recessed nook with soft bedding and sheltered lighting.",
        ),
        HabitatZone(
            id="main_floor",
            name="Common Floor",
            level=0,
            x_min=7.0,
            x_max=25.0,
            y_min=10.0,
            y_max=13.5,
            description="Spacious central ground with smooth stones and moss accents.",
        ),
        HabitatZone(
            id="alcove",
            name="Quiet Alcove",
            level=0,
            x_min=25.0,
            x_max=35.5,
            y_min=10.0,
            y_max=13.5,
            description="Sheltered lower corner with natural rock formations.",
        ),
        HabitatZone(
            id="nursery",
            name="Toy Nursery",
            level=1,
            x_min=1.5,
            x_max=13.0,
            y_min=6.5,
            y_max=9.5,
            description="Middle ledge dedicated to playthings and wooden blocks.",
        ),
        HabitatZone(
            id="bridge",
            name="Wooden Bridge",
            level=1,
            x_min=13.0,
            x_max=25.0,
            y_min=6.0,
            y_max=9.0,
            description="Long wooden plank shelf spanning across the central habitat.",
        ),
        HabitatZone(
            id="garden",
            name="Greenhouse Terrace",
            level=2,
            x_min=14.0,
            x_max=32.0,
            y_min=1.5,
            y_max=5.5,
            description="Elevated sunlit garden planters where berries and herbs grow.",
        ),
        HabitatZone(
            id="lookout",
            name="Canopy Lookout",
            level=2,
            x_min=2.0,
            x_max=14.0,
            y_min=1.5,
            y_max=5.5,
            description="High quiet canopy nook with warm ambient light.",
        ),
    ]

    surfaces = [
        # Level 0 Surfaces
        HabitatSurface(
            id="surf_nest",
            x_start=1.0,
            x_end=6.0,
            y_start=12.2,
            y_end=12.2,
            level=0,
            zone_id="nest_nook",
        ),
        HabitatSurface(
            id="ramp_nest_main",
            x_start=6.0,
            x_end=7.0,
            y_start=12.2,
            y_end=12.5,
            level=0,
            zone_id="main_floor",
            is_ramp=True,
        ),
        HabitatSurface(
            id="surf_main",
            x_start=7.0,
            x_end=25.0,
            y_start=12.5,
            y_end=12.5,
            level=0,
            zone_id="main_floor",
        ),
        HabitatSurface(
            id="ramp_main_alcove",
            x_start=25.0,
            x_end=26.0,
            y_start=12.5,
            y_end=12.2,
            level=0,
            zone_id="alcove",
            is_ramp=True,
        ),
        HabitatSurface(
            id="surf_alcove",
            x_start=26.0,
            x_end=35.0,
            y_start=12.2,
            y_end=12.2,
            level=0,
            zone_id="alcove",
        ),
        # Level 1 Surfaces
        HabitatSurface(
            id="surf_nursery",
            x_start=2.0,
            x_end=12.0,
            y_start=8.0,
            y_end=8.0,
            level=1,
            zone_id="nursery",
        ),
        HabitatSurface(
            id="ramp_nursery_bridge",
            x_start=12.0,
            x_end=13.0,
            y_start=8.0,
            y_end=7.6,
            level=1,
            zone_id="bridge",
            is_ramp=True,
        ),
        HabitatSurface(
            id="surf_bridge",
            x_start=13.0,
            x_end=25.0,
            y_start=7.6,
            y_end=7.6,
            level=1,
            zone_id="bridge",
        ),
        # Level 2 Surfaces
        HabitatSurface(
            id="surf_lookout",
            x_start=3.0,
            x_end=13.0,
            y_start=4.0,
            y_end=4.0,
            level=2,
            zone_id="lookout",
        ),
        HabitatSurface(
            id="surf_garden",
            x_start=14.0,
            x_end=31.0,
            y_start=3.5,
            y_end=3.5,
            level=2,
            zone_id="garden",
        ),
        # Inter-level Ramps
        HabitatSurface(
            id="ramp_lower_mid_center",
            x_start=11.5,
            x_end=16.5,
            y_start=8.0,
            y_end=12.5,
            level=0,
            zone_id="main_floor",
            is_ramp=True,
        ),
        HabitatSurface(
            id="ramp_mid_lower_east",
            x_start=24.5,
            x_end=29.0,
            y_start=7.6,
            y_end=12.2,
            level=0,
            zone_id="alcove",
            is_ramp=True,
        ),
        HabitatSurface(
            id="ramp_mid_upper_east",
            x_start=20.0,
            x_end=25.5,
            y_start=7.6,
            y_end=3.5,
            level=1,
            zone_id="bridge",
            is_ramp=True,
        ),
        HabitatSurface(
            id="ramp_upper_mid_west",
            x_start=2.5,
            x_end=5.5,
            y_start=8.0,
            y_end=4.0,
            level=1,
            zone_id="lookout",
            is_ramp=True,
        ),
    ]

    connectors = [
        # Level 0 transitions
        HabitatConnector("conn_nest_main_a", "surf_nest", "ramp_nest_main", 6.0, 12.2),
        HabitatConnector("conn_nest_main_b", "ramp_nest_main", "surf_main", 7.0, 12.5),
        HabitatConnector("conn_main_alcove_a", "surf_main", "ramp_main_alcove", 25.0, 12.5),
        HabitatConnector("conn_main_alcove_b", "ramp_main_alcove", "surf_alcove", 26.0, 12.2),
        # Level 1 transitions
        HabitatConnector("conn_nursery_bridge_a", "surf_nursery", "ramp_nursery_bridge", 12.0, 8.0),
        HabitatConnector("conn_nursery_bridge_b", "ramp_nursery_bridge", "surf_bridge", 13.0, 7.6),
        # Ramps
        # 1. Center ramp: main_floor <-> nursery
        HabitatConnector("conn_ramp_c_lower", "surf_main", "ramp_lower_mid_center", 16.5, 12.5),
        HabitatConnector("conn_ramp_c_upper", "surf_nursery", "ramp_lower_mid_center", 11.5, 8.0),
        # 2. East ramp: bridge <-> alcove
        HabitatConnector("conn_ramp_e_mid", "surf_bridge", "ramp_mid_lower_east", 24.5, 7.6),
        HabitatConnector("conn_ramp_e_lower", "surf_alcove", "ramp_mid_lower_east", 29.0, 12.2),
        # 3. Mid-Upper east ramp: bridge <-> garden
        HabitatConnector("conn_ramp_ue_mid", "surf_bridge", "ramp_mid_upper_east", 20.0, 7.6),
        HabitatConnector("conn_ramp_ue_upper", "surf_garden", "ramp_mid_upper_east", 25.5, 3.5),
        # 4. Upper-Mid west ramp: lookout <-> nursery
        HabitatConnector("conn_ramp_uw_upper", "surf_lookout", "ramp_upper_mid_west", 5.5, 4.0),
        HabitatConnector("conn_ramp_uw_mid", "surf_nursery", "ramp_upper_mid_west", 2.5, 8.0),
    ]

    return HabitatTopology(
        width=width,
        height=height,
        surfaces=surfaces,
        connectors=connectors,
        zones=zones,
    )


def create_multibiome_topology(
    width: float = 60.0, height: float = 14.0
) -> HabitatTopology:
    """Construct the spacious 4-biome 60m x 14m Project Mochi habitat topology.

    Layout Structure (solid boundary margins):
    ------------------------------------------
    Every walkable surface lies strictly inside the physical margin
    ``[1.5, width - 2.0]`` so no creature can ever clip into the end walls
    at x=0 or x=width. The four biomes are chained floor-to-floor by gentle
    ramps, so the navigation graph is fully connected.

    Biome 1 — ``greenhouse`` (x: 0..15m), Mossy Greenhouse & Nest:
      - surf_nest            : x ∈ [1.5, 7.0],  y = 12.2 (nest alcove)
      - surf_greenhouse_floor: x ∈ [8.0, 15.0], y = 12.5
      - surf_nursery         : x ∈ [2.0, 12.0], y = 8.0  (mid level)
      - surf_lookout         : x ∈ [2.5, 12.5], y = 4.0  (upper level)
      - ramp_nest_greenhouse, ramp_greenhouse_floor_nursery,
        ramp_greenhouse_lookout connect them.

    Biome 2 — ``meadow`` (x: 15..30m), Sunlit Berry Meadow:
      - surf_meadow_floor : x ∈ [15.0, 30.0], y = 12.5
      - surf_meadow_bridge: x ∈ [14.0, 27.0], y = 7.6  (mid level)
      - surf_meadow_terrace: x ∈ [16.0, 29.0], y = 3.6 (upper level)
      - ramp_meadow_floor_bridge, ramp_meadow_bridge_terrace.

    Biome 3 — ``forest`` (x: 30..45m), Whispering Forest Glade:
      - surf_forest_floor : x ∈ [30.0, 45.0], y = 12.2
      - surf_forest_canopy: x ∈ [31.0, 44.0], y = 7.8  (mid level)
      - surf_forest_bough : x ∈ [33.0, 43.0], y = 3.8  (upper level)
      - ramp_forest_floor_canopy, ramp_forest_canopy_bough.

    Biome 4 — ``beach`` (x: 45..60m), Pebble Beach & Tidepool Cove:
      - surf_beach_shore   : x ∈ [45.0, 58.0], y = 12.4 (stops ahead of the
                             eastern cove cliff bookend)
      - surf_driftwood_deck: x ∈ [46.5, 57.5], y = 8.0  (mid level)
      - ramp_beach_shore_deck.

    Inter-biome transitions:
      - conn_gh_meadow   : greenhouse floor -> meadow floor (shared edge x=15)
      - ramp_meadow_forest: meadow floor -> forest floor (gentle 0.3m step)
      - ramp_forest_beach : forest floor -> beach shore (gentle 0.2m step)

    Biome metadata is carried on each ``HabitatZone`` through its ``id``
    prefix and its ``description`` ("Biome: <name>"); the dataclass itself
    is unchanged, so legacy saves remain compatible.
    """
    zones = [
        # Greenhouse
        HabitatZone(
            id="greenhouse_nest",
            name="Mossy Greenhouse Nest",
            level=0,
            x_min=1.5,
            x_max=7.0,
            y_min=10.0,
            y_max=13.5,
            description="Biome: greenhouse. Warm mossy nest alcove with soft bedding.",
        ),
        HabitatZone(
            id="greenhouse_floor",
            name="Greenhouse Floor",
            level=0,
            x_min=8.0,
            x_max=15.0,
            y_min=10.0,
            y_max=13.5,
            description="Biome: greenhouse. Sunlit moss-and-glass ground with ferns.",
        ),
        HabitatZone(
            id="greenhouse_nursery",
            name="Greenhouse Nursery",
            level=1,
            x_min=2.0,
            x_max=12.0,
            y_min=6.5,
            y_max=9.5,
            description="Biome: greenhouse. Mid-level shelf for sprouts and playthings.",
        ),
        HabitatZone(
            id="greenhouse_lookout",
            name="Greenhouse Lookout",
            level=2,
            x_min=2.5,
            x_max=12.5,
            y_min=1.5,
            y_max=5.5,
            description="Biome: greenhouse. High quiet canopy perch under the glass roof.",
        ),
        # Meadow
        HabitatZone(
            id="meadow_floor",
            name="Sunlit Berry Meadow",
            level=0,
            x_min=15.0,
            x_max=30.0,
            y_min=10.0,
            y_max=13.5,
            description="Biome: meadow. Open grassy ground dotted with wild berries.",
        ),
        HabitatZone(
            id="meadow_bridge",
            name="Meadow Bridge",
            level=1,
            x_min=14.0,
            x_max=27.0,
            y_min=6.0,
            y_max=9.0,
            description="Biome: meadow. Long wooden bridge across the meadow air.",
        ),
        HabitatZone(
            id="meadow_terrace",
            name="Meadow Terrace",
            level=2,
            x_min=16.0,
            x_max=29.0,
            y_min=1.5,
            y_max=5.5,
            description="Biome: meadow. High sunny terrace above the berry rows.",
        ),
        # Forest
        HabitatZone(
            id="forest_floor",
            name="Whispering Forest Glade",
            level=0,
            x_min=30.0,
            x_max=45.0,
            y_min=10.0,
            y_max=13.5,
            description="Biome: forest. Soft shaded glade floor among tall trunks.",
        ),
        HabitatZone(
            id="forest_canopy",
            name="Forest Canopy",
            level=1,
            x_min=31.0,
            x_max=44.0,
            y_min=6.5,
            y_max=9.0,
            description="Biome: forest. Mid-level platform woven into the canopy.",
        ),
        HabitatZone(
            id="forest_bough",
            name="Forest Bough",
            level=2,
            x_min=33.0,
            x_max=43.0,
            y_min=1.5,
            y_max=5.5,
            description="Biome: forest. Highest bough perch with dappled light.",
        ),
        # Beach
        HabitatZone(
            id="beach_shore",
            name="Pebble Beach Shore",
            level=0,
            x_min=45.0,
            x_max=58.0,
            y_min=10.0,
            y_max=13.5,
            description="Biome: beach. Smooth pebble shore by the tidepool cove.",
        ),
        HabitatZone(
            id="beach_deck",
            name="Driftwood Deck",
            level=1,
            x_min=46.5,
            x_max=57.5,
            y_min=6.5,
            y_max=9.0,
            description="Biome: beach. Mid-level driftwood deck overlooking the tidepools.",
        ),
    ]

    surfaces = [
        # Greenhouse
        HabitatSurface(
            id="surf_nest",
            x_start=1.5,
            x_end=7.0,
            y_start=12.2,
            y_end=12.2,
            level=0,
            zone_id="greenhouse_nest",
        ),
        HabitatSurface(
            id="ramp_nest_greenhouse",
            x_start=7.0,
            x_end=8.0,
            y_start=12.2,
            y_end=12.5,
            level=0,
            zone_id="greenhouse_floor",
            is_ramp=True,
        ),
        HabitatSurface(
            id="surf_greenhouse_floor",
            x_start=8.0,
            x_end=15.0,
            y_start=12.5,
            y_end=12.5,
            level=0,
            zone_id="greenhouse_floor",
        ),
        HabitatSurface(
            id="surf_nursery",
            x_start=2.0,
            x_end=12.0,
            y_start=8.0,
            y_end=8.0,
            level=1,
            zone_id="greenhouse_nursery",
        ),
        HabitatSurface(
            id="surf_lookout",
            x_start=2.5,
            x_end=12.5,
            y_start=4.0,
            y_end=4.0,
            level=2,
            zone_id="greenhouse_lookout",
        ),
        HabitatSurface(
            id="ramp_greenhouse_floor_nursery",
            x_start=9.0,
            x_end=14.0,
            y_start=8.0,
            y_end=12.5,
            level=0,
            zone_id="greenhouse_floor",
            is_ramp=True,
        ),
        HabitatSurface(
            id="ramp_greenhouse_lookout",
            x_start=2.5,
            x_end=5.5,
            y_start=8.0,
            y_end=4.0,
            level=1,
            zone_id="greenhouse_lookout",
            is_ramp=True,
        ),
        # Meadow
        HabitatSurface(
            id="surf_meadow_floor",
            x_start=15.0,
            x_end=30.0,
            y_start=12.5,
            y_end=12.5,
            level=0,
            zone_id="meadow_floor",
        ),
        HabitatSurface(
            id="surf_meadow_bridge",
            x_start=14.0,
            x_end=27.0,
            y_start=7.6,
            y_end=7.6,
            level=1,
            zone_id="meadow_bridge",
        ),
        HabitatSurface(
            id="surf_meadow_terrace",
            x_start=16.0,
            x_end=29.0,
            y_start=3.6,
            y_end=3.6,
            level=2,
            zone_id="meadow_terrace",
        ),
        HabitatSurface(
            id="ramp_meadow_floor_bridge",
            x_start=16.5,
            x_end=21.5,
            y_start=12.5,
            y_end=7.6,
            level=0,
            zone_id="meadow_floor",
            is_ramp=True,
        ),
        HabitatSurface(
            id="ramp_meadow_bridge_terrace",
            x_start=22.0,
            x_end=26.5,
            y_start=7.6,
            y_end=3.6,
            level=1,
            zone_id="meadow_terrace",
            is_ramp=True,
        ),
        # Forest
        HabitatSurface(
            id="surf_forest_floor",
            x_start=30.0,
            x_end=45.0,
            y_start=12.2,
            y_end=12.2,
            level=0,
            zone_id="forest_floor",
        ),
        HabitatSurface(
            id="surf_forest_canopy",
            x_start=31.0,
            x_end=44.0,
            y_start=7.8,
            y_end=7.8,
            level=1,
            zone_id="forest_canopy",
        ),
        HabitatSurface(
            id="surf_forest_bough",
            x_start=33.0,
            x_end=43.0,
            y_start=3.8,
            y_end=3.8,
            level=2,
            zone_id="forest_bough",
        ),
        HabitatSurface(
            id="ramp_forest_floor_canopy",
            x_start=33.0,
            x_end=37.5,
            y_start=12.2,
            y_end=7.8,
            level=0,
            zone_id="forest_floor",
            is_ramp=True,
        ),
        HabitatSurface(
            id="ramp_forest_canopy_bough",
            x_start=38.5,
            x_end=43.0,
            y_start=7.8,
            y_end=3.8,
            level=1,
            zone_id="forest_bough",
            is_ramp=True,
        ),
        # Beach
        HabitatSurface(
            id="surf_beach_shore",
            x_start=45.0,
            x_end=58.0,
            y_start=12.4,
            y_end=12.4,
            level=0,
            zone_id="beach_shore",
        ),
        HabitatSurface(
            id="surf_driftwood_deck",
            x_start=46.5,
            x_end=57.5,
            y_start=8.0,
            y_end=8.0,
            level=1,
            zone_id="beach_deck",
        ),
        HabitatSurface(
            id="ramp_beach_shore_deck",
            x_start=50.0,
            x_end=54.5,
            y_start=12.4,
            y_end=8.0,
            level=0,
            zone_id="beach_shore",
            is_ramp=True,
        ),
        # Inter-biome transitions
        HabitatSurface(
            id="ramp_meadow_forest",
            x_start=29.5,
            x_end=30.5,
            y_start=12.5,
            y_end=12.2,
            level=0,
            zone_id="forest_floor",
            is_ramp=True,
        ),
        HabitatSurface(
            id="ramp_forest_beach",
            x_start=44.5,
            x_end=45.5,
            y_start=12.2,
            y_end=12.4,
            level=0,
            zone_id="beach_shore",
            is_ramp=True,
        ),
    ]

    connectors = [
        # Greenhouse internals
        HabitatConnector("conn_nest_greenhouse_a", "surf_nest", "ramp_nest_greenhouse", 7.0, 12.2),
        HabitatConnector("conn_nest_greenhouse_b", "ramp_nest_greenhouse", "surf_greenhouse_floor", 8.0, 12.5),
        HabitatConnector("conn_gh_floor_nursery_lower", "surf_greenhouse_floor", "ramp_greenhouse_floor_nursery", 14.0, 12.5),
        HabitatConnector("conn_gh_floor_nursery_upper", "surf_nursery", "ramp_greenhouse_floor_nursery", 9.0, 8.0),
        HabitatConnector("conn_gh_lookout_upper", "surf_lookout", "ramp_greenhouse_lookout", 5.5, 4.0),
        HabitatConnector("conn_gh_lookout_mid", "surf_nursery", "ramp_greenhouse_lookout", 2.5, 8.0),
        # Greenhouse -> meadow (shared edge at x=15, same height)
        HabitatConnector("conn_gh_meadow", "surf_greenhouse_floor", "surf_meadow_floor", 15.0, 12.5),
        # Meadow internals
        HabitatConnector("conn_meadow_floor_bridge_lower", "surf_meadow_floor", "ramp_meadow_floor_bridge", 16.5, 12.5),
        HabitatConnector("conn_meadow_floor_bridge_upper", "surf_meadow_bridge", "ramp_meadow_floor_bridge", 21.5, 7.6),
        HabitatConnector("conn_meadow_bridge_terrace_mid", "surf_meadow_bridge", "ramp_meadow_bridge_terrace", 22.0, 7.6),
        HabitatConnector("conn_meadow_bridge_terrace_upper", "surf_meadow_terrace", "ramp_meadow_bridge_terrace", 26.5, 3.6),
        # Meadow -> forest
        HabitatConnector("conn_meadow_forest_a", "surf_meadow_floor", "ramp_meadow_forest", 29.5, 12.5),
        HabitatConnector("conn_meadow_forest_b", "ramp_meadow_forest", "surf_forest_floor", 30.5, 12.2),
        # Forest internals
        HabitatConnector("conn_forest_floor_canopy_lower", "surf_forest_floor", "ramp_forest_floor_canopy", 33.0, 12.2),
        HabitatConnector("conn_forest_floor_canopy_upper", "surf_forest_canopy", "ramp_forest_floor_canopy", 37.5, 7.8),
        HabitatConnector("conn_forest_canopy_bough_mid", "surf_forest_canopy", "ramp_forest_canopy_bough", 38.5, 7.8),
        HabitatConnector("conn_forest_canopy_bough_upper", "surf_forest_bough", "ramp_forest_canopy_bough", 43.0, 3.8),
        # Forest -> beach
        HabitatConnector("conn_forest_beach_a", "surf_forest_floor", "ramp_forest_beach", 44.5, 12.2),
        HabitatConnector("conn_forest_beach_b", "ramp_forest_beach", "surf_beach_shore", 45.5, 12.4),
        # Beach internals
        HabitatConnector("conn_beach_shore_deck_lower", "surf_beach_shore", "ramp_beach_shore_deck", 50.0, 12.4),
        HabitatConnector("conn_beach_shore_deck_upper", "surf_driftwood_deck", "ramp_beach_shore_deck", 54.5, 8.0),
    ]

    return HabitatTopology(
        width=width,
        height=height,
        surfaces=surfaces,
        connectors=connectors,
        zones=zones,
    )
