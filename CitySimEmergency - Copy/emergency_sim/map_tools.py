from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import xml.etree.ElementTree as ET

import sumolib


@dataclass(frozen=True)
class RoadAnchor:
    edge_id: str
    lane_id: str
    pos: float
    x: float
    y: float


@dataclass(frozen=True)
class Hospital:
    hospital_id: str
    name: str
    anchor: RoadAnchor


@dataclass(frozen=True)
class _HospitalCandidate:
    name: str
    x: float
    y: float
    edge: object


@dataclass(frozen=True)
class _LinearProjector:
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float
    min_x: float
    min_y: float
    max_x: float
    max_y: float

    def project(self, lon: float, lat: float) -> tuple[float, float]:
        lon_span = max(self.max_lon - self.min_lon, 1e-9)
        lat_span = max(self.max_lat - self.min_lat, 1e-9)
        x = self.min_x + ((lon - self.min_lon) / lon_span) * (self.max_x - self.min_x)
        y = self.min_y + ((lat - self.min_lat) / lat_span) * (self.max_y - self.min_y)
        return x, y


def load_network(net_path: Path):
    return sumolib.net.readNet(str(net_path), withInternal=False)


def list_drivable_edges(net, vehicle_class: str = "passenger") -> list:
    return [
        edge
        for edge in net.getEdges()
        if not edge.getID().startswith(":") and edge.allows(vehicle_class)
    ]


def build_anchor_from_edge(edge) -> RoadAnchor:
    lane = next((lane for lane in edge.getLanes() if lane.allows("passenger")), edge.getLanes()[0])
    shape = lane.getShape()
    if shape:
        mid_index = len(shape) // 2
        x, y = shape[mid_index]
    else:
        x, y = edge.getFromNode().getCoord()
    return RoadAnchor(
        edge_id=edge.getID(),
        lane_id=lane.getID(),
        pos=max(5.0, min(lane.getLength() * 0.5, max(5.0, lane.getLength() - 5.0))),
        x=float(x),
        y=float(y),
    )


def select_hospitals(osm_path: Path, net_path: Path, count: int = 4) -> list[Hospital]:
    net = load_network(net_path)
    drivable_edges = list_drivable_edges(net)
    projector = _build_projector(net_path)
    candidates = _extract_hospital_candidates(osm_path, net, drivable_edges, projector)
    if not candidates:
        return _fallback_hospitals(drivable_edges, count)

    boundary = net.getBoundary()
    center_x = (boundary[0] + boundary[2]) / 2.0
    center_y = (boundary[1] + boundary[3]) / 2.0
    ordered = sorted(
        candidates,
        key=lambda item: _distance((item.x, item.y), (center_x, center_y)),
    )
    chosen = [ordered[0]]
    while len(chosen) < min(count, len(ordered)):
        remaining = [item for item in ordered if item not in chosen]
        if not remaining:
            break
        remaining.sort(
            key=lambda item: min(
                _distance((item.x, item.y), (picked.x, picked.y)) for picked in chosen
            ),
            reverse=True,
        )
        chosen.append(remaining[0])

    hospitals = []
    for index, candidate in enumerate(chosen, start=1):
        hospitals.append(
            Hospital(
                hospital_id=f"hospital_{index}",
                name=candidate.name,
                anchor=build_anchor_from_edge(candidate.edge),
            )
        )
    return hospitals


def _extract_hospital_candidates(
    osm_path: Path,
    net,
    drivable_edges: list,
    projector: _LinearProjector,
) -> list[_HospitalCandidate]:
    node_coords: dict[str, tuple[float, float]] = {}
    raw_candidates: list[tuple[str, float, float]] = []

    for _, elem in ET.iterparse(osm_path, events=("end",)):
        if elem.tag == "node":
            node_id = elem.attrib.get("id")
            lat = elem.attrib.get("lat")
            lon = elem.attrib.get("lon")
            if node_id and lat and lon:
                node_coords[node_id] = (float(lat), float(lon))
            tags = {tag.attrib.get("k"): tag.attrib.get("v") for tag in elem.findall("tag")}
            if _is_hospital(tags):
                raw_candidates.append((_name_from_tags(tags), float(lat), float(lon)))
            elem.clear()
        elif elem.tag == "way":
            tags = {tag.attrib.get("k"): tag.attrib.get("v") for tag in elem.findall("tag")}
            if _is_hospital(tags):
                refs = [nd.attrib.get("ref") for nd in elem.findall("nd")]
                coords = [node_coords[ref] for ref in refs if ref in node_coords]
                if coords:
                    lat = sum(item[0] for item in coords) / len(coords)
                    lon = sum(item[1] for item in coords) / len(coords)
                    raw_candidates.append((_name_from_tags(tags), lat, lon))
            elem.clear()

    unique: dict[tuple[str, str], _HospitalCandidate] = {}
    for name, lat, lon in raw_candidates:
        x, y = projector.project(lon, lat)
        edge = _nearest_vehicle_edge(net, drivable_edges, x, y)
        if edge is None:
            continue
        key = (name, edge.getID())
        unique[key] = _HospitalCandidate(name=name, x=float(x), y=float(y), edge=edge)
    return list(unique.values())


def _build_projector(net_path: Path) -> _LinearProjector:
    root = ET.parse(net_path).getroot()
    location = root.find("location")
    if location is None:
        raise RuntimeError("The SUMO network is missing location metadata.")
    min_lon, min_lat, max_lon, max_lat = [float(value) for value in location.attrib["origBoundary"].split(",")]
    min_x, min_y, max_x, max_y = [float(value) for value in location.attrib["convBoundary"].split(",")]
    return _LinearProjector(
        min_lon=min_lon,
        min_lat=min_lat,
        max_lon=max_lon,
        max_lat=max_lat,
        min_x=min_x,
        min_y=min_y,
        max_x=max_x,
        max_y=max_y,
    )


def _fallback_hospitals(drivable_edges: list, count: int) -> list[Hospital]:
    if not drivable_edges:
        return []
    step = max(1, len(drivable_edges) // max(1, count))
    hospitals = []
    for index in range(count):
        edge = drivable_edges[min(index * step, len(drivable_edges) - 1)]
        hospitals.append(
            Hospital(
                hospital_id=f"hospital_{index + 1}",
                name=f"Emergency Hospital {index + 1}",
                anchor=build_anchor_from_edge(edge),
            )
        )
    return hospitals


def _nearest_vehicle_edge(net, drivable_edges: list, x: float, y: float):
    radius = 50.0
    for _ in range(5):
        nearby = net.getNeighboringEdges(x, y, radius, includeJunctions=False)
        candidates = [
            edge
            for edge, _ in nearby
            if not edge.getID().startswith(":") and edge.allows("passenger")
        ]
        if candidates:
            candidates.sort(key=lambda edge: _edge_distance(edge, x, y))
            return candidates[0]
        radius *= 2.0
    if not drivable_edges:
        return None
    return min(drivable_edges, key=lambda edge: _edge_distance(edge, x, y))


def _edge_distance(edge, x: float, y: float) -> float:
    lane = next((lane for lane in edge.getLanes() if lane.allows("passenger")), edge.getLanes()[0])
    best = math.inf
    for px, py in lane.getShape():
        best = min(best, math.dist((px, py), (x, y)))
    return best


def _distance(left: tuple[float, float], right: tuple[float, float]) -> float:
    return math.dist(left, right)


def _is_hospital(tags: dict[str, str | None]) -> bool:
    return tags.get("amenity") == "hospital" or tags.get("healthcare") == "hospital"


def _name_from_tags(tags: dict[str, str | None]) -> str:
    return (
        tags.get("name")
        or tags.get("name:en")
        or tags.get("operator")
        or "Emergency Hospital"
    )
