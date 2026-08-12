from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Iterable

import traci

from emergency_sim.experimental import ExperimentalController
from emergency_sim.map_tools import (
    Hospital,
    build_anchor_from_edge,
    list_drivable_edges,
    load_network,
    select_hospitals,
)


Color = tuple[int, int, int]

AMBULANCE_IDLE: Color = (220, 40, 40)
AMBULANCE_ACTIVE: Color = (255, 0, 0)
AMBULANCE_SUPPORT: Color = (255, 120, 0)
PATIENT_COLOR: Color = (255, 165, 0)
INCIDENT_COLOR: Color = (255, 80, 80)
HOSPITAL_COLOR: Color = (60, 120, 255)
AMBULANCE_PATROL_ROUTE: Color = (190, 120, 120)
AMBULANCE_TRANSPORT_ROUTE: Color = (90, 170, 255)
GREEN_CORRIDOR_COLOR: Color = (40, 255, 120)


@dataclass
class SimulationSettings:
    root_dir: Path
    sumocfg_path: Path
    net_path: Path
    osm_path: Path
    use_gui: bool = True
    max_steps: int = 4000
    seed: int = 11
    ambulance_count: int = 4
    hospitals_to_use: int = 4
    incident_interval_min: int = 90
    incident_interval_max: int = 180
    responders_per_incident: int = 2
    max_open_incidents: int = 2
    primary_scene_steps: int = 12
    support_scene_steps: int = 22
    hospital_handover_steps: int = 18
    green_corridor_distance: float = 180.0
    patient_stop_duration: int = 10000
    patrol_hop_min_distance: float = 400.0
    deliberation_interval: int = 24
    hotspot_decay_interval: int = 30
    hotspot_decay: float = 0.94
    hotspot_min_score: float = 0.35
    hotspot_memory_boost: float = 2.4
    staging_edges_to_keep: int = 6
    coverage_radius: float = 1600.0
    status_every: int = 30
    metrics_out_path: Path | None = None
    extensions_config_path: Path | None = None


@dataclass
class AgentIntent:
    kind: str = "idle"
    target_edge_id: str | None = None
    target_incident_id: str | None = None
    score: float = 0.0
    reason: str = ""


@dataclass
class Incident:
    incident_id: str
    edge_id: str
    lane_id: str
    pos: float
    x: float
    y: float
    poi_id: str
    patient_vehicle_id: str
    created_step: int
    responders_required: int
    severity: int = 1
    primary_ambulance_id: str | None = None
    support_ambulance_ids: list[str] = field(default_factory=list)
    hospital_id: str | None = None
    picked_up: bool = False
    completed: bool = False

    @property
    def assigned_ambulance_ids(self) -> list[str]:
        assigned = []
        if self.primary_ambulance_id:
            assigned.append(self.primary_ambulance_id)
        assigned.extend(self.support_ambulance_ids)
        return assigned

    @property
    def needs_more_responders(self) -> bool:
        if self.picked_up or self.completed:
            return False
        return len(self.assigned_ambulance_ids) < self.responders_required


@dataclass
class AmbulanceAgent:
    vehicle_id: str
    home_hospital_id: str
    state: str = "patrolling"
    assigned_incident_id: str | None = None
    role: str = "idle"
    target_hospital_id: str | None = None
    dwell_until_step: int | None = None
    arrival_due_step: int | None = None
    patrol_target_edge: str | None = None
    intent: AgentIntent = field(default_factory=AgentIntent)
    last_deliberation_step: int = -10**9
    completed_missions: int = 0
    memory: list[str] = field(default_factory=list)

    def remember(self, step: int, message: str) -> None:
        self.memory.append(f"{step}: {message}")
        if len(self.memory) > 16:
            self.memory = self.memory[-16:]

    @property
    def available(self) -> bool:
        return self.state == "patrolling" and self.assigned_incident_id is None


class GreenCorridorController:
    def __init__(self) -> None:
        self._originals: dict[str, tuple[str, int]] = {}
        self._requests: dict[str, tuple[set[int], int]] = {}

    def request(self, vehicle_id: str, step: int, distance_limit: float) -> None:
        if vehicle_id not in traci.vehicle.getIDList():
            return
        for tls_info in traci.vehicle.getNextTLS(vehicle_id)[:2]:
            tls_id, tls_index, distance = tls_info[:3]
            if distance > distance_limit:
                continue
            indices, expiry = self._requests.get(tls_id, (set(), step))
            indices.add(int(tls_index))
            self._requests[tls_id] = (indices, max(expiry, step + 8))

    def tick(self, step: int) -> None:
        for tls_id, (indices, expiry) in list(self._requests.items()):
            if step > expiry:
                self._restore(tls_id)
                self._requests.pop(tls_id, None)
                continue
            if tls_id not in self._originals:
                self._originals[tls_id] = (
                    traci.trafficlight.getProgram(tls_id),
                    traci.trafficlight.getPhase(tls_id),
                )
            current_state = traci.trafficlight.getRedYellowGreenState(tls_id)
            state_chars = ["r" for _ in current_state]
            for index in indices:
                if 0 <= index < len(state_chars):
                    state_chars[index] = "G"
            traci.trafficlight.setRedYellowGreenState(tls_id, "".join(state_chars))

        active_tls = set(self._requests)
        for tls_id in list(self._originals):
            if tls_id not in active_tls:
                self._restore(tls_id)

    def shutdown(self) -> None:
        for tls_id in list(self._originals):
            self._restore(tls_id)
        self._requests.clear()

    def active_tls_ids(self) -> set[str]:
        return set(self._requests)

    def _restore(self, tls_id: str) -> None:
        original = self._originals.pop(tls_id, None)
        if original is None:
            return
        program_id, phase_index = original
        traci.trafficlight.setProgram(tls_id, program_id)
        traci.trafficlight.setPhase(tls_id, phase_index)


class EmergencySimulation:
    def __init__(self, settings: SimulationSettings) -> None:
        self.settings = settings
        self.rng = random.Random(settings.seed)
        self.net = load_network(settings.net_path)
        self.drivable_edges = list_drivable_edges(self.net)
        self.hospitals = select_hospitals(settings.osm_path, settings.net_path, settings.hospitals_to_use)
        self.hospitals_by_id = {hospital.hospital_id: hospital for hospital in self.hospitals}
        self.experimental = ExperimentalController.from_config(
            settings.extensions_config_path,
            self.net,
            self.drivable_edges,
            self.hospitals,
            self.rng,
        )
        self.ambulances: dict[str, AmbulanceAgent] = {}
        self.incidents: dict[str, Incident] = {}
        self.route_counter = 0
        self.incident_counter = 0
        self.green_corridor = GreenCorridorController()
        self.anchor_cache: dict[str, object] = {}
        self.edge_hotspots: dict[str, float] = {}
        self.route_visual_ids: set[str] = set()
        self.green_corridor_visual_ids: set[str] = set()
        self.green_corridor_shape_cache: dict[str, list[tuple[float, float]]] = {}
        self.next_incident_step = self.experimental.adjust_incident_interval(
            self.rng.randint(
                settings.incident_interval_min,
                settings.incident_interval_max,
            ),
            0,
        )
        self.staging_edges = self._build_staging_edges()
        self.metrics: dict[str, object] = {
            "run": {
                "seed": self.settings.seed,
                "max_steps": self.settings.max_steps,
                "ambulance_count": self.settings.ambulance_count,
                "responders_per_incident": self.settings.responders_per_incident,
                "osm_path": str(self.settings.osm_path),
                "sumocfg_path": str(self.settings.sumocfg_path),
                "experimental": self.experimental.summary(),
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            "events": [],
            "status_history": [],
            "incidents": {},
            "ambulances": {},
            "experimental": {},
        }

    def _record_event(self, step: int, event_type: str, **payload) -> None:
        event = {"step": step, "type": event_type}
        event.update(payload)
        self.metrics["events"].append(event)

    def _record_status_snapshot(self, step: int) -> None:
        open_incidents = sum(1 for incident in self.incidents.values() if not incident.completed)
        active_ambulances = sum(1 for ambulance in self.ambulances.values() if ambulance.state != "patrolling")
        hotspot_edge = None
        hotspot_score = 0.0
        if self.edge_hotspots:
            hotspot_edge, hotspot_score = max(self.edge_hotspots.items(), key=lambda item: item[1])
        self.metrics["status_history"].append(
            {
                "step": step,
                "vehicles": len(traci.vehicle.getIDList()),
                "open_incidents": open_incidents,
                "active_ambulances": active_ambulances,
                "top_hotspot_edge": hotspot_edge,
                "top_hotspot_score": hotspot_score,
                "operational_hour": self.experimental.operational_hour(step),
                "weather": self.experimental.active_weather(step).name,
                "active_events": [event.event_id for event in self.experimental.active_events(step)],
            }
        )

    def _ensure_incident_metrics(self, incident_id: str) -> dict:
        incidents = self.metrics["incidents"]
        return incidents.setdefault(
            incident_id,
            {
                "incident_id": incident_id,
                "status": "open",
                "source": None,
                "patient_vehicle_id": None,
                "edge_id": None,
                "lane_id": None,
                "pos": None,
                "x": None,
                "y": None,
                "created_step": None,
                "severity": None,
                "responders_required": None,
                "hospital_id": None,
                "hospital_name": None,
                "first_assignment_step": None,
                "first_arrival_step": None,
                "picked_up_step": None,
                "hospital_arrival_step": None,
                "completed_step": None,
                "resolution_steps": None,
                "transport_steps": None,
                "completion_mode": None,
                "assignments": [],
                "arrivals": [],
            },
        )

    def _ensure_ambulance_metrics(self, vehicle_id: str, home_hospital_id: str | None = None) -> dict:
        ambulances = self.metrics["ambulances"]
        record = ambulances.setdefault(
            vehicle_id,
            {
                "vehicle_id": vehicle_id,
                "home_hospital_id": home_hospital_id,
                "spawn_step": None,
                "assignments": 0,
                "missions_completed": 0,
                "respawns": 0,
                "last_state": "unknown",
                "last_role": "idle",
                "assigned_incident_id": None,
                "target_hospital_id": None,
                "patrol_target_edge": None,
                "last_intent": None,
                "last_reason": None,
                "memory": [],
            },
        )
        if home_hospital_id is not None:
            record["home_hospital_id"] = home_hospital_id
        return record

    def _sync_ambulance_metrics(self, ambulance: AmbulanceAgent) -> None:
        record = self._ensure_ambulance_metrics(ambulance.vehicle_id, ambulance.home_hospital_id)
        record.update(
            {
                "home_hospital_id": ambulance.home_hospital_id,
                "last_state": ambulance.state,
                "last_role": ambulance.role,
                "assigned_incident_id": ambulance.assigned_incident_id,
                "target_hospital_id": ambulance.target_hospital_id,
                "patrol_target_edge": ambulance.patrol_target_edge,
                "last_intent": ambulance.intent.kind,
                "last_reason": ambulance.intent.reason,
                "missions_completed": ambulance.completed_missions,
                "memory": ambulance.memory[-12:],
            }
        )

    def _finalize_incident_completion(
        self,
        ambulance: AmbulanceAgent,
        incident: Incident,
        step: int,
        completion_mode: str,
    ) -> None:
        if incident.completed:
            self._sync_ambulance_metrics(ambulance)
            return
        incident.completed = True
        ambulance.completed_missions += 1
        self._remember_hotspot(incident.edge_id, 0.8)
        incident_record = self._ensure_incident_metrics(incident.incident_id)
        created_step = incident_record.get("created_step")
        if created_step is None:
            created_step = incident.created_step
        picked_up_step = incident_record.get("picked_up_step")
        incident_record.update(
            {
                "status": "completed",
                "completed_step": step,
                "completion_mode": completion_mode,
                "resolution_steps": None if created_step is None else step - created_step,
                "transport_steps": None if picked_up_step is None else step - picked_up_step,
                "hospital_id": incident.hospital_id or incident_record.get("hospital_id"),
            }
        )
        ambulance_record = self._ensure_ambulance_metrics(ambulance.vehicle_id, ambulance.home_hospital_id)
        ambulance_record["missions_completed"] = ambulance.completed_missions
        self._sync_ambulance_metrics(ambulance)
        self._record_event(
            step,
            "incident_completed",
            incident_id=incident.incident_id,
            ambulance_id=ambulance.vehicle_id,
            hospital_id=incident.hospital_id,
            completion_mode=completion_mode,
            resolution_steps=incident_record["resolution_steps"],
        )
        self.experimental.on_incident_completed(
            incident_id=incident.incident_id,
            completed=True,
            resolution_steps=incident_record["resolution_steps"],
            transport_steps=incident_record["transport_steps"],
            hospital_id=incident.hospital_id,
            hospital_handover_duration=incident_record.get("hospital_handover_duration"),
        )

    def _flush_metrics(self, steps_executed: int) -> None:
        metrics_path = self.settings.metrics_out_path
        if metrics_path is None:
            return
        for ambulance in self.ambulances.values():
            self._sync_ambulance_metrics(ambulance)
        completed_incidents = [incident for incident in self.incidents.values() if incident.completed]
        open_incidents = [incident for incident in self.incidents.values() if not incident.completed]
        self.metrics["run"].update(
            {
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "steps_executed": steps_executed,
                "completed_incidents": len(completed_incidents),
                "open_incidents": len(open_incidents),
                "ambulances_in_fleet": len(self.ambulances),
            }
        )
        self.metrics["experimental"] = self.experimental.snapshot(steps_executed)
        serializable = {
            "run": self.metrics["run"],
            "events": self.metrics["events"],
            "status_history": self.metrics["status_history"],
            "incidents": list(self.metrics["incidents"].values()),
            "ambulances": list(self.metrics["ambulances"].values()),
            "experimental": self.metrics["experimental"],
        }
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(serializable, indent=2), encoding='utf-8')

    def run(self) -> None:
        binary = "sumo-gui" if self.settings.use_gui else "sumo"
        steps_executed = 0
        traci.start(
            [
                binary,
                "-c",
                str(self.settings.sumocfg_path),
                "--start",
                "--seed",
                str(self.settings.seed),
            ]
        )
        try:
            self._bootstrap()
            for step in range(self.settings.max_steps):
                try:
                    traci.simulationStep()
                except traci.exceptions.FatalTraCIError:
                    print(f"SUMO closed at step {step}; stopping the simulation loop gracefully.")
                    break
                self._tick(step)
                steps_executed = step + 1
            print(
                "Completed simulation.",
                f"incidents={sum(1 for incident in self.incidents.values() if incident.completed)}",
                f"ambulances={len(self.ambulances)}",
            )
        finally:
            if traci.isLoaded():
                try:
                    self._clear_ambulance_route_visuals()
                except (traci.TraCIException, traci.exceptions.FatalTraCIError):
                    pass
                try:
                    self._clear_green_corridor_visuals()
                except (traci.TraCIException, traci.exceptions.FatalTraCIError):
                    pass
                try:
                    self.green_corridor.shutdown()
                except (traci.TraCIException, traci.exceptions.FatalTraCIError):
                    pass
            self.experimental.shutdown()
            self._flush_metrics(steps_executed)
            if traci.isLoaded():
                try:
                    traci.close(False)
                except (traci.TraCIException, traci.exceptions.FatalTraCIError):
                    pass

    def _bootstrap(self) -> None:
        self._define_vehicle_types()
        self._publish_hospitals()
        self._spawn_ambulances()
        print(
            "Loaded Pune emergency simulation with",
            f"{len(self.hospitals)} hospitals and {len(self.ambulances)} ambulances.",
        )

    def _tick(self, step: int) -> None:
        self.experimental.tick(step)
        self._decay_hotspots(step)
        self._maybe_spawn_incident(step)
        self._dispatch_incidents(step)
        self._reposition_idle_ambulances(step)
        for ambulance in self.ambulances.values():
            self._tick_ambulance(ambulance, step)
        self._refresh_ambulance_route_visuals()
        self.green_corridor.tick(step)
        self._refresh_green_corridor_visuals()
        self._cleanup_finished_incidents()
        if step % self.settings.status_every == 0:
            self._print_status(step)

    def _define_vehicle_types(self) -> None:
        self._ensure_vehicle_type_shape("DEFAULT_VEHTYPE", "passenger", "passenger")
        self._ensure_vehicle_type_shape("passenger", "passenger", "passenger", copy_from="DEFAULT_VEHTYPE")
        self._ensure_vehicle_type_shape("ambulance", "emergency", "emergency", copy_from="DEFAULT_VEHTYPE")
        traci.vehicletype.setColor("ambulance", AMBULANCE_IDLE)
        traci.vehicletype.setLength("ambulance", 7.0)
        traci.vehicletype.setMaxSpeed("ambulance", 40.0)
        traci.vehicletype.setAccel("ambulance", 3.5)
        traci.vehicletype.setDecel("ambulance", 6.5)
        traci.vehicletype.setEmergencyDecel("ambulance", 9.0)
        traci.vehicletype.setSpeedFactor("ambulance", 1.7)
        traci.vehicletype.setVehicleClass("ambulance", "emergency")
        traci.vehicletype.setParameter("ambulance", "guiShape", "emergency")
        traci.vehicletype.setShapeClass("ambulance", "emergency")

    def _publish_hospitals(self) -> None:
        for hospital in self.hospitals:
            traci.poi.add(
                hospital.hospital_id,
                hospital.anchor.x,
                hospital.anchor.y,
                HOSPITAL_COLOR,
                poiType="hospital",
                layer=4,
                width=18,
                height=18,
            )

    def _spawn_ambulances(self) -> None:
        if not self.hospitals:
            raise RuntimeError("No hospitals could be derived from the Pune OSM map.")
        for index in range(self.settings.ambulance_count):
            hospital = self.hospitals[index % len(self.hospitals)]
            vehicle_id = f"amb_{index + 1}"
            patrol_target = self._pick_patrol_edge(hospital.anchor.edge_id)
            route_edges = self._find_route(hospital.anchor.edge_id, patrol_target, "ambulance")
            route_id = self._new_route_id("ambulance_spawn")
            traci.route.add(route_id, route_edges)
            traci.vehicle.add(
                vehicle_id,
                route_id,
                typeID="ambulance",
                depart="now",
                departLane="best",
                departPos="random_free",
                departSpeed="max",
            )
            traci.vehicle.setColor(vehicle_id, AMBULANCE_IDLE)
            agent = AmbulanceAgent(
                vehicle_id=vehicle_id,
                home_hospital_id=hospital.hospital_id,
                patrol_target_edge=patrol_target,
                intent=AgentIntent(
                    kind="spawn_patrol",
                    target_edge_id=patrol_target,
                    reason=f"Initial patrol from {hospital.name}",
                ),
                last_deliberation_step=0,
            )
            agent.remember(0, f"Spawned at {hospital.name}")
            self.ambulances[vehicle_id] = agent
            record = self._ensure_ambulance_metrics(vehicle_id, hospital.hospital_id)
            if record["spawn_step"] is None:
                record["spawn_step"] = 0
            record["home_hospital_name"] = hospital.name
            record["spawn_source"] = "initial"
            self._sync_ambulance_metrics(agent)
            self._record_event(
                0,
                "ambulance_spawned",
                ambulance_id=vehicle_id,
                home_hospital_id=hospital.hospital_id,
                home_hospital_name=hospital.name,
                patrol_target_edge=patrol_target,
                source="initial",
            )

    def _maybe_spawn_incident(self, step: int) -> None:
        open_incidents = [incident for incident in self.incidents.values() if not incident.completed]
        if len(open_incidents) >= self.settings.max_open_incidents or step < self.next_incident_step:
            return

        incident = self._create_incident_from_existing_vehicle(step)
        if incident is None:
            incident = self._create_incident_from_poi(step)
        if incident is None:
            self.next_incident_step = step + self.experimental.adjust_incident_interval(20, step)
            return

        self.incidents[incident.incident_id] = incident
        base_interval = self.rng.randint(
            self.settings.incident_interval_min,
            self.settings.incident_interval_max,
        )
        self.next_incident_step = step + self.experimental.adjust_incident_interval(
            base_interval,
            step,
            incident.edge_id,
        )
        print(f"[{step}] New severity-{incident.severity} incident at edge {incident.edge_id}")

    def _create_incident_from_existing_vehicle(self, step: int) -> Incident | None:
        candidates = []
        for vehicle_id in traci.vehicle.getIDList():
            if vehicle_id.startswith("amb_"):
                continue
            if any(
                incident.patient_vehicle_id == vehicle_id and not incident.completed
                for incident in self.incidents.values()
            ):
                continue
            edge_id = traci.vehicle.getRoadID(vehicle_id)
            if not self._is_regular_edge(edge_id):
                continue
            candidates.append(vehicle_id)

        if not candidates:
            return None

        vehicle_id = self.experimental.choose_incident_vehicle(
            candidates,
            lambda current_vehicle_id: traci.vehicle.getRoadID(current_vehicle_id),
            step,
        )
        if vehicle_id is None:
            vehicle_id = self.rng.choice(candidates)
        edge_id = traci.vehicle.getRoadID(vehicle_id)
        lane_id = traci.vehicle.getLaneID(vehicle_id)
        lane_index = traci.vehicle.getLaneIndex(vehicle_id)
        lane_length = traci.lane.getLength(lane_id)
        current_pos = max(5.0, min(traci.vehicle.getLanePosition(vehicle_id), max(5.0, lane_length - 5.0)))
        stop_pos = min(current_pos + 25.0, max(5.0, lane_length - 5.0))
        if stop_pos - current_pos < 10.0:
            return None
        x, y = traci.vehicle.getPosition(vehicle_id)

        traci.vehicle.setColor(vehicle_id, PATIENT_COLOR)
        try:
            traci.vehicle.setStop(
                vehicle_id,
                edge_id,
                pos=stop_pos,
                laneIndex=lane_index,
                duration=self.settings.patient_stop_duration,
            )
        except traci.TraCIException:
            return None
        return self._register_incident(step, vehicle_id, edge_id, lane_id, stop_pos, x, y)

    def _create_incident_from_poi(self, step: int) -> Incident | None:
        anchor = self.experimental.choose_incident_anchor(self.drivable_edges, step)
        if anchor is None:
            anchor = self._random_anchor()
        return self._register_incident(
            step,
            "",
            anchor.edge_id,
            anchor.lane_id,
            anchor.pos,
            anchor.x,
            anchor.y,
        )

    def _register_incident(
        self,
        step: int,
        patient_vehicle_id: str,
        edge_id: str,
        lane_id: str,
        pos: float,
        x: float,
        y: float,
    ) -> Incident:
        self.incident_counter += 1
        incident_id = f"incident_{self.incident_counter}"
        severity = self.experimental.adjust_severity(self._sample_incident_severity(), edge_id, step)
        poi_id = f"{incident_id}_poi"
        traci.poi.add(
            poi_id,
            x,
            y,
            INCIDENT_COLOR,
            poiType="incident",
            layer=5,
            width=14 + severity * 2,
            height=14 + severity * 2,
        )
        responders_required = self._responders_for_severity(severity)
        self._remember_hotspot(edge_id, severity * self.settings.hotspot_memory_boost)
        incident = Incident(
            incident_id=incident_id,
            edge_id=edge_id,
            lane_id=lane_id,
            pos=pos,
            x=x,
            y=y,
            poi_id=poi_id,
            patient_vehicle_id=patient_vehicle_id,
            created_step=step,
            responders_required=responders_required,
            severity=severity,
        )
        incident_record = self._ensure_incident_metrics(incident_id)
        incident_context = self.experimental.incident_context(edge_id, step)
        incident_record.update(
            {
                "status": "open",
                "source": "vehicle" if patient_vehicle_id else "poi",
                "patient_vehicle_id": patient_vehicle_id or None,
                "edge_id": edge_id,
                "lane_id": lane_id,
                "pos": pos,
                "x": x,
                "y": y,
                "created_step": step,
                "severity": severity,
                "responders_required": responders_required,
                "district_id": incident_context["district_id"],
                "operational_hour": incident_context["operational_hour"],
                "weather": incident_context["weather"],
                "district_weight": incident_context["district_weight"],
                "active_events": incident_context["active_events"],
            }
        )
        self._record_event(
            step,
            "incident_created",
            incident_id=incident_id,
            source=incident_record["source"],
            edge_id=edge_id,
            severity=severity,
            responders_required=responders_required,
            district_id=incident_context["district_id"],
            weather=incident_context["weather"],
        )
        return incident

    def _dispatch_incidents(self, step: int) -> None:
        available = [agent for agent in self.ambulances.values() if agent.available]
        open_incidents = [incident for incident in self.incidents.values() if not incident.completed]
        if not available or not open_incidents:
            return

        assigned_ambulances: set[str] = set()
        ranked_open_incidents = sorted(
            open_incidents,
            key=lambda incident: (incident.severity, step - incident.created_step),
            reverse=True,
        )

        if self.experimental.rl_enabled:
            for incident in ranked_open_incidents:
                if incident.primary_ambulance_id is not None:
                    continue
                candidate_rows: list[dict[str, object]] = []
                for ambulance in available:
                    if ambulance.vehicle_id in assigned_ambulances or not ambulance.available:
                        continue
                    score, reason = self._score_incident_option(ambulance, incident, "primary", step)
                    eta = self._estimate_travel_steps(
                        self._resolve_vehicle_edge(ambulance.vehicle_id) or incident.edge_id,
                        incident.edge_id,
                        "ambulance",
                        minimum=25,
                    )
                    candidate_rows.append(
                        {
                            "vehicle_id": ambulance.vehicle_id,
                            "score": score,
                            "reason": reason,
                            "eta": eta,
                            "coverage_pressure": self._coverage_pressure(ambulance.home_hospital_id),
                        }
                    )
                candidate_rows.sort(key=lambda row: float(row["score"]), reverse=True)
                chosen_row, policy_details = self.experimental.choose_primary_candidate(
                    incident_id=incident.incident_id,
                    incident_edge_id=incident.edge_id,
                    severity=incident.severity,
                    open_incidents=len(open_incidents),
                    candidate_rows=candidate_rows,
                    step=step,
                )
                if chosen_row is None:
                    continue
                ambulance = self.ambulances[str(chosen_row["vehicle_id"])]
                if ambulance.vehicle_id in assigned_ambulances or not ambulance.available:
                    continue
                reason = str(chosen_row["reason"])
                if policy_details.get("policy") == "rl_dispatch":
                    reason = (
                        f"{reason}; rl_state={policy_details['state_key']} "
                        f"choice={policy_details['action_index']}"
                    )
                self._assign_ambulance(
                    ambulance,
                    incident,
                    "primary",
                    step,
                    float(chosen_row["score"]),
                    reason,
                )
                assigned_ambulances.add(ambulance.vehicle_id)

        bids: list[tuple[float, str, str, str, str]] = []
        for ambulance in available:
            if ambulance.vehicle_id in assigned_ambulances or not ambulance.available:
                continue
            for incident in ranked_open_incidents:
                if incident.primary_ambulance_id is None:
                    score, reason = self._score_incident_option(ambulance, incident, "primary", step)
                    bids.append((score, ambulance.vehicle_id, incident.incident_id, "primary", reason))
                if incident.primary_ambulance_id is not None and incident.needs_more_responders:
                    score, reason = self._score_incident_option(ambulance, incident, "support", step)
                    bids.append((score, ambulance.vehicle_id, incident.incident_id, "support", reason))

        bids.sort(reverse=True)
        for score, vehicle_id, incident_id, role, reason in bids:
            if vehicle_id in assigned_ambulances:
                continue
            ambulance = self.ambulances[vehicle_id]
            if not ambulance.available:
                continue
            incident = self.incidents.get(incident_id)
            if incident is None or incident.completed:
                continue
            if role == "primary" and incident.primary_ambulance_id is not None:
                continue
            if role == "support":
                if incident.primary_ambulance_id is None or not incident.needs_more_responders:
                    continue
            self._assign_ambulance(ambulance, incident, role, step, score, reason)
            assigned_ambulances.add(vehicle_id)

    def _score_incident_option(
        self,
        ambulance: AmbulanceAgent,
        incident: Incident,
        role: str,
        step: int,
    ) -> tuple[float, str]:
        current_edge = self._resolve_vehicle_edge(ambulance.vehicle_id) or incident.edge_id
        eta = self._estimate_travel_steps(current_edge, incident.edge_id, "ambulance", minimum=25)
        age = step - incident.created_step
        hotspot_score = self.edge_hotspots.get(incident.edge_id, 0.0)
        experience_bonus = min(ambulance.completed_missions, 5) * 2.0
        role_bias = 115.0 if role == "primary" else 82.0
        coverage_penalty = self._coverage_pressure(ambulance.home_hospital_id) * 6.0
        experimental_adjustment = self.experimental.dispatch_score_adjustment(
            incident_edge_id=incident.edge_id,
            severity=incident.severity,
            step=step,
        )
        score = (
            role_bias
            + incident.severity * 52.0
            + age * 0.65
            + hotspot_score * 10.0
            + experience_bonus
            + experimental_adjustment
            - eta * 0.85
            - coverage_penalty
        )
        reason = (
            f"{role} severity={incident.severity} eta={eta} age={age} "
            f"hotspot={hotspot_score:.1f} exp={experimental_adjustment:.1f}"
        )
        return score, reason

    def _assign_ambulance(
        self,
        ambulance: AmbulanceAgent,
        incident: Incident,
        role: str,
        step: int,
        score: float,
        reason: str,
    ) -> None:
        ambulance.state = "responding"
        ambulance.assigned_incident_id = incident.incident_id
        ambulance.role = role
        ambulance.target_hospital_id = None
        ambulance.dwell_until_step = None
        ambulance.arrival_due_step = step + self._estimate_travel_steps(
            self._resolve_vehicle_edge(ambulance.vehicle_id) or incident.edge_id,
            incident.edge_id,
            "ambulance",
            minimum=30,
        )
        ambulance.intent = AgentIntent(
            kind=f"respond_{role}",
            target_edge_id=incident.edge_id,
            target_incident_id=incident.incident_id,
            score=score,
            reason=reason,
        )
        ambulance.last_deliberation_step = step
        ambulance.remember(step, f"Intent {ambulance.intent.kind}: {reason}")
        if role == "primary":
            incident.primary_ambulance_id = ambulance.vehicle_id
        else:
            incident.support_ambulance_ids.append(ambulance.vehicle_id)
        self._change_target(ambulance.vehicle_id, incident.edge_id)
        traci.vehicle.setColor(
            ambulance.vehicle_id,
            AMBULANCE_ACTIVE if role == "primary" else AMBULANCE_SUPPORT,
        )
        self._release_vehicle(ambulance.vehicle_id)
        incident_record = self._ensure_incident_metrics(incident.incident_id)
        if incident_record["first_assignment_step"] is None:
            incident_record["first_assignment_step"] = step
        incident_record["status"] = "dispatched"
        incident_record["assignments"].append(
            {
                "ambulance_id": ambulance.vehicle_id,
                "role": role,
                "step": step,
                "score": round(score, 2),
                "reason": reason,
                "eta_due_step": ambulance.arrival_due_step,
            }
        )
        ambulance_record = self._ensure_ambulance_metrics(ambulance.vehicle_id, ambulance.home_hospital_id)
        ambulance_record["assignments"] += 1
        self._sync_ambulance_metrics(ambulance)
        self._record_event(
            step,
            "ambulance_assigned",
            incident_id=incident.incident_id,
            ambulance_id=ambulance.vehicle_id,
            role=role,
            score=round(score, 2),
            reason=reason,
        )
        self.experimental.on_patrol_assignment(
            ambulance_id=ambulance.vehicle_id,
            step=step,
            eta_steps=max(0, (ambulance.arrival_due_step or step) - step),
            primary=role == "primary",
            severity=incident.severity,
        )

    def _reposition_idle_ambulances(self, step: int) -> None:
        available = [agent for agent in self.ambulances.values() if agent.available]
        if not available:
            return

        reservations: dict[str, int] = {}
        for agent in available:
            target = agent.patrol_target_edge or agent.intent.target_edge_id
            if target:
                reservations[target] = reservations.get(target, 0) + 1

        for ambulance in available:
            if not self._should_deliberate(ambulance, step):
                continue
            intent = self._choose_patrol_intent(ambulance, step, reservations)
            if intent.target_edge_id is None:
                continue
            reservations[intent.target_edge_id] = reservations.get(intent.target_edge_id, 0) + 1
            self._apply_patrol_intent(ambulance, intent, step)

    def _choose_patrol_intent(
        self,
        ambulance: AmbulanceAgent,
        step: int,
        reservations: dict[str, int],
    ) -> AgentIntent:
        current_edge = self._resolve_vehicle_edge(ambulance.vehicle_id) or ambulance.patrol_target_edge
        if current_edge is None:
            current_edge = self.hospitals_by_id[ambulance.home_hospital_id].anchor.edge_id

        options: list[AgentIntent] = []
        seen_edges: set[str] = set()

        hotspot_edges = [
            edge_id
            for edge_id, score in sorted(
                self.edge_hotspots.items(),
                key=lambda item: item[1],
                reverse=True,
            )[:3]
            if score >= self.settings.hotspot_min_score
        ]
        for edge_id in hotspot_edges:
            if edge_id == current_edge or edge_id in seen_edges:
                continue
            seen_edges.add(edge_id)
            options.append(
                self._score_patrol_option(
                    ambulance,
                    current_edge,
                    edge_id,
                    "stage_hotspot",
                    reservations,
                )
            )

        for hospital in self.hospitals:
            edge_id = hospital.anchor.edge_id
            if edge_id == current_edge or edge_id in seen_edges:
                continue
            seen_edges.add(edge_id)
            options.append(
                self._score_patrol_option(
                    ambulance,
                    current_edge,
                    edge_id,
                    "cover_hospital",
                    reservations,
                )
            )

        for edge_id in self.staging_edges:
            if edge_id == current_edge or edge_id in seen_edges:
                continue
            seen_edges.add(edge_id)
            options.append(
                self._score_patrol_option(
                    ambulance,
                    current_edge,
                    edge_id,
                    "stage_grid",
                    reservations,
                )
            )

        explore_edge = self._pick_patrol_edge(current_edge)
        if explore_edge not in seen_edges:
            options.append(
                self._score_patrol_option(
                    ambulance,
                    current_edge,
                    explore_edge,
                    "explore",
                    reservations,
                )
            )

        if not options:
            return AgentIntent(kind="idle", reason="No patrol options available")
        options.sort(key=lambda option: option.score, reverse=True)
        if self.experimental.patrol_rl_enabled:
            candidate_rows = []
            for option in options:
                target_edge_id = option.target_edge_id
                if target_edge_id is None:
                    continue
                candidate_rows.append(
                    {
                        "intent": option,
                        "kind": option.kind,
                        "target_edge_id": target_edge_id,
                        "score": option.score,
                        "eta": self._estimate_travel_steps(current_edge, target_edge_id, "ambulance", minimum=12),
                        "coverage_gap": self._coverage_gap(target_edge_id, ambulance.vehicle_id),
                        "hotspot_score": self.edge_hotspots.get(target_edge_id, 0.0),
                    }
                )
            chosen_row, policy_details = self.experimental.choose_patrol_candidate(
                ambulance_id=ambulance.vehicle_id,
                current_edge_id=current_edge,
                open_incidents=sum(1 for incident in self.incidents.values() if not incident.completed),
                candidate_rows=candidate_rows,
                step=step,
            )
            if chosen_row is not None:
                chosen_intent = chosen_row["intent"]
                if policy_details.get("policy") == "rl_patrol":
                    chosen_intent.reason = (
                        f"{chosen_intent.reason}; rl_state={policy_details['state_key']} "
                        f"choice={policy_details['action_index']}"
                    )
                return chosen_intent
        return options[0]

    def _score_patrol_option(
        self,
        ambulance: AmbulanceAgent,
        current_edge: str,
        target_edge: str,
        kind: str,
        reservations: dict[str, int],
    ) -> AgentIntent:
        eta = self._estimate_travel_steps(current_edge, target_edge, "ambulance", minimum=12)
        crowding = reservations.get(target_edge, 0)
        hotspot_score = self.edge_hotspots.get(target_edge, 0.0)

        if kind == "stage_hotspot":
            score = 92.0 + hotspot_score * 28.0 - eta * 0.55 - crowding * 20.0
            reason = f"Stage on hotspot edge; heat={hotspot_score:.1f}, eta={eta}"
        elif kind == "cover_hospital":
            coverage_gap = self._coverage_gap(target_edge, ambulance.vehicle_id)
            score = 74.0 + coverage_gap * 32.0 - eta * 0.45 - crowding * 16.0
            reason = f"Protect hospital corridor; gap={coverage_gap:.2f}, eta={eta}"
        elif kind == "stage_grid":
            spread_gap = self._coverage_gap(target_edge, ambulance.vehicle_id)
            score = 58.0 + spread_gap * 20.0 - eta * 0.40 - crowding * 14.0
            reason = f"Balance city coverage; gap={spread_gap:.2f}, eta={eta}"
        else:
            score = 38.0 + self.rng.random() * 4.0 - eta * 0.35 - crowding * 8.0
            reason = f"Explore a fresh patrol lane; eta={eta}"

        return AgentIntent(
            kind=kind,
            target_edge_id=target_edge,
            score=score,
            reason=reason,
        )

    def _apply_patrol_intent(self, ambulance: AmbulanceAgent, intent: AgentIntent, step: int) -> None:
        target_changed = ambulance.patrol_target_edge != intent.target_edge_id or ambulance.intent.kind != intent.kind
        ambulance.intent = intent
        ambulance.patrol_target_edge = intent.target_edge_id
        ambulance.last_deliberation_step = step
        if intent.target_edge_id is not None:
            self._change_target(ambulance.vehicle_id, intent.target_edge_id)
        if target_changed:
            ambulance.remember(step, f"Intent {intent.kind}: {intent.reason}")
        self._sync_ambulance_metrics(ambulance)

    def _tick_ambulance(self, ambulance: AmbulanceAgent, step: int) -> None:
        if ambulance.vehicle_id not in traci.vehicle.getIDList():
            incident = self.incidents.get(ambulance.assigned_incident_id or "")
            if (
                incident is not None
                and not incident.completed
                and incident.picked_up
                and ambulance.state in {"to_hospital", "handover"}
            ):
                ambulance.remember(step, f"Delivered patient from {incident.incident_id} after vehicle left network")
                self._finalize_incident_completion(
                    ambulance,
                    incident,
                    step,
                    "vehicle_removed_after_delivery",
                )
                self._reset_to_patrol(ambulance, step, "Vehicle removed after delivery")
            else:
                self._reset_to_patrol(ambulance, step, "Vehicle removed from network")
            return

        if ambulance.state == "patrolling":
            self._tick_patrolling(ambulance, step)
            return

        incident = self.incidents.get(ambulance.assigned_incident_id or "")
        if incident is None or incident.completed:
            self._reset_to_patrol(ambulance, step, "Assignment cleared")
            return

        if ambulance.state == "responding":
            self.green_corridor.request(
                ambulance.vehicle_id,
                step,
                self.settings.green_corridor_distance,
            )
            distance = self._driving_distance(ambulance.vehicle_id, incident.edge_id, incident.pos)
            if (distance is not None and distance <= 12.0) or self._eta_due(ambulance, step):
                dwell = (
                    self.settings.primary_scene_steps
                    if ambulance.role == "primary"
                    else self.settings.support_scene_steps
                )
                ambulance.state = "on_scene"
                ambulance.arrival_due_step = None
                ambulance.dwell_until_step = step + dwell
                ambulance.remember(step, f"Arrived at {incident.incident_id}")
                incident_record = self._ensure_incident_metrics(incident.incident_id)
                if incident_record["first_arrival_step"] is None:
                    incident_record["first_arrival_step"] = step
                incident_record["status"] = "on_scene"
                incident_record["arrivals"].append(
                    {
                        "ambulance_id": ambulance.vehicle_id,
                        "role": ambulance.role,
                        "step": step,
                    }
                )
                self._sync_ambulance_metrics(ambulance)
                self._record_event(
                    step,
                    "ambulance_arrived_scene",
                    incident_id=incident.incident_id,
                    ambulance_id=ambulance.vehicle_id,
                    role=ambulance.role,
                )
            return

        if ambulance.state == "on_scene":
            if ambulance.dwell_until_step is None or step < ambulance.dwell_until_step:
                return
            if ambulance.role == "primary":
                self._pickup_patient(ambulance, incident, step)
            else:
                self._reset_to_patrol(ambulance, step, f"Support completed for {incident.incident_id}")
            return

        if ambulance.state == "to_hospital":
            self.green_corridor.request(
                ambulance.vehicle_id,
                step,
                self.settings.green_corridor_distance,
            )
            hospital = self.hospitals_by_id[ambulance.target_hospital_id or ambulance.home_hospital_id]
            distance = self._driving_distance(ambulance.vehicle_id, hospital.anchor.edge_id, hospital.anchor.pos)
            if (distance is not None and distance <= 14.0) or self._eta_due(ambulance, step):
                handover_details = self.experimental.begin_handover(
                    hospital.hospital_id,
                    step,
                    self.settings.hospital_handover_steps,
                )
                ambulance.state = "handover"
                ambulance.arrival_due_step = None
                ambulance.dwell_until_step = step + int(handover_details["duration"])
                ambulance.remember(step, f"Reached {hospital.name}")
                incident_record = self._ensure_incident_metrics(incident.incident_id)
                if incident_record["hospital_arrival_step"] is None:
                    incident_record["hospital_arrival_step"] = step
                incident_record["status"] = "handover"
                incident_record["hospital_id"] = hospital.hospital_id
                incident_record["hospital_name"] = hospital.name
                incident_record["hospital_queue_position"] = handover_details["queue_position"]
                incident_record["hospital_handover_duration"] = handover_details["duration"]
                incident_record["hospital_occupancy_ratio"] = handover_details["occupancy_ratio"]
                incident_record["hospital_staff_pressure"] = handover_details["staff_pressure"]
                self._sync_ambulance_metrics(ambulance)
                self._record_event(
                    step,
                    "ambulance_arrived_hospital",
                    incident_id=incident.incident_id,
                    ambulance_id=ambulance.vehicle_id,
                    hospital_id=hospital.hospital_id,
                    hospital_name=hospital.name,
                    queue_position=handover_details["queue_position"],
                    handover_duration=handover_details["duration"],
                )
            return

        if ambulance.state == "handover":
            if ambulance.dwell_until_step is None or step < ambulance.dwell_until_step:
                return
            self._complete_transport(ambulance, incident, step)

    def _tick_patrolling(self, ambulance: AmbulanceAgent, step: int) -> None:
        traci.vehicle.setColor(ambulance.vehicle_id, AMBULANCE_IDLE)
        self._release_vehicle(ambulance.vehicle_id)
        if ambulance.patrol_target_edge is None and self._should_deliberate(ambulance, step):
            intent = self._choose_patrol_intent(ambulance, step, {})
            if intent.target_edge_id is not None:
                self._apply_patrol_intent(ambulance, intent, step)
        self._sync_ambulance_metrics(ambulance)

    def _pickup_patient(self, ambulance: AmbulanceAgent, incident: Incident, step: int) -> None:
        if incident.patient_vehicle_id and incident.patient_vehicle_id in traci.vehicle.getIDList():
            traci.vehicle.remove(incident.patient_vehicle_id)
        if incident.poi_id:
            traci.poi.remove(incident.poi_id)
            incident.poi_id = ""
        incident.picked_up = True
        hospital = self._choose_hospital_for_incident(incident)
        incident.hospital_id = hospital.hospital_id
        ambulance.target_hospital_id = hospital.hospital_id
        ambulance.state = "to_hospital"
        ambulance.arrival_due_step = step + self._estimate_travel_steps(
            incident.edge_id,
            hospital.anchor.edge_id,
            "ambulance",
            minimum=40,
        )
        ambulance.dwell_until_step = None
        ambulance.intent = AgentIntent(
            kind="transport_patient",
            target_edge_id=hospital.anchor.edge_id,
            target_incident_id=incident.incident_id,
            reason=f"Transport patient to {hospital.name}",
        )
        ambulance.last_deliberation_step = step
        ambulance.remember(step, f"Intent transport_patient: {ambulance.intent.reason}")
        incident_record = self._ensure_incident_metrics(incident.incident_id)
        incident_record.update(
            {
                "status": "transporting",
                "picked_up_step": step,
                "hospital_id": hospital.hospital_id,
                "hospital_name": hospital.name,
            }
        )
        self._sync_ambulance_metrics(ambulance)
        self._record_event(
            step,
            "patient_picked_up",
            incident_id=incident.incident_id,
            ambulance_id=ambulance.vehicle_id,
            hospital_id=hospital.hospital_id,
            hospital_name=hospital.name,
        )
        self._release_vehicle(ambulance.vehicle_id)
        self._change_target(ambulance.vehicle_id, hospital.anchor.edge_id)

        for support_id in list(incident.support_ambulance_ids):
            support = self.ambulances.get(support_id)
            if support and support.vehicle_id != ambulance.vehicle_id:
                self._record_event(
                    step,
                    "support_released",
                    incident_id=incident.incident_id,
                    ambulance_id=support.vehicle_id,
                )
                self._reset_to_patrol(support, step, f"Scene released from {incident.incident_id}")
        incident.support_ambulance_ids.clear()

    def _complete_transport(self, ambulance: AmbulanceAgent, incident: Incident, step: int) -> None:
        if incident.hospital_id:
            self.experimental.finish_handover(incident.hospital_id, step)
        ambulance.remember(step, f"Delivered patient from {incident.incident_id}")
        self._finalize_incident_completion(ambulance, incident, step, "hospital_handover")
        self._reset_to_patrol(ambulance, step, "Ready for next incident")

    def _reset_to_patrol(self, ambulance: AmbulanceAgent, step: int, reason: str) -> None:
        self._clear_incident_assignment(ambulance)
        ambulance.state = "patrolling"
        ambulance.assigned_incident_id = None
        ambulance.role = "idle"
        ambulance.target_hospital_id = None
        ambulance.dwell_until_step = None
        ambulance.arrival_due_step = None
        ambulance.patrol_target_edge = None
        ambulance.intent = AgentIntent(kind="idle", reason=reason)
        ambulance.last_deliberation_step = step - self.settings.deliberation_interval
        if ambulance.vehicle_id not in traci.vehicle.getIDList():
            self._respawn_ambulance(ambulance, step, reason)
            return
        traci.vehicle.setColor(ambulance.vehicle_id, AMBULANCE_IDLE)
        self._release_vehicle(ambulance.vehicle_id)
        ambulance.remember(step, reason)
        self._sync_ambulance_metrics(ambulance)

    def _respawn_ambulance(self, ambulance: AmbulanceAgent, step: int, reason: str) -> None:
        hospital = self.hospitals_by_id.get(ambulance.home_hospital_id, self.hospitals[0])
        patrol_target = self._pick_patrol_edge(hospital.anchor.edge_id)
        route_edges = self._find_route(hospital.anchor.edge_id, patrol_target, "ambulance")
        route_id = self._new_route_id("ambulance_respawn")
        traci.route.add(route_id, route_edges)
        traci.vehicle.add(
            ambulance.vehicle_id,
            route_id,
            typeID="ambulance",
            depart="now",
            departLane="best",
            departPos="random_free",
            departSpeed="max",
        )
        traci.vehicle.setColor(ambulance.vehicle_id, AMBULANCE_IDLE)
        ambulance.patrol_target_edge = patrol_target
        ambulance.intent = AgentIntent(
            kind="respawn_patrol",
            target_edge_id=patrol_target,
            reason=f"Respawned at {hospital.name}",
        )
        ambulance.last_deliberation_step = step
        ambulance.remember(step, f"{reason}; respawned at {hospital.name}")
        record = self._ensure_ambulance_metrics(ambulance.vehicle_id, ambulance.home_hospital_id)
        record["respawns"] += 1
        record["last_respawn_step"] = step
        record["home_hospital_name"] = hospital.name
        self._sync_ambulance_metrics(ambulance)
        self._record_event(
            step,
            "ambulance_respawned",
            ambulance_id=ambulance.vehicle_id,
            home_hospital_id=hospital.hospital_id,
            home_hospital_name=hospital.name,
            patrol_target_edge=patrol_target,
            reason=reason,
        )

    def _clear_incident_assignment(self, ambulance: AmbulanceAgent) -> None:
        incident = self.incidents.get(ambulance.assigned_incident_id or "")
        if incident is None:
            return
        if incident.primary_ambulance_id == ambulance.vehicle_id:
            incident.primary_ambulance_id = None
        incident.support_ambulance_ids = [
            vehicle_id
            for vehicle_id in incident.support_ambulance_ids
            if vehicle_id != ambulance.vehicle_id
        ]

    def _choose_hospital_for_incident(self, incident: Incident) -> Hospital:
        choices = []
        for hospital in self.hospitals:
            route = traci.simulation.findRoute(
                incident.edge_id,
                hospital.anchor.edge_id,
                vType="ambulance",
            )
            if route.edges:
                choices.append((route.travelTime, hospital))
        if not choices:
            return self.hospitals[0]
        hospital, _ = self.experimental.choose_hospital(
            incident.incident_id,
            incident.primary_ambulance_id or "",
            incident.edge_id,
            choices,
            incident.severity,
            self.experimental.current_step,
        )
        return hospital

    def _cleanup_finished_incidents(self) -> None:
        for incident in self.incidents.values():
            if incident.completed:
                incident.primary_ambulance_id = None
                incident.support_ambulance_ids.clear()

    def _print_status(self, step: int) -> None:
        self._record_status_snapshot(step)
        snapshot = self.metrics["status_history"][-1]
        top_hotspot = "none"
        if snapshot["top_hotspot_edge"]:
            top_hotspot = f"{snapshot['top_hotspot_edge']}({snapshot['top_hotspot_score']:.1f})"
        print(
            f"[{step}] vehicles={snapshot['vehicles']} "
            f"open_incidents={snapshot['open_incidents']} active_ambulances={snapshot['active_ambulances']} "
            f"top_hotspot={top_hotspot} hour={snapshot['operational_hour']} weather={snapshot['weather']}"
        )

    def _change_target(self, vehicle_id: str, target_edge_id: str) -> None:
        if vehicle_id not in traci.vehicle.getIDList():
            return
        current_edge = self._resolve_vehicle_edge(vehicle_id)
        if current_edge is None or current_edge == target_edge_id:
            return
        try:
            traci.vehicle.changeTarget(vehicle_id, target_edge_id)
        except traci.TraCIException:
            return

    def _find_route(self, from_edge: str, to_edge: str, vehicle_type: str) -> list[str]:
        if from_edge == to_edge:
            alternative = self._pick_patrol_edge(from_edge)
            if alternative != from_edge:
                to_edge = alternative
        try:
            route = traci.simulation.findRoute(from_edge, to_edge, vType=vehicle_type)
        except traci.TraCIException:
            return [from_edge]
        if route.edges:
            return list(route.edges)
        return [from_edge]

    def _pick_patrol_edge(self, current_edge: str | None) -> str:
        if not self.drivable_edges:
            raise RuntimeError("No drivable edges available in the network.")
        candidates = self.drivable_edges[:]
        self.rng.shuffle(candidates)
        if current_edge is None or not self._is_regular_edge(current_edge):
            return candidates[0].getID()
        for edge in candidates:
            if edge.getID() == current_edge:
                continue
            distance = self._edge_anchor_distance(current_edge, edge.getID())
            if distance >= self.settings.patrol_hop_min_distance:
                return edge.getID()
        return candidates[0].getID()

    def _random_anchor(self):
        edge = self.rng.choice(self.drivable_edges)
        return build_anchor_from_edge(edge)

    def _driving_distance(self, vehicle_id: str, edge_id: str, pos: float) -> float | None:
        current_edge = self._resolve_vehicle_edge(vehicle_id)
        if current_edge is None:
            return None
        current_pos = self._resolve_vehicle_pos(vehicle_id, current_edge)
        try:
            distance = traci.simulation.getDistanceRoad(current_edge, current_pos, edge_id, pos, True)
        except traci.TraCIException:
            try:
                distance = traci.vehicle.getDrivingDistance(vehicle_id, edge_id, pos)
            except traci.TraCIException:
                return None
        return None if distance < 0 else distance

    def _resolve_vehicle_edge(self, vehicle_id: str) -> str | None:
        current_edge = traci.vehicle.getRoadID(vehicle_id)
        if self._is_regular_edge(current_edge):
            return current_edge
        route = traci.vehicle.getRoute(vehicle_id)
        route_index = max(0, traci.vehicle.getRouteIndex(vehicle_id))
        for edge in route[route_index:]:
            if self._is_regular_edge(edge):
                return edge
        return None

    def _resolve_vehicle_pos(self, vehicle_id: str, current_edge: str) -> float:
        active_edge = traci.vehicle.getRoadID(vehicle_id)
        if active_edge == current_edge:
            return max(0.0, traci.vehicle.getLanePosition(vehicle_id))
        return 0.0

    def _estimate_travel_steps(self, from_edge: str, to_edge: str, vehicle_type: str, minimum: int) -> int:
        try:
            route = traci.simulation.findRoute(from_edge, to_edge, vType=vehicle_type)
        except traci.TraCIException:
            return minimum * 2
        if not route.edges:
            return minimum * 2
        multiplier = self.experimental.travel_time_multiplier(from_edge, to_edge, self.experimental.current_step)
        return max(minimum, int(route.travelTime * multiplier))

    def _eta_due(self, ambulance: AmbulanceAgent, step: int) -> bool:
        return ambulance.arrival_due_step is not None and step >= ambulance.arrival_due_step


    def _sample_incident_severity(self) -> int:
        roll = self.rng.random()
        if roll < 0.55:
            return 1
        if roll < 0.85:
            return 2
        return 3

    def _responders_for_severity(self, severity: int) -> int:
        if not self.ambulances:
            return 1
        base = max(1, self.settings.responders_per_incident - 1)
        return min(len(self.ambulances), base + severity)

    def _remember_hotspot(self, edge_id: str, amount: float) -> None:
        self.edge_hotspots[edge_id] = self.edge_hotspots.get(edge_id, 0.0) + amount

    def _decay_hotspots(self, step: int) -> None:
        if step == 0 or step % self.settings.hotspot_decay_interval != 0:
            return
        for edge_id in list(self.edge_hotspots):
            decayed = self.edge_hotspots[edge_id] * self.settings.hotspot_decay
            if decayed < self.settings.hotspot_min_score:
                self.edge_hotspots.pop(edge_id, None)
            else:
                self.edge_hotspots[edge_id] = decayed

    def _should_deliberate(self, ambulance: AmbulanceAgent, step: int) -> bool:
        if ambulance.vehicle_id not in traci.vehicle.getIDList():
            return False
        if ambulance.patrol_target_edge is None:
            return True
        if step - ambulance.last_deliberation_step >= self.settings.deliberation_interval:
            return True
        current_edge = traci.vehicle.getRoadID(ambulance.vehicle_id)
        if current_edge == ambulance.patrol_target_edge:
            return True
        route = traci.vehicle.getRoute(ambulance.vehicle_id)
        route_index = traci.vehicle.getRouteIndex(ambulance.vehicle_id)
        return route_index >= len(route) - 2

    def _build_staging_edges(self) -> list[str]:
        if not self.drivable_edges:
            return []
        chosen: list[str] = []
        for hospital in self.hospitals:
            edge_id = hospital.anchor.edge_id
            if edge_id not in chosen:
                chosen.append(edge_id)

        stride = max(1, len(self.drivable_edges) // 80)
        sampled = [edge for index, edge in enumerate(self.drivable_edges) if index % stride == 0]
        while len(chosen) < len(self.hospitals) + self.settings.staging_edges_to_keep and sampled:
            best_edge_id = None
            best_gap = -1.0
            for edge in sampled:
                edge_id = edge.getID()
                if edge_id in chosen:
                    continue
                if not chosen:
                    best_edge_id = edge_id
                    break
                gap = min(self._edge_anchor_distance(edge_id, existing) for existing in chosen)
                if gap > best_gap:
                    best_gap = gap
                    best_edge_id = edge_id
            if best_edge_id is None:
                break
            chosen.append(best_edge_id)
            sampled = [edge for edge in sampled if edge.getID() != best_edge_id]
        return chosen

    def _anchor_for_edge(self, edge_id: str):
        if edge_id not in self.anchor_cache:
            self.anchor_cache[edge_id] = build_anchor_from_edge(self.net.getEdge(edge_id))
        return self.anchor_cache[edge_id]

    def _edge_anchor_distance(self, left_edge_id: str, right_edge_id: str) -> float:
        left = self._anchor_for_edge(left_edge_id)
        right = self._anchor_for_edge(right_edge_id)
        return ((left.x - right.x) ** 2 + (left.y - right.y) ** 2) ** 0.5

    def _coverage_gap(self, target_edge_id: str, exclude_vehicle_id: str | None = None) -> float:
        reference_edges = []
        for ambulance in self.ambulances.values():
            if ambulance.vehicle_id == exclude_vehicle_id:
                continue
            if ambulance.available:
                edge_id = ambulance.patrol_target_edge or self._resolve_vehicle_edge(ambulance.vehicle_id)
                if edge_id:
                    reference_edges.append(edge_id)
        if not reference_edges:
            return 2.0
        nearest = min(self._edge_anchor_distance(target_edge_id, edge_id) for edge_id in reference_edges)
        return min(2.0, nearest / max(1.0, self.settings.coverage_radius))

    def _coverage_pressure(self, hospital_id: str) -> float:
        hospital = self.hospitals_by_id.get(hospital_id)
        if hospital is None:
            return 0.0
        return self._coverage_gap(hospital.anchor.edge_id)

    def _snap_vehicle_to_location(
        self,
        vehicle_id: str,
        edge_id: str,
        lane_id: str,
        pos: float,
        x: float,
        y: float,
    ) -> None:
        if vehicle_id not in traci.vehicle.getIDList():
            return
        try:
            traci.vehicle.moveTo(vehicle_id, lane_id, pos)
            return
        except traci.TraCIException:
            pass
        lane_index = 0
        if "_" in lane_id:
            suffix = lane_id.rsplit("_", 1)[-1]
            if suffix.isdigit():
                lane_index = int(suffix)
        try:
            traci.vehicle.moveToXY(vehicle_id, edge_id, lane_index, x, y, keepRoute=1)
        except traci.TraCIException:
            return

    def _hold_vehicle(self, vehicle_id: str) -> None:
        try:
            traci.vehicle.setSpeed(vehicle_id, 0.0)
        except traci.TraCIException:
            return

    def _release_vehicle(self, vehicle_id: str) -> None:
        try:
            traci.vehicle.setSpeed(vehicle_id, -1)
        except traci.TraCIException:
            return

    def _edge_midpoint_distance(self, left_edge, right_edge) -> float:
        left = build_anchor_from_edge(left_edge)
        right = build_anchor_from_edge(right_edge)
        return ((left.x - right.x) ** 2 + (left.y - right.y) ** 2) ** 0.5

    @staticmethod
    def _is_regular_edge(edge_id: str) -> bool:
        return bool(edge_id) and not edge_id.startswith(":")

    def _new_route_id(self, prefix: str) -> str:
        self.route_counter += 1
        return f"{prefix}_{self.route_counter}"

    def _ensure_vehicle_type_shape(
        self,
        type_id: str,
        vehicle_class: str,
        shape_class: str,
        copy_from: str | None = None,
    ) -> None:
        if type_id not in traci.vehicletype.getIDList():
            if copy_from is None:
                return
            try:
                traci.vehicletype.copy(copy_from, type_id)
            except traci.TraCIException:
                return
        traci.vehicletype.setVehicleClass(type_id, vehicle_class)
        traci.vehicletype.setShapeClass(type_id, shape_class)
        traci.vehicletype.setParameter(type_id, "guiShape", shape_class)

    def _refresh_ambulance_route_visuals(self) -> None:
        if not self.settings.use_gui:
            return
        active_route_visuals: set[str] = set()
        for ambulance in self.ambulances.values():
            route_shape = self._build_ambulance_route_shape(ambulance)
            route_visual_id = self._route_visual_id(ambulance.vehicle_id)
            if len(route_shape) < 2:
                self._remove_route_visual(route_visual_id)
                continue
            color = self._route_visual_color(ambulance)
            try:
                if route_visual_id in self.route_visual_ids:
                    traci.polygon.setShape(route_visual_id, route_shape)
                    traci.polygon.setColor(route_visual_id, color)
                    traci.polygon.setLineWidth(route_visual_id, 5)
                else:
                    traci.polygon.add(
                        route_visual_id,
                        route_shape,
                        color,
                        fill=False,
                        polygonType="ambulance_route",
                        layer=6,
                        lineWidth=5,
                    )
                    self.route_visual_ids.add(route_visual_id)
            except traci.TraCIException:
                continue
            active_route_visuals.add(route_visual_id)
        for route_visual_id in list(self.route_visual_ids):
            if route_visual_id not in active_route_visuals:
                self._remove_route_visual(route_visual_id)

    def _build_ambulance_route_shape(self, ambulance: AmbulanceAgent) -> list[tuple[float, float]]:
        if ambulance.vehicle_id not in traci.vehicle.getIDList():
            return []
        if ambulance.state not in {"responding", "to_hospital"}:
            return []
        route = traci.vehicle.getRoute(ambulance.vehicle_id)
        if not route:
            return []
        route_index = max(0, traci.vehicle.getRouteIndex(ambulance.vehicle_id))
        vehicle_x, vehicle_y = traci.vehicle.getPosition(ambulance.vehicle_id)
        route_shape: list[tuple[float, float]] = [(float(vehicle_x), float(vehicle_y))]
        current_edge = traci.vehicle.getRoadID(ambulance.vehicle_id)

        for offset, edge_id in enumerate(route[route_index:]):
            if not self._is_regular_edge(edge_id):
                continue
            edge_shape = self._route_edge_shape(edge_id)
            if not edge_shape:
                continue
            if offset == 0 and current_edge == edge_id:
                edge_shape = self._trim_route_shape(edge_shape, route_shape[0])
            self._append_route_points(route_shape, edge_shape)

        if len(route_shape) >= 2:
            return route_shape

        if ambulance.intent.target_edge_id and self._is_regular_edge(ambulance.intent.target_edge_id):
            self._append_route_points(route_shape, self._route_edge_shape(ambulance.intent.target_edge_id))
        return route_shape if len(route_shape) >= 2 else []

    def _route_edge_shape(self, edge_id: str) -> list[tuple[float, float]]:
        try:
            edge = self.net.getEdge(edge_id)
        except KeyError:
            return []
        lane = next((lane for lane in edge.getLanes() if lane.allows("passenger")), edge.getLanes()[0])
        return [(float(x), float(y)) for x, y in lane.getShape()]

    def _trim_route_shape(
        self,
        shape: list[tuple[float, float]],
        current_point: tuple[float, float],
    ) -> list[tuple[float, float]]:
        if not shape:
            return []
        nearest_index = min(
            range(len(shape)),
            key=lambda index: (shape[index][0] - current_point[0]) ** 2 + (shape[index][1] - current_point[1]) ** 2,
        )
        return shape[nearest_index:]

    def _append_route_points(
        self,
        route_shape: list[tuple[float, float]],
        edge_shape: list[tuple[float, float]],
    ) -> None:
        for point in edge_shape:
            if not route_shape:
                route_shape.append(point)
                continue
            dx = route_shape[-1][0] - point[0]
            dy = route_shape[-1][1] - point[1]
            if (dx * dx + dy * dy) ** 0.5 <= 1.0:
                continue
            route_shape.append(point)

    def _route_visual_color(self, ambulance: AmbulanceAgent) -> Color:
        if ambulance.state == "to_hospital":
            return AMBULANCE_TRANSPORT_ROUTE
        if ambulance.state == "responding" and ambulance.role == "support":
            return AMBULANCE_SUPPORT
        if ambulance.state == "responding":
            return AMBULANCE_ACTIVE
        return AMBULANCE_PATROL_ROUTE

    def _route_visual_id(self, vehicle_id: str) -> str:
        return f"{vehicle_id}_route"

    def _remove_route_visual(self, route_visual_id: str) -> None:
        if route_visual_id not in self.route_visual_ids:
            return
        try:
            traci.polygon.remove(route_visual_id, layer=6)
        except traci.TraCIException:
            pass
        self.route_visual_ids.discard(route_visual_id)

    def _clear_ambulance_route_visuals(self) -> None:
        if not self.settings.use_gui or not traci.isLoaded():
            return
        for route_visual_id in list(self.route_visual_ids):
            self._remove_route_visual(route_visual_id)

    def _refresh_green_corridor_visuals(self) -> None:
        if not self.settings.use_gui or not traci.isLoaded():
            return
        active_visual_ids: set[str] = set()
        for tls_id in self.green_corridor.active_tls_ids():
            shape = self._green_corridor_shape(tls_id)
            if len(shape) < 3:
                self._remove_green_corridor_visual(self._green_corridor_visual_id(tls_id))
                continue
            visual_id = self._green_corridor_visual_id(tls_id)
            try:
                if visual_id in self.green_corridor_visual_ids:
                    traci.polygon.setShape(visual_id, shape)
                    traci.polygon.setColor(visual_id, GREEN_CORRIDOR_COLOR)
                    traci.polygon.setLineWidth(visual_id, 4)
                else:
                    traci.polygon.add(
                        visual_id,
                        shape,
                        GREEN_CORRIDOR_COLOR,
                        fill=False,
                        polygonType="green_corridor",
                        layer=7,
                        lineWidth=4,
                    )
                    self.green_corridor_visual_ids.add(visual_id)
            except traci.TraCIException:
                continue
            active_visual_ids.add(visual_id)
        for visual_id in list(self.green_corridor_visual_ids):
            if visual_id not in active_visual_ids:
                self._remove_green_corridor_visual(visual_id)

    def _green_corridor_shape(self, tls_id: str) -> list[tuple[float, float]]:
        cached = self.green_corridor_shape_cache.get(tls_id)
        if cached is not None:
            return cached

        shape: list[tuple[float, float]] = []
        try:
            junction_shape = traci.junction.getShape(tls_id)
        except traci.TraCIException:
            junction_shape = []
        if junction_shape and len(junction_shape) >= 3:
            shape = [(float(point[0]), float(point[1])) for point in junction_shape]
        else:
            center = self._green_corridor_center(tls_id)
            if center is not None:
                center_x, center_y = center
                radius = 18.0
                shape = [
                    (center_x, center_y - radius),
                    (center_x + radius, center_y),
                    (center_x, center_y + radius),
                    (center_x - radius, center_y),
                ]

        self.green_corridor_shape_cache[tls_id] = shape
        return shape

    def _green_corridor_center(self, tls_id: str) -> tuple[float, float] | None:
        try:
            position = traci.junction.getPosition(tls_id)
        except traci.TraCIException:
            position = None
        if position is not None:
            return (float(position[0]), float(position[1]))

        lane_points: list[tuple[float, float]] = []
        seen_lanes: set[str] = set()
        for lane_id in traci.trafficlight.getControlledLanes(tls_id):
            if not lane_id or lane_id in seen_lanes:
                continue
            seen_lanes.add(lane_id)
            try:
                lane_shape = traci.lane.getShape(lane_id)
            except traci.TraCIException:
                continue
            if lane_shape:
                last_point = lane_shape[-1]
                lane_points.append((float(last_point[0]), float(last_point[1])))

        if not lane_points:
            return None
        avg_x = sum(point[0] for point in lane_points) / len(lane_points)
        avg_y = sum(point[1] for point in lane_points) / len(lane_points)
        return (avg_x, avg_y)

    def _green_corridor_visual_id(self, tls_id: str) -> str:
        return f"green_corridor_{tls_id}"

    def _remove_green_corridor_visual(self, visual_id: str) -> None:
        if visual_id not in self.green_corridor_visual_ids:
            return
        try:
            traci.polygon.remove(visual_id, layer=7)
        except traci.TraCIException:
            pass
        self.green_corridor_visual_ids.discard(visual_id)

    def _clear_green_corridor_visuals(self) -> None:
        if not self.settings.use_gui or not traci.isLoaded():
            return
        for visual_id in list(self.green_corridor_visual_ids):
            self._remove_green_corridor_visual(visual_id)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Pune emergency-response SUMO simulation.")
    parser.add_argument("--nogui", action="store_true", help="Run headless with sumo instead of sumo-gui.")
    parser.add_argument("--steps", type=int, default=1800, help="Number of simulation steps to run.")
    parser.add_argument("--ambulances", type=int, default=4, help="Number of ambulances in the fleet.")
    parser.add_argument("--incident-units", type=int, default=2, help="Base responders dispatched per incident.")
    parser.add_argument("--seed", type=int, default=11, help="Random seed for repeatable scenarios.")
    parser.add_argument(
        "--sumocfg",
        default="city.sumocfg",
        help="SUMO configuration file to run.",
    )
    parser.add_argument(
        "--metrics-out",
        default="simulation_metrics.json",
        help="Path for the structured KPI metrics JSON output.",
    )
    parser.add_argument(
        "--extensions-config",
        default=None,
        help="Optional JSON config enabling rollback-safe experimental demand, hospital, and RL features.",
    )
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    root_dir = Path(__file__).resolve().parent.parent
    metrics_out_path = Path(args.metrics_out) if args.metrics_out else None
    if metrics_out_path is not None:
        if metrics_out_path.is_absolute():
            metrics_out_path = metrics_out_path.resolve()
        else:
            metrics_out_path = (root_dir / metrics_out_path).resolve()
    extensions_config_path = Path(args.extensions_config) if args.extensions_config else None
    if extensions_config_path is not None:
        if extensions_config_path.is_absolute():
            extensions_config_path = extensions_config_path.resolve()
        else:
            extensions_config_path = (root_dir / extensions_config_path).resolve()
    settings = SimulationSettings(
        root_dir=root_dir,
        sumocfg_path=(root_dir / args.sumocfg).resolve(),
        net_path=(root_dir / "city.net.xml").resolve(),
        osm_path=(root_dir / "Pune1.osm").resolve(),
        use_gui=not args.nogui,
        max_steps=args.steps,
        ambulance_count=max(1, args.ambulances),
        responders_per_incident=max(1, args.incident_units),
        seed=args.seed,
        metrics_out_path=metrics_out_path,
        extensions_config_path=extensions_config_path,
    )
    simulation = EmergencySimulation(settings)
    simulation.run()
    return 0







