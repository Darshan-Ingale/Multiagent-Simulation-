from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import sys
from typing import Any, Callable

if __package__ in {None, ""}:
    ROOT_DIR = Path(__file__).resolve().parent.parent
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))

from emergency_sim.map_tools import Hospital, build_anchor_from_edge


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def _weighted_choice[T](rng: random.Random, items: list[T], weights: list[float]) -> T | None:
    if not items:
        return None
    cleaned = [max(0.0, float(weight)) for weight in weights]
    total = sum(cleaned)
    if total <= 0.0:
        return rng.choice(items)
    threshold = rng.random() * total
    cumulative = 0.0
    for item, weight in zip(items, cleaned, strict=True):
        cumulative += weight
        if cumulative >= threshold:
            return item
    return items[-1]


@dataclass(frozen=True)
class WeatherWindow:
    name: str
    from_hour: int
    to_hour: int
    travel_multiplier: float
    incident_multiplier: float

    def active(self, hour: int) -> bool:
        if self.from_hour <= self.to_hour:
            return self.from_hour <= hour < self.to_hour
        return hour >= self.from_hour or hour < self.to_hour


@dataclass(frozen=True)
class SurgeEvent:
    event_id: str
    district_id: str
    start_hour: int
    end_hour: int
    incident_multiplier: float
    congestion_multiplier: float
    severity_boost_probability: float

    def active(self, hour: int) -> bool:
        if self.start_hour <= self.end_hour:
            return self.start_hour <= hour < self.end_hour
        return hour >= self.start_hour or hour < self.end_hour


@dataclass
class DistrictProfile:
    district_id: str
    row: int
    col: int
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    centroid_x: float
    centroid_y: float
    incident_prior: float
    population_density: float
    commuter_pressure: float
    elder_ratio: float
    socioeconomic_risk: float
    demographic_multiplier: float


@dataclass
class HospitalOperationalState:
    hospital_id: str
    hospital_name: str
    district_id: str | None
    bed_capacity: int
    occupied_beds: int
    staff_capacity: int
    staff_load: float
    base_handover_multiplier: float
    queue_release_steps: list[int] = field(default_factory=list)
    completed_handovers: int = 0
    max_queue_seen: int = 0

    @property
    def occupancy_ratio(self) -> float:
        return _clamp(self.occupied_beds / max(1, self.bed_capacity), 0.0, 1.5)

    @property
    def staff_pressure(self) -> float:
        return _clamp(self.staff_load / max(1.0, float(self.staff_capacity)), 0.0, 2.0)

    @property
    def queue_length(self) -> int:
        return len(self.queue_release_steps)


@dataclass(frozen=True)
class ReplayExperience:
    state_key: str
    action_index: int
    reward: float
    next_state_key: str
    done: bool


@dataclass
class PendingDispatchDecision:
    incident_id: str
    state_key: str
    action_index: int
    chosen_ambulance_id: str
    step: int
    district_id: str | None
    severity: int


@dataclass
class PendingPatrolDecision:
    ambulance_id: str
    state_key: str
    action_index: int
    chosen_edge_id: str
    step: int
    district_id: str | None
    intent_kind: str


@dataclass
class PendingHospitalDecision:
    incident_id: str
    ambulance_id: str
    state_key: str
    action_index: int
    chosen_hospital_id: str
    step: int
    queue_length: int
    severity: int


class ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        self.capacity = max(1, capacity)
        self._items: deque[ReplayExperience] = deque(maxlen=self.capacity)

    def add(self, experience: ReplayExperience) -> None:
        self._items.append(experience)

    def sample(self, rng: random.Random, batch_size: int) -> list[ReplayExperience]:
        if not self._items:
            return []
        sample_size = min(batch_size, len(self._items))
        return rng.sample(list(self._items), sample_size)

    def snapshot(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "size": len(self._items),
        }


class QLearningDispatchPolicy:
    def __init__(
        self,
        rng: random.Random,
        alpha: float,
        gamma: float,
        epsilon: float,
        epsilon_decay: float,
        min_epsilon: float,
        replay_capacity: int,
        replay_batch_size: int,
        checkpoint_every_updates: int,
        checkpoint_path: Path | None,
    ) -> None:
        self.rng = rng
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.replay_batch_size = max(1, replay_batch_size)
        self.checkpoint_every_updates = max(1, checkpoint_every_updates)
        self.checkpoint_path = checkpoint_path
        self.q_table: dict[str, list[float]] = {}
        self.replay_buffer = ReplayBuffer(replay_capacity)
        self.total_updates = 0
        self.total_decisions = 0
        self.total_training_rewards = 0.0

        if checkpoint_path is not None and checkpoint_path.exists():
            self._load_checkpoint(checkpoint_path)

    def _ensure_state(self, state_key: str, action_count: int) -> list[float]:
        values = self.q_table.setdefault(state_key, [0.0 for _ in range(action_count)])
        if len(values) < action_count:
            values.extend(0.0 for _ in range(action_count - len(values)))
        return values

    def choose_action(self, state_key: str, action_count: int) -> int:
        values = self._ensure_state(state_key, action_count)
        self.total_decisions += 1
        if action_count <= 1:
            return 0
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(action_count)
        best_value = max(values[:action_count])
        best_actions = [index for index, value in enumerate(values[:action_count]) if value == best_value]
        return self.rng.choice(best_actions)

    def observe(self, experience: ReplayExperience) -> None:
        self.replay_buffer.add(experience)
        self._update(experience)
        for replayed in self.replay_buffer.sample(self.rng, self.replay_batch_size):
            self._update(replayed)
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
        if self.checkpoint_path is not None and self.total_updates % self.checkpoint_every_updates == 0:
            self.save_checkpoint()

    def _update(self, experience: ReplayExperience) -> None:
        values = self._ensure_state(experience.state_key, experience.action_index + 1)
        next_values = self.q_table.get(experience.next_state_key, [])
        best_next = 0.0 if experience.done or not next_values else max(next_values)
        td_target = experience.reward + self.gamma * best_next * (0.0 if experience.done else 1.0)
        td_error = td_target - values[experience.action_index]
        values[experience.action_index] += self.alpha * td_error
        self.total_updates += 1
        self.total_training_rewards += experience.reward

    def save_checkpoint(self) -> None:
        if self.checkpoint_path is None:
            return
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_decay": self.epsilon_decay,
            "min_epsilon": self.min_epsilon,
            "total_updates": self.total_updates,
            "total_decisions": self.total_decisions,
            "total_training_rewards": self.total_training_rewards,
            "q_table": self.q_table,
        }
        self.checkpoint_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load_checkpoint(self, checkpoint_path: Path) -> None:
        try:
            payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        raw_q_table = payload.get("q_table", {})
        self.q_table = {
            str(state_key): [float(value) for value in values]
            for state_key, values in raw_q_table.items()
            if isinstance(values, list)
        }
        self.epsilon = float(payload.get("epsilon", self.epsilon))
        self.total_updates = int(payload.get("total_updates", 0))
        self.total_decisions = int(payload.get("total_decisions", 0))
        self.total_training_rewards = float(payload.get("total_training_rewards", 0.0))

    def snapshot(self) -> dict[str, Any]:
        return {
            "algorithm": "tabular_q_learning",
            "states": len(self.q_table),
            "epsilon": round(self.epsilon, 5),
            "total_updates": self.total_updates,
            "total_decisions": self.total_decisions,
            "total_training_rewards": round(self.total_training_rewards, 3),
            "replay": self.replay_buffer.snapshot(),
            "checkpoint_path": None if self.checkpoint_path is None else str(self.checkpoint_path),
        }


class DispatchGymEnv:
    def __init__(self, top_k_actions: int) -> None:
        self.action_space_n = max(1, top_k_actions)
        self.last_observation: dict[str, Any] | None = None

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        self.last_observation = {"state_key": "reset"}
        return self.last_observation, {}

    def observe_dispatch(
        self,
        *,
        hour: int,
        severity: int,
        district_id: str | None,
        weather_name: str,
        congestion_multiplier: float,
        open_incidents: int,
        candidate_rows: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        eta_buckets = []
        coverage_buckets = []
        score_buckets = []
        for row in candidate_rows[: self.action_space_n]:
            eta_buckets.append(str(min(5, int(float(row["eta"]) // 20))))
            coverage_buckets.append(str(min(4, int(float(row["coverage_pressure"]) * 2))))
            score_buckets.append(str(min(6, int(max(0.0, float(row["score"])) // 35))))
        while len(eta_buckets) < self.action_space_n:
            eta_buckets.append("x")
            coverage_buckets.append("x")
            score_buckets.append("x")

        state_key = "|".join(
            [
                f"h{hour // 4}",
                f"s{severity}",
                f"d{district_id or 'none'}",
                f"w{weather_name}",
                f"c{min(4, int((congestion_multiplier - 1.0) / 0.15))}",
                f"o{min(3, open_incidents)}",
                f"eta{','.join(eta_buckets)}",
                f"cov{','.join(coverage_buckets)}",
                f"scr{','.join(score_buckets)}",
            ]
        )
        observation = {
            "state_key": state_key,
            "hour": hour,
            "severity": severity,
            "district_id": district_id,
            "weather_name": weather_name,
            "congestion_multiplier": congestion_multiplier,
            "open_incidents": open_incidents,
            "candidate_rows": candidate_rows[: self.action_space_n],
        }
        self.last_observation = observation
        return observation, {}

    def step(
        self,
        action: int,
        reward: float,
        next_observation: dict[str, Any] | None,
        done: bool,
    ) -> tuple[dict[str, Any] | None, float, bool, bool, dict[str, Any]]:
        self.last_observation = next_observation
        return next_observation, reward, done, False, {"action": action}


class PatrolGymEnv:
    def __init__(self, top_k_actions: int) -> None:
        self.action_space_n = max(1, top_k_actions)
        self.last_observation: dict[str, Any] | None = None

    def observe_patrol(
        self,
        *,
        hour: int,
        district_id: str | None,
        weather_name: str,
        open_incidents: int,
        candidate_rows: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        eta_buckets = []
        coverage_buckets = []
        hotspot_buckets = []
        kind_tags = []
        for row in candidate_rows[: self.action_space_n]:
            eta_buckets.append(str(min(5, int(float(row["eta"]) // 20))))
            coverage_buckets.append(str(min(4, int(float(row["coverage_gap"]) * 2))))
            hotspot_buckets.append(str(min(5, int(float(row["hotspot_score"])))))
            kind_tags.append(str(row["kind"])[:2])
        while len(eta_buckets) < self.action_space_n:
            eta_buckets.append("x")
            coverage_buckets.append("x")
            hotspot_buckets.append("x")
            kind_tags.append("x")

        state_key = "|".join(
            [
                f"h{hour // 4}",
                f"d{district_id or 'none'}",
                f"w{weather_name}",
                f"o{min(3, open_incidents)}",
                f"eta{','.join(eta_buckets)}",
                f"gap{','.join(coverage_buckets)}",
                f"hot{','.join(hotspot_buckets)}",
                f"kind{','.join(kind_tags)}",
            ]
        )
        observation = {
            "state_key": state_key,
            "hour": hour,
            "district_id": district_id,
            "weather_name": weather_name,
            "open_incidents": open_incidents,
            "candidate_rows": candidate_rows[: self.action_space_n],
        }
        self.last_observation = observation
        return observation, {}

    def step(
        self,
        action: int,
        reward: float,
        next_observation: dict[str, Any] | None,
        done: bool,
    ) -> tuple[dict[str, Any] | None, float, bool, bool, dict[str, Any]]:
        self.last_observation = next_observation
        return next_observation, reward, done, False, {"action": action}


class HospitalChoiceGymEnv:
    def __init__(self, top_k_actions: int) -> None:
        self.action_space_n = max(1, top_k_actions)
        self.last_observation: dict[str, Any] | None = None

    def observe_choice(
        self,
        *,
        hour: int,
        severity: int,
        district_id: str | None,
        weather_name: str,
        candidate_rows: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        travel_buckets = []
        queue_buckets = []
        occupancy_buckets = []
        staff_buckets = []
        district_tags = []
        for row in candidate_rows[: self.action_space_n]:
            travel_buckets.append(str(min(6, int(float(row["travel_time"]) // 30))))
            queue_buckets.append(str(min(5, int(float(row["queue_length"])))))
            occupancy_buckets.append(str(min(5, int(float(row["occupancy_ratio"]) * 4))))
            staff_buckets.append(str(min(5, int(float(row["staff_pressure"]) * 4))))
            district_tags.append("1" if row["same_district"] else "0")
        while len(travel_buckets) < self.action_space_n:
            travel_buckets.append("x")
            queue_buckets.append("x")
            occupancy_buckets.append("x")
            staff_buckets.append("x")
            district_tags.append("x")

        state_key = "|".join(
            [
                f"h{hour // 4}",
                f"s{severity}",
                f"d{district_id or 'none'}",
                f"w{weather_name}",
                f"t{','.join(travel_buckets)}",
                f"q{','.join(queue_buckets)}",
                f"o{','.join(occupancy_buckets)}",
                f"sp{','.join(staff_buckets)}",
                f"sd{','.join(district_tags)}",
            ]
        )
        observation = {
            "state_key": state_key,
            "hour": hour,
            "severity": severity,
            "district_id": district_id,
            "weather_name": weather_name,
            "candidate_rows": candidate_rows[: self.action_space_n],
        }
        self.last_observation = observation
        return observation, {}

    def step(
        self,
        action: int,
        reward: float,
        next_observation: dict[str, Any] | None,
        done: bool,
    ) -> tuple[dict[str, Any] | None, float, bool, bool, dict[str, Any]]:
        self.last_observation = next_observation
        return next_observation, reward, done, False, {"action": action}


class ExperimentalController:
    DEFAULTS: dict[str, Any] = {
        "enabled": False,
        "operational_clock": {
            "steps_per_hour": 300,
        },
        "weather": {
            "enabled": True,
            "schedule": [
                {"name": "clear", "from_hour": 0, "to_hour": 6, "travel_multiplier": 1.0, "incident_multiplier": 0.9},
                {"name": "morning_haze", "from_hour": 6, "to_hour": 10, "travel_multiplier": 1.08, "incident_multiplier": 1.1},
                {"name": "clear", "from_hour": 10, "to_hour": 16, "travel_multiplier": 1.0, "incident_multiplier": 1.0},
                {"name": "rain", "from_hour": 16, "to_hour": 21, "travel_multiplier": 1.18, "incident_multiplier": 1.28},
                {"name": "clear", "from_hour": 21, "to_hour": 24, "travel_multiplier": 1.0, "incident_multiplier": 0.95},
            ],
        },
        "congestion": {
            "enabled": True,
            "hourly_profile": {
                "0": 0.9,
                "1": 0.9,
                "2": 0.88,
                "3": 0.88,
                "4": 0.92,
                "5": 0.98,
                "6": 1.08,
                "7": 1.2,
                "8": 1.34,
                "9": 1.24,
                "10": 1.08,
                "11": 1.02,
                "12": 1.0,
                "13": 1.05,
                "14": 1.08,
                "15": 1.12,
                "16": 1.2,
                "17": 1.32,
                "18": 1.4,
                "19": 1.3,
                "20": 1.14,
                "21": 1.0,
                "22": 0.95,
                "23": 0.92,
            },
        },
        "demand": {
            "enabled": True,
            "district_rows": 3,
            "district_cols": 3,
            "incident_hourly_profile": {
                "0": 0.75,
                "1": 0.72,
                "2": 0.7,
                "3": 0.68,
                "4": 0.72,
                "5": 0.8,
                "6": 0.95,
                "7": 1.08,
                "8": 1.22,
                "9": 1.18,
                "10": 1.0,
                "11": 0.98,
                "12": 1.02,
                "13": 1.06,
                "14": 1.08,
                "15": 1.12,
                "16": 1.18,
                "17": 1.28,
                "18": 1.36,
                "19": 1.22,
                "20": 1.08,
                "21": 0.92,
                "22": 0.82,
                "23": 0.78,
            },
            "district_prior_overrides": {},
            "demographic_overrides": {},
        },
        "events": {
            "enabled": True,
            "surges": [],
        },
        "hospitals": {
            "enabled": True,
            "default_bed_capacity": 48,
            "default_staff_capacity": 14,
            "starting_bed_occupancy_ratio": 0.42,
            "starting_staff_load_ratio": 0.38,
            "hourly_discharge_ratio": 0.05,
            "hourly_staff_recovery_ratio": 0.08,
            "queue_penalty_weight": 22.0,
            "bed_penalty_weight": 44.0,
            "staff_penalty_weight": 24.0,
            "base_handover_variation": 0.18,
            "hospital_overrides": {},
        },
        "rl": {
            "enabled": True,
            "end_to_end_enabled": True,
            "dispatch_top_k_actions": 3,
            "patrol_top_k_actions": 4,
            "hospital_top_k_actions": 3,
            "alpha": 0.22,
            "gamma": 0.92,
            "epsilon": 0.18,
            "epsilon_decay": 0.996,
            "min_epsilon": 0.05,
            "replay_capacity": 4096,
            "replay_batch_size": 12,
            "checkpoint_every_updates": 8,
            "checkpoint_path": "dispatch_policy_checkpoint.json",
            "dispatch_checkpoint_path": "dispatch_policy_checkpoint.json",
            "patrol_checkpoint_path": "patrol_policy_checkpoint.json",
            "hospital_checkpoint_path": "hospital_policy_checkpoint.json",
            "reward_dispatch_completion_bonus": 160.0,
            "reward_dispatch_resolution_weight": -0.42,
            "reward_dispatch_transport_weight": -0.12,
            "reward_dispatch_queue_weight": -6.0,
            "reward_dispatch_failure_penalty": -70.0,
            "reward_patrol_activation_bonus": 60.0,
            "reward_patrol_eta_weight": -0.38,
            "reward_patrol_wait_weight": -0.12,
            "reward_patrol_primary_bonus": 18.0,
            "reward_patrol_replan_weight": -0.05,
            "reward_hospital_completion_bonus": 95.0,
            "reward_hospital_transport_weight": -0.18,
            "reward_hospital_handover_weight": -0.3,
            "reward_hospital_queue_weight": -8.0,
            "reward_hospital_failure_penalty": -48.0,
        },
    }

    def __init__(
        self,
        *,
        enabled: bool,
        config: dict[str, Any],
        config_path: Path | None,
        net,
        drivable_edges: list,
        hospitals: list[Hospital],
        rng: random.Random,
    ) -> None:
        self.enabled = enabled
        self.config = config
        self.config_path = config_path
        self.net = net
        self.drivable_edges = drivable_edges
        self.hospitals = hospitals
        self.rng = rng
        self.current_step = 0

        self.steps_per_hour = max(1, int(self.config["operational_clock"]["steps_per_hour"]))
        self.edge_anchors = {edge.getID(): build_anchor_from_edge(edge) for edge in self.drivable_edges}
        self.boundary = self.net.getBoundary()

        self.districts: dict[str, DistrictProfile] = {}
        self.edge_to_district: dict[str, str] = {}
        self._build_districts()

        self.weather_windows = [
            WeatherWindow(
                name=str(window["name"]),
                from_hour=int(window["from_hour"]),
                to_hour=int(window["to_hour"]),
                travel_multiplier=float(window["travel_multiplier"]),
                incident_multiplier=float(window["incident_multiplier"]),
            )
            for window in self.config["weather"]["schedule"]
        ]

        raw_surges = list(self.config["events"].get("surges", []))
        if not raw_surges and self.districts:
            district_ids = list(self.districts)
            center_district = district_ids[len(district_ids) // 2]
            edge_district = district_ids[-1]
            raw_surges = [
                {
                    "event_id": "stadium_evening",
                    "district_id": center_district,
                    "start_hour": 17,
                    "end_hour": 21,
                    "incident_multiplier": 1.35,
                    "congestion_multiplier": 1.3,
                    "severity_boost_probability": 0.24,
                },
                {
                    "event_id": "market_morning",
                    "district_id": edge_district,
                    "start_hour": 8,
                    "end_hour": 11,
                    "incident_multiplier": 1.18,
                    "congestion_multiplier": 1.16,
                    "severity_boost_probability": 0.12,
                },
            ]
        self.surge_events = [
            SurgeEvent(
                event_id=str(event["event_id"]),
                district_id=str(event["district_id"]),
                start_hour=int(event["start_hour"]),
                end_hour=int(event["end_hour"]),
                incident_multiplier=float(event["incident_multiplier"]),
                congestion_multiplier=float(event["congestion_multiplier"]),
                severity_boost_probability=float(event["severity_boost_probability"]),
            )
            for event in raw_surges
            if str(event.get("district_id")) in self.districts
        ]

        self.hospital_states = self._build_hospital_states()
        self.pending_dispatch: dict[str, PendingDispatchDecision] = {}
        self.pending_patrol: dict[str, PendingPatrolDecision] = {}
        self.pending_hospital: dict[str, PendingHospitalDecision] = {}
        self.policy: QLearningDispatchPolicy | None = None
        self.dispatch_env: DispatchGymEnv | None = None
        self.patrol_policy: QLearningDispatchPolicy | None = None
        self.patrol_env: PatrolGymEnv | None = None
        self.hospital_policy: QLearningDispatchPolicy | None = None
        self.hospital_env: HospitalChoiceGymEnv | None = None

        rl_config = self.config["rl"]
        self.rl_enabled = self.enabled and bool(rl_config.get("enabled"))
        self.end_to_end_rl_enabled = self.rl_enabled and bool(rl_config.get("end_to_end_enabled", True))
        self.dispatch_rl_enabled = self.rl_enabled
        self.patrol_rl_enabled = self.end_to_end_rl_enabled
        self.hospital_rl_enabled = self.end_to_end_rl_enabled

        if self.dispatch_rl_enabled:
            self.policy = QLearningDispatchPolicy(
                rng=self.rng,
                alpha=float(rl_config["alpha"]),
                gamma=float(rl_config["gamma"]),
                epsilon=float(rl_config["epsilon"]),
                epsilon_decay=float(rl_config["epsilon_decay"]),
                min_epsilon=float(rl_config["min_epsilon"]),
                replay_capacity=int(rl_config["replay_capacity"]),
                replay_batch_size=int(rl_config["replay_batch_size"]),
                checkpoint_every_updates=int(rl_config["checkpoint_every_updates"]),
                checkpoint_path=self._resolve_checkpoint_path(
                    rl_config.get("dispatch_checkpoint_path", rl_config.get("checkpoint_path")),
                ),
            )
            self.dispatch_env = DispatchGymEnv(
                int(rl_config.get("dispatch_top_k_actions", rl_config.get("top_k_actions", 3)))
            )

        if self.patrol_rl_enabled:
            self.patrol_policy = QLearningDispatchPolicy(
                rng=self.rng,
                alpha=float(rl_config["alpha"]),
                gamma=float(rl_config["gamma"]),
                epsilon=float(rl_config["epsilon"]),
                epsilon_decay=float(rl_config["epsilon_decay"]),
                min_epsilon=float(rl_config["min_epsilon"]),
                replay_capacity=int(rl_config["replay_capacity"]),
                replay_batch_size=int(rl_config["replay_batch_size"]),
                checkpoint_every_updates=int(rl_config["checkpoint_every_updates"]),
                checkpoint_path=self._resolve_checkpoint_path(rl_config.get("patrol_checkpoint_path")),
            )
            self.patrol_env = PatrolGymEnv(int(rl_config.get("patrol_top_k_actions", 4)))

        if self.hospital_rl_enabled:
            self.hospital_policy = QLearningDispatchPolicy(
                rng=self.rng,
                alpha=float(rl_config["alpha"]),
                gamma=float(rl_config["gamma"]),
                epsilon=float(rl_config["epsilon"]),
                epsilon_decay=float(rl_config["epsilon_decay"]),
                min_epsilon=float(rl_config["min_epsilon"]),
                replay_capacity=int(rl_config["replay_capacity"]),
                replay_batch_size=int(rl_config["replay_batch_size"]),
                checkpoint_every_updates=int(rl_config["checkpoint_every_updates"]),
                checkpoint_path=self._resolve_checkpoint_path(rl_config.get("hospital_checkpoint_path")),
            )
            self.hospital_env = HospitalChoiceGymEnv(int(rl_config.get("hospital_top_k_actions", 3)))

    @classmethod
    def from_config(
        cls,
        config_path: Path | None,
        net,
        drivable_edges: list,
        hospitals: list[Hospital],
        rng: random.Random,
    ) -> ExperimentalController:
        if config_path is None:
            return cls(
                enabled=False,
                config=_merge_dicts(cls.DEFAULTS, {"enabled": False}),
                config_path=None,
                net=net,
                drivable_edges=drivable_edges,
                hospitals=hospitals,
                rng=rng,
            )

        override: dict[str, Any] = {}
        try:
            override = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            override = {"enabled": False}

        merged = _merge_dicts(cls.DEFAULTS, override)
        return cls(
            enabled=bool(merged.get("enabled", False)),
            config=merged,
            config_path=config_path,
            net=net,
            drivable_edges=drivable_edges,
            hospitals=hospitals,
            rng=rng,
        )

    def _resolve_checkpoint_path(self, checkpoint_path: Any) -> Path | None:
        if not checkpoint_path:
            return None
        checkpoint = Path(str(checkpoint_path))
        if checkpoint.is_absolute():
            return checkpoint.resolve()
        base_dir = self.config_path.parent if self.config_path is not None else Path.cwd()
        return (base_dir / checkpoint).resolve()

    def _build_districts(self) -> None:
        demand_config = self.config["demand"]
        rows = max(1, int(demand_config["district_rows"]))
        cols = max(1, int(demand_config["district_cols"]))
        min_x, min_y, max_x, max_y = self.boundary
        span_x = max(1.0, max_x - min_x)
        span_y = max(1.0, max_y - min_y)

        district_overrides = demand_config.get("district_prior_overrides", {})
        demographic_overrides = demand_config.get("demographic_overrides", {})

        for row in range(rows):
            for col in range(cols):
                district_id = f"D{row}{col}"
                cell_min_x = min_x + (span_x * col / cols)
                cell_max_x = min_x + (span_x * (col + 1) / cols)
                cell_min_y = min_y + (span_y * row / rows)
                cell_max_y = min_y + (span_y * (row + 1) / rows)
                center_bias = 1.0 - (
                    abs((col + 0.5) - (cols / 2)) / max(1.0, cols / 2)
                    + abs((row + 0.5) - (rows / 2)) / max(1.0, rows / 2)
                ) / 2.0
                edge_bias = (row + col) / max(1.0, rows + cols - 2)
                population_density = 0.9 + center_bias * 0.5
                commuter_pressure = 0.85 + center_bias * 0.55
                elder_ratio = 0.85 + (1.0 - center_bias) * 0.35
                socioeconomic_risk = 0.9 + edge_bias * 0.25
                incident_prior = 0.9 + center_bias * 0.35

                profile = DistrictProfile(
                    district_id=district_id,
                    row=row,
                    col=col,
                    min_x=cell_min_x,
                    min_y=cell_min_y,
                    max_x=cell_max_x,
                    max_y=cell_max_y,
                    centroid_x=(cell_min_x + cell_max_x) / 2.0,
                    centroid_y=(cell_min_y + cell_max_y) / 2.0,
                    incident_prior=float(district_overrides.get(district_id, incident_prior)),
                    population_density=population_density,
                    commuter_pressure=commuter_pressure,
                    elder_ratio=elder_ratio,
                    socioeconomic_risk=socioeconomic_risk,
                    demographic_multiplier=1.0,
                )
                overrides = demographic_overrides.get(district_id, {})
                if overrides:
                    if "population_density" in overrides:
                        profile.population_density = float(overrides["population_density"])
                    if "commuter_pressure" in overrides:
                        profile.commuter_pressure = float(overrides["commuter_pressure"])
                    if "elder_ratio" in overrides:
                        profile.elder_ratio = float(overrides["elder_ratio"])
                    if "socioeconomic_risk" in overrides:
                        profile.socioeconomic_risk = float(overrides["socioeconomic_risk"])
                profile.demographic_multiplier = (
                    0.35 * profile.population_density
                    + 0.25 * profile.commuter_pressure
                    + 0.2 * profile.elder_ratio
                    + 0.2 * profile.socioeconomic_risk
                )
                self.districts[district_id] = profile

        for edge_id, anchor in self.edge_anchors.items():
            self.edge_to_district[edge_id] = self._district_for_point(anchor.x, anchor.y)

    def _build_hospital_states(self) -> dict[str, HospitalOperationalState]:
        hospital_config = self.config["hospitals"]
        overrides = hospital_config.get("hospital_overrides", {})
        states: dict[str, HospitalOperationalState] = {}
        for index, hospital in enumerate(self.hospitals):
            override = overrides.get(hospital.hospital_id, {})
            base_beds = int(override.get("bed_capacity", hospital_config["default_bed_capacity"] + ((index % 3) * 8)))
            base_staff = int(override.get("staff_capacity", hospital_config["default_staff_capacity"] + (index % 2)))
            occupancy_ratio = float(override.get("starting_bed_occupancy_ratio", hospital_config["starting_bed_occupancy_ratio"]))
            staff_ratio = float(override.get("starting_staff_load_ratio", hospital_config["starting_staff_load_ratio"]))
            handover_multiplier = float(
                override.get(
                    "base_handover_multiplier",
                    1.0 + hospital_config["base_handover_variation"] * ((index % 3) - 1),
                )
            )
            district_id = self.district_for_edge(hospital.anchor.edge_id)
            states[hospital.hospital_id] = HospitalOperationalState(
                hospital_id=hospital.hospital_id,
                hospital_name=hospital.name,
                district_id=district_id,
                bed_capacity=max(8, base_beds),
                occupied_beds=max(0, int(base_beds * occupancy_ratio)),
                staff_capacity=max(4, base_staff),
                staff_load=max(0.0, float(base_staff) * staff_ratio),
                base_handover_multiplier=max(0.6, handover_multiplier),
            )
        return states

    def _district_for_point(self, x: float, y: float) -> str:
        for district_id, district in self.districts.items():
            if district.min_x <= x <= district.max_x and district.min_y <= y <= district.max_y:
                return district_id
        return next(iter(self.districts), "D00")

    def district_for_edge(self, edge_id: str | None) -> str | None:
        if edge_id is None:
            return None
        return self.edge_to_district.get(edge_id)

    def operational_hour(self, step: int | None = None) -> int:
        resolved_step = self.current_step if step is None else step
        return (resolved_step // self.steps_per_hour) % 24

    def active_weather(self, step: int | None = None) -> WeatherWindow:
        if not self.weather_windows:
            return WeatherWindow("clear", 0, 24, 1.0, 1.0)
        hour = self.operational_hour(step)
        for window in self.weather_windows:
            if window.active(hour):
                return window
        return self.weather_windows[0]

    def active_events(self, step: int | None = None, district_id: str | None = None) -> list[SurgeEvent]:
        hour = self.operational_hour(step)
        events = [event for event in self.surge_events if event.active(hour)]
        if district_id is None:
            return events
        return [event for event in events if event.district_id == district_id]

    def _hourly_lookup(self, profile: dict[str, Any], hour: int) -> float:
        return float(profile.get(str(hour), 1.0))

    def district_weight(self, edge_id: str | None, step: int | None = None) -> float:
        district_id = self.district_for_edge(edge_id)
        if district_id is None or district_id not in self.districts:
            return 1.0
        district = self.districts[district_id]
        hour = self.operational_hour(step)
        hourly = self._hourly_lookup(self.config["demand"]["incident_hourly_profile"], hour)
        event_multiplier = 1.0
        for event in self.active_events(step, district_id):
            event_multiplier *= event.incident_multiplier
        weather_multiplier = self.active_weather(step).incident_multiplier
        return district.incident_prior * district.demographic_multiplier * hourly * event_multiplier * weather_multiplier

    def travel_time_multiplier(self, from_edge: str | None, to_edge: str | None, step: int | None = None) -> float:
        if not self.enabled:
            return 1.0
        hour = self.operational_hour(step)
        hourly_congestion = 1.0
        if self.config["congestion"]["enabled"]:
            hourly_congestion = self._hourly_lookup(self.config["congestion"]["hourly_profile"], hour)
        weather_multiplier = self.active_weather(step).travel_multiplier if self.config["weather"]["enabled"] else 1.0
        district_factor = 1.0
        district_id = self.district_for_edge(to_edge) or self.district_for_edge(from_edge)
        if district_id is not None and district_id in self.districts:
            district = self.districts[district_id]
            district_factor += max(0.0, district.commuter_pressure - 1.0) * 0.08
        event_multiplier = 1.0
        for event in self.active_events(step, district_id):
            event_multiplier *= event.congestion_multiplier
        return _clamp(hourly_congestion * weather_multiplier * district_factor * event_multiplier, 0.7, 2.5)

    def adjust_incident_interval(self, base_interval: int, step: int, edge_id: str | None = None) -> int:
        if not self.enabled:
            return base_interval
        pressure = self.district_weight(edge_id, step)
        adjusted = int(base_interval / _clamp(pressure, 0.55, 2.8))
        return max(20, adjusted)

    def choose_incident_vehicle(
        self,
        candidate_vehicle_ids: list[str],
        edge_resolver: Callable[[str], str | None],
        step: int,
    ) -> str | None:
        if not candidate_vehicle_ids:
            return None
        if not self.enabled:
            return self.rng.choice(candidate_vehicle_ids)
        weights = [self.district_weight(edge_resolver(vehicle_id), step) for vehicle_id in candidate_vehicle_ids]
        return _weighted_choice(self.rng, candidate_vehicle_ids, weights)

    def choose_incident_anchor(self, edges: list, step: int):
        if not edges:
            return None
        if not self.enabled:
            edge = self.rng.choice(edges)
            return build_anchor_from_edge(edge)
        weights = [self.district_weight(edge.getID(), step) for edge in edges]
        edge = _weighted_choice(self.rng, edges, weights)
        if edge is None:
            edge = self.rng.choice(edges)
        return build_anchor_from_edge(edge)

    def adjust_severity(self, base_severity: int, edge_id: str | None, step: int) -> int:
        if not self.enabled:
            return base_severity
        severity = base_severity
        district_id = self.district_for_edge(edge_id)
        for event in self.active_events(step, district_id):
            if self.rng.random() < event.severity_boost_probability:
                severity = min(3, severity + 1)
        weather = self.active_weather(step)
        if weather.name in {"rain", "storm"} and self.rng.random() < 0.14:
            severity = min(3, severity + 1)
        return severity

    def incident_context(self, edge_id: str | None, step: int) -> dict[str, Any]:
        district_id = self.district_for_edge(edge_id)
        return {
            "district_id": district_id,
            "operational_hour": self.operational_hour(step),
            "weather": self.active_weather(step).name,
            "district_weight": round(self.district_weight(edge_id, step), 4),
            "active_events": [event.event_id for event in self.active_events(step, district_id)],
        }

    def dispatch_score_adjustment(
        self,
        *,
        incident_edge_id: str | None,
        severity: int,
        step: int,
    ) -> float:
        if not self.enabled:
            return 0.0
        district_weight = self.district_weight(incident_edge_id, step)
        weather = self.active_weather(step)
        adjustment = max(0.0, district_weight - 1.0) * 8.0
        if weather.name in {"rain", "storm"}:
            adjustment += severity * 1.8
        return adjustment

    def choose_patrol_candidate(
        self,
        *,
        ambulance_id: str,
        current_edge_id: str | None,
        open_incidents: int,
        candidate_rows: list[dict[str, Any]],
        step: int,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        if not candidate_rows:
            return None, {"policy": "none"}
        if not self.patrol_rl_enabled or self.patrol_policy is None or self.patrol_env is None:
            return candidate_rows[0], {"policy": "heuristic"}

        previous = self.pending_patrol.pop(ambulance_id, None)
        if previous is not None:
            elapsed = max(0, step - previous.step)
            experience = ReplayExperience(
                state_key=previous.state_key,
                action_index=previous.action_index,
                reward=float(self.config["rl"]["reward_patrol_replan_weight"]) * elapsed,
                next_state_key="terminal",
                done=True,
            )
            self.patrol_policy.observe(experience)

        top_k = max(1, min(self.patrol_env.action_space_n, len(candidate_rows)))
        working_rows = candidate_rows[:top_k]
        observation, _ = self.patrol_env.observe_patrol(
            hour=self.operational_hour(step),
            district_id=self.district_for_edge(current_edge_id),
            weather_name=self.active_weather(step).name,
            open_incidents=open_incidents,
            candidate_rows=working_rows,
        )
        action_index = self.patrol_policy.choose_action(observation["state_key"], len(working_rows))
        chosen = working_rows[action_index]
        self.pending_patrol[ambulance_id] = PendingPatrolDecision(
            ambulance_id=ambulance_id,
            state_key=observation["state_key"],
            action_index=action_index,
            chosen_edge_id=str(chosen["target_edge_id"]),
            step=step,
            district_id=self.district_for_edge(str(chosen["target_edge_id"])),
            intent_kind=str(chosen["kind"]),
        )
        return chosen, {
            "policy": "rl_patrol",
            "state_key": observation["state_key"],
            "action_index": action_index,
            "candidate_edges": [row["target_edge_id"] for row in working_rows],
        }

    def on_patrol_assignment(
        self,
        *,
        ambulance_id: str,
        step: int,
        eta_steps: int,
        primary: bool,
        severity: int,
    ) -> None:
        if not self.patrol_rl_enabled or self.patrol_policy is None:
            return
        pending = self.pending_patrol.pop(ambulance_id, None)
        if pending is None:
            return
        wait_steps = max(0, step - pending.step)
        reward = float(self.config["rl"]["reward_patrol_activation_bonus"])
        reward += float(self.config["rl"]["reward_patrol_eta_weight"]) * float(eta_steps)
        reward += float(self.config["rl"]["reward_patrol_wait_weight"]) * float(wait_steps)
        reward += float(severity * 4)
        if primary:
            reward += float(self.config["rl"]["reward_patrol_primary_bonus"])
        experience = ReplayExperience(
            state_key=pending.state_key,
            action_index=pending.action_index,
            reward=reward,
            next_state_key="terminal",
            done=True,
        )
        self.patrol_policy.observe(experience)
        if self.patrol_env is not None:
            self.patrol_env.step(pending.action_index, reward, {"state_key": "terminal"}, True)

    def choose_hospital(
        self,
        incident_id: str,
        ambulance_id: str,
        incident_edge_id: str,
        route_choices: list[tuple[float, Hospital]],
        severity: int,
        step: int,
    ) -> tuple[Hospital, dict[str, Any]]:
        if not route_choices:
            raise RuntimeError("No hospital routes available.")
        if not self.enabled or not self.config["hospitals"]["enabled"]:
            best_travel_time, best_hospital = min(route_choices, key=lambda item: item[0])
            return best_hospital, {
                "route_time": round(best_travel_time, 2),
                "capacity_penalty": 0.0,
                "district_id": self.district_for_edge(best_hospital.anchor.edge_id),
            }

        hospital_config = self.config["hospitals"]
        incident_district = self.district_for_edge(incident_edge_id)
        evaluated: list[dict[str, Any]] = []
        for travel_time, hospital in route_choices:
            state = self.hospital_states[hospital.hospital_id]
            queue_penalty = state.queue_length * float(hospital_config["queue_penalty_weight"])
            bed_penalty = state.occupancy_ratio * float(hospital_config["bed_penalty_weight"])
            staff_penalty = state.staff_pressure * float(hospital_config["staff_penalty_weight"])
            district_bonus = 0.0
            if incident_district == state.district_id:
                district_bonus = -6.0
            total_penalty = queue_penalty + bed_penalty + staff_penalty + district_bonus
            evaluated.append(
                {
                    "hospital": hospital,
                    "hospital_id": hospital.hospital_id,
                    "travel_time": float(travel_time),
                    "queue_length": state.queue_length,
                    "occupancy_ratio": state.occupancy_ratio,
                    "staff_pressure": state.staff_pressure,
                    "capacity_penalty": float(total_penalty),
                    "same_district": incident_district == state.district_id,
                    "composite_cost": float(travel_time + total_penalty),
                }
            )
        evaluated.sort(key=lambda row: float(row["composite_cost"]))
        if not self.hospital_rl_enabled or self.hospital_policy is None or self.hospital_env is None:
            chosen = evaluated[0]
            return chosen["hospital"], {
                "route_time": round(float(chosen["travel_time"]), 2),
                "capacity_penalty": round(float(chosen["capacity_penalty"]), 2),
                "district_id": self.district_for_edge(chosen["hospital"].anchor.edge_id),
            }

        top_k = max(1, min(self.hospital_env.action_space_n, len(evaluated)))
        working_rows = evaluated[:top_k]
        observation, _ = self.hospital_env.observe_choice(
            hour=self.operational_hour(step),
            severity=severity,
            district_id=incident_district,
            weather_name=self.active_weather(step).name,
            candidate_rows=working_rows,
        )
        action_index = self.hospital_policy.choose_action(observation["state_key"], len(working_rows))
        chosen = working_rows[action_index]
        self.pending_hospital[incident_id] = PendingHospitalDecision(
            incident_id=incident_id,
            ambulance_id=ambulance_id,
            state_key=observation["state_key"],
            action_index=action_index,
            chosen_hospital_id=str(chosen["hospital_id"]),
            step=step,
            queue_length=int(chosen["queue_length"]),
            severity=severity,
        )
        return chosen["hospital"], {
            "route_time": round(float(chosen["travel_time"]), 2),
            "capacity_penalty": round(float(chosen["capacity_penalty"]), 2),
            "district_id": self.district_for_edge(chosen["hospital"].anchor.edge_id),
            "policy": "rl_hospital",
            "state_key": observation["state_key"],
            "action_index": action_index,
        }

    def begin_handover(self, hospital_id: str, step: int, base_duration: int) -> dict[str, Any]:
        if not self.enabled or not self.config["hospitals"]["enabled"]:
            return {
                "duration": base_duration,
                "queue_position": 1,
                "occupancy_ratio": 0.0,
                "staff_pressure": 0.0,
            }
        state = self.hospital_states[hospital_id]
        state.queue_release_steps = [release for release in state.queue_release_steps if release > step]
        queue_position = len(state.queue_release_steps) + 1
        occupancy_ratio = state.occupancy_ratio
        staff_pressure = state.staff_pressure
        duration = int(
            base_duration
            * state.base_handover_multiplier
            * (1.0 + 0.22 * (queue_position - 1) + 0.4 * occupancy_ratio + 0.33 * staff_pressure)
        )
        duration = max(base_duration, duration)
        release_step = step + duration
        state.queue_release_steps.append(release_step)
        state.queue_release_steps.sort()
        state.max_queue_seen = max(state.max_queue_seen, queue_position)
        state.staff_load = min(state.staff_capacity * 1.8, state.staff_load + 1.0 + 0.15 * queue_position)
        return {
            "duration": duration,
            "queue_position": queue_position,
            "occupancy_ratio": round(occupancy_ratio, 3),
            "staff_pressure": round(staff_pressure, 3),
        }

    def finish_handover(self, hospital_id: str, step: int) -> None:
        if not self.enabled or not self.config["hospitals"]["enabled"]:
            return
        state = self.hospital_states[hospital_id]
        state.queue_release_steps = [release for release in state.queue_release_steps if release > step]
        state.occupied_beds = min(state.bed_capacity, state.occupied_beds + 1)
        state.staff_load = max(0.0, state.staff_load - 0.35)
        state.completed_handovers += 1

    def tick(self, step: int) -> None:
        self.current_step = step
        if not self.enabled or not self.config["hospitals"]["enabled"]:
            return
        for state in self.hospital_states.values():
            state.queue_release_steps = [release for release in state.queue_release_steps if release > step]
        if step > 0 and step % self.steps_per_hour == 0:
            discharge_ratio = float(self.config["hospitals"]["hourly_discharge_ratio"])
            staff_recovery_ratio = float(self.config["hospitals"]["hourly_staff_recovery_ratio"])
            for state in self.hospital_states.values():
                discharged = max(1, int(state.bed_capacity * discharge_ratio))
                state.occupied_beds = max(0, state.occupied_beds - discharged)
                state.staff_load = max(0.0, state.staff_load * max(0.0, 1.0 - staff_recovery_ratio))

    def choose_primary_candidate(
        self,
        *,
        incident_id: str,
        incident_edge_id: str,
        severity: int,
        open_incidents: int,
        candidate_rows: list[dict[str, Any]],
        step: int,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        if not candidate_rows:
            return None, {"policy": "none"}
        if not self.dispatch_rl_enabled or self.policy is None or self.dispatch_env is None:
            return candidate_rows[0], {"policy": "heuristic"}

        top_k = max(1, min(self.dispatch_env.action_space_n, len(candidate_rows)))
        working_rows = candidate_rows[:top_k]
        observation, _ = self.dispatch_env.observe_dispatch(
            hour=self.operational_hour(step),
            severity=severity,
            district_id=self.district_for_edge(incident_edge_id),
            weather_name=self.active_weather(step).name,
            congestion_multiplier=self.travel_time_multiplier(incident_edge_id, incident_edge_id, step),
            open_incidents=open_incidents,
            candidate_rows=working_rows,
        )
        action_index = self.policy.choose_action(observation["state_key"], len(working_rows))
        chosen = working_rows[action_index]
        self.pending_dispatch[incident_id] = PendingDispatchDecision(
            incident_id=incident_id,
            state_key=observation["state_key"],
            action_index=action_index,
            chosen_ambulance_id=str(chosen["vehicle_id"]),
            step=step,
            district_id=self.district_for_edge(incident_edge_id),
            severity=severity,
        )
        return chosen, {
            "policy": "rl_dispatch",
            "state_key": observation["state_key"],
            "action_index": action_index,
            "candidate_ids": [row["vehicle_id"] for row in working_rows],
        }

    def on_incident_completed(
        self,
        *,
        incident_id: str,
        completed: bool,
        resolution_steps: int | None,
        transport_steps: int | None,
        hospital_id: str | None,
        hospital_handover_duration: int | None = None,
    ) -> None:
        if self.dispatch_rl_enabled and self.policy is not None:
            pending = self.pending_dispatch.pop(incident_id, None)
            if pending is not None:
                reward = (
                    float(self.config["rl"]["reward_dispatch_completion_bonus"])
                    if completed
                    else float(self.config["rl"]["reward_dispatch_failure_penalty"])
                )
                if resolution_steps is not None:
                    reward += float(self.config["rl"]["reward_dispatch_resolution_weight"]) * float(resolution_steps)
                if transport_steps is not None:
                    reward += float(self.config["rl"]["reward_dispatch_transport_weight"]) * float(transport_steps)
                if hospital_id and hospital_id in self.hospital_states:
                    reward += float(self.config["rl"]["reward_dispatch_queue_weight"]) * float(
                        self.hospital_states[hospital_id].queue_length
                    )
                experience = ReplayExperience(
                    state_key=pending.state_key,
                    action_index=pending.action_index,
                    reward=reward,
                    next_state_key="terminal",
                    done=True,
                )
                self.policy.observe(experience)
                if self.dispatch_env is not None:
                    self.dispatch_env.step(pending.action_index, reward, {"state_key": "terminal"}, True)

        if self.hospital_rl_enabled and self.hospital_policy is not None:
            pending_hospital = self.pending_hospital.pop(incident_id, None)
            if pending_hospital is not None:
                reward = (
                    float(self.config["rl"]["reward_hospital_completion_bonus"])
                    if completed
                    else float(self.config["rl"]["reward_hospital_failure_penalty"])
                )
                if transport_steps is not None:
                    reward += float(self.config["rl"]["reward_hospital_transport_weight"]) * float(transport_steps)
                if hospital_handover_duration is not None:
                    reward += float(self.config["rl"]["reward_hospital_handover_weight"]) * float(
                        hospital_handover_duration
                    )
                reward += float(self.config["rl"]["reward_hospital_queue_weight"]) * float(
                    pending_hospital.queue_length
                )
                experience = ReplayExperience(
                    state_key=pending_hospital.state_key,
                    action_index=pending_hospital.action_index,
                    reward=reward,
                    next_state_key="terminal",
                    done=True,
                )
                self.hospital_policy.observe(experience)
                if self.hospital_env is not None:
                    self.hospital_env.step(pending_hospital.action_index, reward, {"state_key": "terminal"}, True)

    def _rl_snapshot(self) -> dict[str, Any] | None:
        dispatch_snapshot = None if self.policy is None else self.policy.snapshot()
        if (
            dispatch_snapshot is None
            and self.patrol_policy is None
            and self.hospital_policy is None
        ):
            return None
        snapshot = {} if dispatch_snapshot is None else dict(dispatch_snapshot)
        snapshot.update(
            {
                "end_to_end_enabled": self.end_to_end_rl_enabled,
                "dispatch": dispatch_snapshot,
                "patrol": None if self.patrol_policy is None else self.patrol_policy.snapshot(),
                "hospital": None if self.hospital_policy is None else self.hospital_policy.snapshot(),
            }
        )
        return snapshot

    def shutdown(self) -> None:
        if self.policy is not None:
            self.policy.save_checkpoint()
        if self.patrol_policy is not None:
            self.patrol_policy.save_checkpoint()
        if self.hospital_policy is not None:
            self.hospital_policy.save_checkpoint()

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "config_path": None if self.config_path is None else str(self.config_path),
            "steps_per_hour": self.steps_per_hour,
            "districts": len(self.districts),
            "weather_enabled": bool(self.config["weather"]["enabled"]),
            "congestion_enabled": bool(self.config["congestion"]["enabled"]),
            "demand_enabled": bool(self.config["demand"]["enabled"]),
            "events_enabled": bool(self.config["events"]["enabled"]),
            "hospital_ops_enabled": bool(self.config["hospitals"]["enabled"]),
            "rl_enabled": self.rl_enabled,
            "end_to_end_rl_enabled": self.end_to_end_rl_enabled,
            "dispatch_rl_enabled": self.dispatch_rl_enabled,
            "patrol_rl_enabled": self.patrol_rl_enabled,
            "hospital_rl_enabled": self.hospital_rl_enabled,
        }

    def snapshot(self, step: int | None = None) -> dict[str, Any]:
        resolved_step = self.current_step if step is None else step
        hospitals = []
        for state in self.hospital_states.values():
            hospitals.append(
                {
                    "hospital_id": state.hospital_id,
                    "hospital_name": state.hospital_name,
                    "district_id": state.district_id,
                    "bed_capacity": state.bed_capacity,
                    "occupied_beds": state.occupied_beds,
                    "staff_capacity": state.staff_capacity,
                    "staff_load": round(state.staff_load, 3),
                    "queue_length": state.queue_length,
                    "completed_handovers": state.completed_handovers,
                    "max_queue_seen": state.max_queue_seen,
                    "base_handover_multiplier": round(state.base_handover_multiplier, 3),
                }
            )
        districts = []
        for district in self.districts.values():
            districts.append(
                {
                    "district_id": district.district_id,
                    "row": district.row,
                    "col": district.col,
                    "incident_prior": round(district.incident_prior, 4),
                    "population_density": round(district.population_density, 4),
                    "commuter_pressure": round(district.commuter_pressure, 4),
                    "elder_ratio": round(district.elder_ratio, 4),
                    "socioeconomic_risk": round(district.socioeconomic_risk, 4),
                    "demographic_multiplier": round(district.demographic_multiplier, 4),
                }
            )
        return {
            "summary": self.summary(),
            "step": resolved_step,
            "operational_hour": self.operational_hour(resolved_step),
            "weather": self.active_weather(resolved_step).name,
            "active_events": [event.event_id for event in self.active_events(resolved_step)],
            "districts": districts,
            "hospitals": hospitals,
            "pending_dispatch_decisions": len(self.pending_dispatch),
            "pending_patrol_decisions": len(self.pending_patrol),
            "pending_hospital_decisions": len(self.pending_hospital),
            "rl": self._rl_snapshot(),
        }


def _print_direct_run_help() -> None:
    print("experimental.py is a support module, not the simulation entrypoint.")
    print("Run the experimental version from the project root with:")
    print("  python control.py --extensions-config experimental_features.json")
    print("For headless mode:")
    print("  python control.py --nogui --steps 700 --extensions-config experimental_features.json")
    print("For repeated RL training episodes:")
    print("  python tools/train_dispatch_policy.py --episodes 5 --steps 900 --extensions-config experimental_features.json")


if __name__ == "__main__":
    _print_direct_run_help()
