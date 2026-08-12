from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import html
import json
import statistics
from typing import Iterable


def load_metrics(metrics_path: str | Path) -> dict:
    path = Path(metrics_path)
    if not path.exists():
        raise FileNotFoundError(f"{path} was not found.")
    return json.loads(path.read_text(encoding="utf-8"))


def render_notebook_dashboard(metrics_path: str | Path = "simulation_metrics.json") -> None:
    metrics_file = Path(metrics_path)
    metrics = load_metrics(metrics_file)
    rendered = build_dashboard_html(metrics, metrics_file)

    try:
        from IPython.display import HTML, display
    except Exception as exc:  # pragma: no cover - notebook fallback
        raise RuntimeError("IPython display support is required to render the notebook dashboard.") from exc

    display(HTML(rendered))


def build_dashboard_html(metrics: dict, metrics_path: Path) -> str:
    run = metrics.get("run", {})
    events = metrics.get("events", [])
    status_history = sorted(metrics.get("status_history", []), key=lambda item: item.get("step") or 0)
    incidents = sorted(metrics.get("incidents", []), key=lambda item: item.get("created_step") or 0)
    ambulances = sorted(metrics.get("ambulances", []), key=lambda item: item.get("vehicle_id") or "")
    experimental = metrics.get("experimental", {})
    experimental_summary = _as_dict(run.get("experimental")) or _as_dict(experimental.get("summary"))
    rl_snapshot = _as_dict(experimental.get("rl"))
    hospital_states = experimental.get("hospitals", []) if isinstance(experimental.get("hospitals"), list) else []
    district_profiles = experimental.get("districts", []) if isinstance(experimental.get("districts"), list) else []

    steps_executed = int(run.get("steps_executed") or run.get("max_steps") or 0)
    steps_per_hour = int(experimental_summary.get("steps_per_hour") or 3600)
    simulated_hours = steps_executed / max(1, steps_per_hour)

    completed_incidents = [incident for incident in incidents if incident.get("completed_step") is not None]
    assigned_incidents = [incident for incident in incidents if incident.get("first_assignment_step") is not None]
    arrived_incidents = [incident for incident in incidents if incident.get("first_arrival_step") is not None]
    picked_up_incidents = [incident for incident in incidents if incident.get("picked_up_step") is not None]
    hospital_arrival_incidents = [incident for incident in incidents if incident.get("hospital_arrival_step") is not None]

    dispatch_times = [_delta(incident, "first_assignment_step") for incident in incidents]
    first_arrival_times = [_delta(incident, "first_arrival_step") for incident in incidents]
    pickup_times = [_delta(incident, "picked_up_step") for incident in incidents]
    hospital_travel_times = [_delta(incident, "hospital_arrival_step", "picked_up_step") for incident in incidents]
    handover_times = [_delta(incident, "completed_step", "hospital_arrival_step") for incident in incidents]
    resolution_times = [_delta(incident, "completed_step") for incident in incidents]

    severity_counts = Counter(f"S{incident.get('severity', '?')}" for incident in incidents)
    district_counts = Counter((incident.get("district_id") or "unknown") for incident in incidents)
    weather_counts = Counter((incident.get("weather") or "unknown") for incident in incidents)
    event_type_counts = Counter((event.get("type") or "unknown") for event in events)

    peak_vehicles = max((int(sample.get("vehicles", 0)) for sample in status_history), default=0)
    peak_open_incidents = max((int(sample.get("open_incidents", 0)) for sample in status_history), default=0)
    peak_active_ambulances = max((int(sample.get("active_ambulances", 0)) for sample in status_history), default=0)
    avg_vehicles = _mean([sample.get("vehicles") for sample in status_history])
    avg_open_incidents = _mean([sample.get("open_incidents") for sample in status_history])
    avg_active_ambulances = _mean([sample.get("active_ambulances") for sample in status_history])

    total_assignments = sum(int(item.get("assignments", 0)) for item in ambulances)
    total_completed_missions = sum(int(item.get("missions_completed", 0)) for item in ambulances)
    total_respawns = sum(int(item.get("respawns", 0)) for item in ambulances)
    support_assignments = sum(
        1
        for incident in incidents
        for assignment in incident.get("assignments", [])
        if assignment.get("role") == "support"
    )
    primary_assignments = sum(
        1
        for incident in incidents
        for assignment in incident.get("assignments", [])
        if assignment.get("role") == "primary"
    )

    completion_rate = _percentage(len(completed_incidents), len(incidents))
    assignment_rate = _percentage(len(assigned_incidents), len(incidents))
    arrival_rate = _percentage(len(arrived_incidents), len(incidents))
    pickup_rate = _percentage(len(picked_up_incidents), len(incidents))
    hospital_arrival_rate = _percentage(len(hospital_arrival_incidents), len(incidents))

    policy_rows = _policy_rows(rl_snapshot)
    hospital_rows = _hospital_rows(hospital_states, incidents)
    district_rows = _district_rows(district_profiles, incidents)
    recent_incident_rows = _recent_incident_rows(incidents)
    ambulance_rows = _ambulance_rows(ambulances)
    duration_rows = [
        [
            "Dispatch to first assignment",
            _format_steps(_mean(dispatch_times)),
            _format_steps(_median(dispatch_times)),
            _format_steps(_percentile(dispatch_times, 90)),
        ],
        [
            "Creation to first arrival",
            _format_steps(_mean(first_arrival_times)),
            _format_steps(_median(first_arrival_times)),
            _format_steps(_percentile(first_arrival_times, 90)),
        ],
        [
            "Creation to pickup",
            _format_steps(_mean(pickup_times)),
            _format_steps(_median(pickup_times)),
            _format_steps(_percentile(pickup_times, 90)),
        ],
        [
            "Pickup to hospital arrival",
            _format_steps(_mean(hospital_travel_times)),
            _format_steps(_median(hospital_travel_times)),
            _format_steps(_percentile(hospital_travel_times, 90)),
        ],
        [
            "Hospital arrival to completion",
            _format_steps(_mean(handover_times)),
            _format_steps(_median(handover_times)),
            _format_steps(_percentile(handover_times, 90)),
        ],
        [
            "Creation to completion",
            _format_steps(_mean(resolution_times)),
            _format_steps(_median(resolution_times)),
            _format_steps(_percentile(resolution_times, 90)),
        ],
    ]

    metric_cards = "".join(
        [
            _metric_card("Total incidents", len(incidents), f"{len(completed_incidents)} completed"),
            _metric_card("Completion rate", f"{completion_rate:.1f}%", "completed / total incidents"),
            _metric_card("Avg dispatch", _format_steps(_mean(dispatch_times)), "incident creation to first assignment"),
            _metric_card("P90 resolution", _format_steps(_percentile(resolution_times, 90)), "90th percentile end-to-end time"),
            _metric_card("Peak load", f"{peak_open_incidents} incidents", f"{peak_active_ambulances} ambulances active"),
            _metric_card("Vehicle load", _format_number(avg_vehicles, 1), f"peak {peak_vehicles} vehicles"),
            _metric_card("Test-bed span", f"{simulated_hours:.2f} h", f"{steps_executed} executed steps"),
            _metric_card("RL mode", "enabled" if experimental_summary.get("rl_enabled") else "baseline", "experimental control layer"),
        ]
    )

    chips = [
        f"Seed {run.get('seed', 'n/a')}",
        f"Ambulances {run.get('ambulance_count', len(ambulances))}",
        f"Responders / incident {run.get('responders_per_incident', 'n/a')}",
        f"Map {Path(str(run.get('osm_path', 'n/a'))).name}",
        f"SUMO config {Path(str(run.get('sumocfg_path', 'n/a'))).name}",
        f"Weather now {experimental.get('weather', 'n/a')}",
        f"Active events {len(experimental.get('active_events', [])) if isinstance(experimental.get('active_events'), list) else 0}",
        f"Districts {experimental_summary.get('districts', len(district_profiles)) or 0}",
    ]

    policy_mode_note = "End-to-end learned high-level control is active." if experimental_summary.get("end_to_end_rl_enabled") else "Heuristic baseline with optional dispatch learning."

    html_output = f"""
<style>
    .dashboard-shell {{
        font-family: "Segoe UI", Tahoma, sans-serif;
        color: #0f172a;
        background:
            radial-gradient(circle at top right, rgba(14, 165, 233, 0.13), transparent 28%),
            linear-gradient(180deg, #f7fbff 0%, #eef5ff 100%);
        border: 1px solid #d7e3f0;
        border-radius: 28px;
        padding: 24px;
        box-shadow: 0 26px 70px rgba(15, 23, 42, 0.08);
    }}
    .hero {{
        display: flex;
        justify-content: space-between;
        align-items: end;
        gap: 20px;
        flex-wrap: wrap;
        margin-bottom: 18px;
    }}
    .hero-title {{
        font-size: 32px;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.02em;
    }}
    .hero-subtitle {{
        margin-top: 8px;
        color: #475569;
        font-size: 14px;
        max-width: 820px;
        line-height: 1.45;
    }}
    .chip-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
    }}
    .chip {{
        background: rgba(255, 255, 255, 0.82);
        border: 1px solid #d7e3f0;
        border-radius: 999px;
        padding: 8px 12px;
        font-size: 12px;
        font-weight: 700;
        color: #334155;
    }}
    .metric-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 14px;
        margin: 18px 0 22px 0;
    }}
    .metric-card {{
        background: rgba(255, 255, 255, 0.9);
        border: 1px solid #d7e3f0;
        border-radius: 18px;
        padding: 16px;
        min-height: 120px;
    }}
    .metric-title {{
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #64748b;
        font-weight: 700;
    }}
    .metric-value {{
        font-size: 28px;
        margin-top: 10px;
        font-weight: 800;
        color: #0f172a;
    }}
    .metric-note {{
        margin-top: 10px;
        font-size: 13px;
        color: #475569;
        line-height: 1.4;
    }}
    .section-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
        gap: 16px;
        margin-bottom: 16px;
    }}
    .panel {{
        background: rgba(255, 255, 255, 0.88);
        border: 1px solid #d7e3f0;
        border-radius: 20px;
        padding: 18px;
        overflow: hidden;
    }}
    .panel-title {{
        font-size: 18px;
        font-weight: 800;
        margin-bottom: 14px;
        color: #0f172a;
    }}
    .panel-subtitle {{
        color: #475569;
        font-size: 13px;
        margin: -4px 0 14px 0;
        line-height: 1.45;
    }}
    .stats-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 13px;
    }}
    .stats-table th {{
        text-align: left;
        padding: 10px 10px;
        color: #475569;
        font-weight: 700;
        border-bottom: 1px solid #d7e3f0;
        background: rgba(148, 163, 184, 0.08);
    }}
    .stats-table td {{
        padding: 10px 10px;
        border-bottom: 1px solid #edf2f7;
        vertical-align: top;
    }}
    .stats-table tr:last-child td {{
        border-bottom: none;
    }}
    .chart-svg {{
        width: 100%;
        height: auto;
        display: block;
    }}
    .pipeline-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
        gap: 12px;
        margin-bottom: 12px;
    }}
    .pipeline-card {{
        background: linear-gradient(180deg, rgba(255,255,255,0.98) 0%, rgba(246,250,255,0.92) 100%);
        border: 1px solid #d7e3f0;
        border-radius: 16px;
        padding: 14px;
    }}
    .pipeline-label {{
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #64748b;
        font-weight: 700;
    }}
    .pipeline-value {{
        font-size: 24px;
        font-weight: 800;
        margin-top: 8px;
    }}
    .pipeline-note {{
        margin-top: 8px;
        color: #475569;
        font-size: 13px;
    }}
    .callout {{
        background: rgba(15, 118, 110, 0.08);
        border: 1px solid rgba(15, 118, 110, 0.18);
        color: #115e59;
        border-radius: 18px;
        padding: 14px 16px;
        font-size: 14px;
        line-height: 1.45;
        margin-bottom: 18px;
    }}
    .empty-state {{
        color: #64748b;
        font-size: 14px;
        padding: 10px 0;
    }}
</style>

<div class="dashboard-shell">
    <div class="hero">
        <div>
            <h1 class="hero-title">Emergency Response Test-Bed Dashboard</h1>
            <div class="hero-subtitle">
                Metrics file: <strong>{_safe_text(metrics_path.name)}</strong>.
                This dashboard summarizes run configuration, operational performance, hospital pressure,
                district demand, and learned ambulance-control statistics for the current SUMO test bed.
            </div>
        </div>
        <div class="chip-row">
            {"".join(f'<div class="chip">{_safe_text(chip)}</div>' for chip in chips)}
        </div>
    </div>

    <div class="callout">
        { _safe_text(policy_mode_note) }
    </div>

    <div class="metric-grid">
        {metric_cards}
    </div>

    <div class="section-grid">
        {_panel("Operational Load Timeline", _svg_line_chart(
            status_history,
            [
                ("open_incidents", "Open incidents", "#dc2626"),
                ("active_ambulances", "Active ambulances", "#2563eb"),
                ("vehicles", "Vehicles", "#0f766e"),
            ],
            height=280,
        ), "Tracks overall test-bed pressure over time.")}
        {_panel("Incident Severity Mix", _svg_bar_chart(
            sorted(severity_counts.items()),
            color="#dc2626",
            height=280,
        ), "Shows how incident severity is distributed in this run.")}
    </div>

    <div class="section-grid">
        {_panel("Dispatch Event Profile", _svg_bar_chart(
            [(label, event_type_counts.get(label, 0)) for label in [
                "incident_created",
                "ambulance_assigned",
                "ambulance_arrived_scene",
                "patient_picked_up",
                "ambulance_arrived_hospital",
                "incident_completed",
            ]],
            color="#1d4ed8",
            height=280,
        ), "Useful for checking whether the mission pipeline is balanced or stalling at a particular stage.")}
        {_panel("Mission Output by Ambulance", _svg_bar_chart(
            [
                (item.get("vehicle_id", "n/a"), int(item.get("missions_completed", 0)))
                for item in sorted(
                    ambulances,
                    key=lambda item: (int(item.get("missions_completed", 0)), int(item.get("assignments", 0))),
                    reverse=True,
                )[:8]
            ],
            color="#0f766e",
            height=280,
        ), "Completed missions per ambulance in the current test bed run.")}
    </div>

    <div class="panel">
        <div class="panel-title">Incident Pipeline Coverage</div>
        <div class="panel-subtitle">End-to-end coverage through assignment, arrival, pickup, hospital arrival, and completion.</div>
        <div class="pipeline-grid">
            {_pipeline_card("Assigned", f"{assignment_rate:.1f}%", f"{len(assigned_incidents)} of {len(incidents)} incidents")}
            {_pipeline_card("First arrival", f"{arrival_rate:.1f}%", f"{len(arrived_incidents)} incidents reached")}
            {_pipeline_card("Pickup", f"{pickup_rate:.1f}%", f"{len(picked_up_incidents)} incidents with pickup")}
            {_pipeline_card("Hospital arrival", f"{hospital_arrival_rate:.1f}%", f"{len(hospital_arrival_incidents)} incidents reached hospital")}
            {_pipeline_card("Completed", f"{completion_rate:.1f}%", f"{len(completed_incidents)} incidents fully resolved")}
            {_pipeline_card("Support load", _format_number(_mean([len(incident.get('assignments', [])) for incident in incidents]), 2), f"{support_assignments} support assignments / {primary_assignments} primary")}
            {_pipeline_card("Respawns", total_respawns, "vehicle removals and respawn recoveries")}
            {_pipeline_card("Fleet activity", _format_number(avg_active_ambulances, 2), f"peak {peak_active_ambulances} ambulances active")}
        </div>
        {_render_table(
            ["Metric", "Mean", "Median", "P90"],
            duration_rows,
        )}
    </div>

    <div class="section-grid">
        {_panel("Hospital Operations", _render_table(
            ["Hospital", "Incidents", "Avg handover", "Beds used", "Staff load", "Queue now", "Max queue", "Completed handovers"],
            hospital_rows,
        ), "Combines live hospital state from the experimental layer with incident outcomes recorded in the run.")}
        {_panel("District Demand Profile", _render_table(
            ["District", "Incidents", "Avg severity", "Incident prior", "Demographic multiplier", "Commuter pressure"],
            district_rows,
        ), "Shows where the test bed is concentrating pressure and how the synthetic demand layer is configured.")}
    </div>

    <div class="section-grid">
        {_panel("Fleet Table", _render_table(
            ["Ambulance", "Home hospital", "Assignments", "Completed", "Respawns", "Last state", "Last intent"],
            ambulance_rows,
        ), "Useful for fleet balancing and for spotting unstable ambulances.")}
        {_panel("Recent Incidents", _render_table(
            ["Incident", "District", "Severity", "Dispatch", "Arrival", "Pickup", "Resolution", "Hospital", "Status"],
            recent_incident_rows,
        ), "Latest incidents with the most relevant timing fields for quick review.")}
    </div>

    <div class="section-grid">
        {_panel("RL Policy Health", _render_table(
            ["Policy", "Algorithm", "States", "Epsilon", "Updates", "Decisions", "Reward", "Replay", "Checkpoint"],
            policy_rows,
        ), "Shows the learning state for the dispatch, patrol, and hospital policies when experimental mode is enabled.")}
        {_panel("Test-Bed Context", _render_table(
            ["Context field", "Value"],
            _context_rows(run, experimental_summary, experimental, weather_counts, district_counts, event_type_counts),
        ), "Summarizes configuration and context fields that define the current experiment run.")}
    </div>
</div>
"""
    return html_output


def _policy_rows(rl_snapshot: dict | None) -> list[list[str]]:
    if not rl_snapshot:
        return [["No learned policy snapshot", "baseline", "n/a", "n/a", "n/a", "n/a", "n/a", "n/a", "n/a"]]

    rows = []
    policy_maps = {
        "Dispatch": _as_dict(rl_snapshot.get("dispatch")) or rl_snapshot,
        "Patrol": _as_dict(rl_snapshot.get("patrol")),
        "Hospital": _as_dict(rl_snapshot.get("hospital")),
    }
    for label, snapshot in policy_maps.items():
        if not snapshot:
            rows.append([label, "disabled", "n/a", "n/a", "n/a", "n/a", "n/a", "n/a", "n/a"])
            continue
        replay = _as_dict(snapshot.get("replay"))
        rows.append(
            [
                label,
                snapshot.get("algorithm", "n/a"),
                snapshot.get("states", "n/a"),
                _format_number(snapshot.get("epsilon"), 5),
                snapshot.get("total_updates", "n/a"),
                snapshot.get("total_decisions", "n/a"),
                _format_number(snapshot.get("total_training_rewards"), 2),
                f"{replay.get('size', 'n/a')} / {replay.get('capacity', 'n/a')}" if replay else "n/a",
                Path(str(snapshot.get("checkpoint_path", "n/a"))).name if snapshot.get("checkpoint_path") else "n/a",
            ]
        )
    return rows


def _hospital_rows(hospital_states: list[dict], incidents: list[dict]) -> list[list[str]]:
    incidents_by_hospital: dict[str, list[dict]] = defaultdict(list)
    for incident in incidents:
        hospital_key = incident.get("hospital_id") or incident.get("hospital_name")
        if hospital_key:
            incidents_by_hospital[str(hospital_key)].append(incident)

    rows = []
    if hospital_states:
        ordered_states = sorted(
            hospital_states,
            key=lambda item: (int(item.get("queue_length", 0)), int(item.get("completed_handovers", 0))),
            reverse=True,
        )
        for state in ordered_states:
            bucket = incidents_by_hospital.get(str(state.get("hospital_id")), [])
            if not bucket:
                bucket = incidents_by_hospital.get(str(state.get("hospital_name")), [])
            avg_handover = _mean([incident.get("hospital_handover_duration") for incident in bucket])
            rows.append(
                [
                    state.get("hospital_name", state.get("hospital_id", "n/a")),
                    len(bucket),
                    _format_steps(avg_handover),
                    f"{state.get('occupied_beds', 'n/a')} / {state.get('bed_capacity', 'n/a')}",
                    f"{_format_number(state.get('staff_load'), 2)} / {state.get('staff_capacity', 'n/a')}",
                    state.get("queue_length", "n/a"),
                    state.get("max_queue_seen", "n/a"),
                    state.get("completed_handovers", "n/a"),
                ]
            )
        return rows

    for hospital_name, bucket in sorted(incidents_by_hospital.items()):
        rows.append(
            [
                hospital_name,
                len(bucket),
                _format_steps(_mean([incident.get("hospital_handover_duration") for incident in bucket])),
                "n/a",
                "n/a",
                "n/a",
                "n/a",
                "n/a",
            ]
        )
    return rows


def _district_rows(district_profiles: list[dict], incidents: list[dict]) -> list[list[str]]:
    severity_buckets: dict[str, list[int]] = defaultdict(list)
    counts = Counter()
    for incident in incidents:
        district_id = str(incident.get("district_id") or "unknown")
        counts[district_id] += 1
        if incident.get("severity") is not None:
            severity_buckets[district_id].append(int(incident["severity"]))

    if district_profiles:
        rows = []
        for profile in sorted(district_profiles, key=lambda item: counts.get(str(item.get("district_id")), 0), reverse=True):
            district_id = str(profile.get("district_id", "n/a"))
            rows.append(
                [
                    district_id,
                    counts.get(district_id, 0),
                    _format_number(_mean(severity_buckets.get(district_id, [])), 2),
                    _format_number(profile.get("incident_prior"), 3),
                    _format_number(profile.get("demographic_multiplier"), 3),
                    _format_number(profile.get("commuter_pressure"), 3),
                ]
            )
        return rows

    return [[district_id, count, _format_number(_mean(severity_buckets.get(district_id, [])), 2), "n/a", "n/a", "n/a"] for district_id, count in counts.most_common()]


def _recent_incident_rows(incidents: list[dict]) -> list[list[str]]:
    rows = []
    for incident in reversed(incidents[-10:]):
        rows.append(
            [
                incident.get("incident_id", "n/a"),
                incident.get("district_id", "n/a"),
                incident.get("severity", "n/a"),
                _format_steps(_delta(incident, "first_assignment_step")),
                _format_steps(_delta(incident, "first_arrival_step")),
                _format_steps(_delta(incident, "picked_up_step")),
                _format_steps(_delta(incident, "completed_step")),
                incident.get("hospital_name") or incident.get("hospital_id") or "n/a",
                incident.get("completion_mode") or incident.get("status") or "n/a",
            ]
        )
    return rows


def _ambulance_rows(ambulances: list[dict]) -> list[list[str]]:
    rows = []
    for ambulance in sorted(
        ambulances,
        key=lambda item: (int(item.get("missions_completed", 0)), int(item.get("assignments", 0))),
        reverse=True,
    ):
        rows.append(
            [
                ambulance.get("vehicle_id", "n/a"),
                ambulance.get("home_hospital_name") or ambulance.get("home_hospital_id") or "n/a",
                ambulance.get("assignments", 0),
                ambulance.get("missions_completed", 0),
                ambulance.get("respawns", 0),
                ambulance.get("last_state", "n/a"),
                ambulance.get("last_intent", "n/a"),
            ]
        )
    return rows


def _context_rows(
    run: dict,
    experimental_summary: dict,
    experimental: dict,
    weather_counts: Counter,
    district_counts: Counter,
    event_type_counts: Counter,
) -> list[list[str]]:
    active_events = experimental.get("active_events")
    return [
        ["Run seed", run.get("seed", "n/a")],
        ["Executed steps", run.get("steps_executed", run.get("max_steps", "n/a"))],
        ["Experimental enabled", "yes" if experimental_summary.get("enabled") else "no"],
        ["RL enabled", "yes" if experimental_summary.get("rl_enabled") else "no"],
        ["End-to-end RL enabled", "yes" if experimental_summary.get("end_to_end_rl_enabled") else "no"],
        ["Current weather", experimental.get("weather", "n/a")],
        ["Active events now", ", ".join(str(item) for item in active_events) if isinstance(active_events, list) and active_events else "none"],
        ["Distinct weather seen in incidents", ", ".join(sorted(weather_counts)) if weather_counts else "n/a"],
        ["Busiest district", district_counts.most_common(1)[0][0] if district_counts else "n/a"],
        ["Incident created events", event_type_counts.get("incident_created", 0)],
        ["Incident completed events", event_type_counts.get("incident_completed", 0)],
    ]


def _panel(title: str, body: str, subtitle: str = "") -> str:
    subtitle_html = f'<div class="panel-subtitle">{_safe_text(subtitle)}</div>' if subtitle else ""
    return f"""
    <section class="panel">
        <div class="panel-title">{_safe_text(title)}</div>
        {subtitle_html}
        {body}
    </section>
    """


def _metric_card(title: str, value, note: str = "") -> str:
    return f"""
    <div class="metric-card">
        <div class="metric-title">{_safe_text(title)}</div>
        <div class="metric-value">{_safe_text(value)}</div>
        <div class="metric-note">{_safe_text(note)}</div>
    </div>
    """


def _pipeline_card(label: str, value, note: str) -> str:
    return f"""
    <div class="pipeline-card">
        <div class="pipeline-label">{_safe_text(label)}</div>
        <div class="pipeline-value">{_safe_text(value)}</div>
        <div class="pipeline-note">{_safe_text(note)}</div>
    </div>
    """


def _render_table(columns: list[str], rows: list[list[object]]) -> str:
    if not rows:
        return '<div class="empty-state">No rows available.</div>'
    header = "".join(f"<th>{_safe_text(column)}</th>" for column in columns)
    body_rows = []
    for row in rows:
        body_rows.append("<tr>" + "".join(f"<td>{_safe_text(cell)}</td>" for cell in row) + "</tr>")
    return f"""
    <table class="stats-table">
        <thead><tr>{header}</tr></thead>
        <tbody>{''.join(body_rows)}</tbody>
    </table>
    """


def _svg_bar_chart(data: Iterable[tuple[object, object]], color: str, width: int = 560, height: int = 260) -> str:
    points = [(str(label), float(value)) for label, value in data if value is not None]
    if not points:
        return '<div class="empty-state">No data available yet.</div>'

    left, right, top, bottom = 46, 18, 20, 52
    chart_width = width - left - right
    chart_height = height - top - bottom
    max_value = max(value for _, value in points) or 1.0
    slot = chart_width / max(len(points), 1)
    bars = []
    labels = []

    for index, (label, value) in enumerate(points):
        bar_width = max(20.0, slot - 18.0)
        x = left + index * slot + (slot - bar_width) / 2
        bar_height = 0.0 if max_value <= 0 else (value / max_value) * chart_height
        y = top + chart_height - bar_height
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" rx="10" fill="{color}" opacity="0.9" />'
        )
        bars.append(
            f'<text x="{x + bar_width / 2:.1f}" y="{max(top + 12, y - 7):.1f}" text-anchor="middle" font-size="12" fill="#0f172a">{value:.0f}</text>'
        )
        labels.append(
            f'<text x="{x + bar_width / 2:.1f}" y="{top + chart_height + 20:.1f}" text-anchor="middle" font-size="12" fill="#475569">{_safe_text(label)}</text>'
        )

    return f"""
    <svg viewBox="0 0 {width} {height}" class="chart-svg" role="img">
        <line x1="{left}" y1="{top + chart_height}" x2="{width - right}" y2="{top + chart_height}" stroke="#cbd5e1" stroke-width="1.5" />
        {''.join(bars)}
        {''.join(labels)}
    </svg>
    """


def _svg_line_chart(history: list[dict], series: list[tuple[str, str, str]], width: int = 640, height: int = 300) -> str:
    if not history:
        return '<div class="empty-state">No status history available yet.</div>'

    left, right, top, bottom = 44, 18, 18, 40
    chart_width = width - left - right
    chart_height = height - top - bottom
    min_x = min(int(item.get("step", 0)) for item in history)
    max_x = max(int(item.get("step", 0)) for item in history)
    span_x = max(1, max_x - min_x)
    max_y = max(1, max(max(float(item.get(key, 0)) for item in history) for key, _, _ in series))

    grid = []
    tick_count = min(6, int(max_y) + 1)
    for tick_index in range(tick_count + 1):
        tick_value = (max_y / max(1, tick_count)) * tick_index
        y = top + chart_height - (tick_value / max_y) * chart_height
        grid.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="#eef2f7" stroke-width="1" />')
        grid.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{tick_value:.0f}</text>')

    lines = []
    legend = []
    for legend_index, (key, label, color) in enumerate(series):
        points = []
        for item in history:
            step = float(item.get("step", 0))
            value = float(item.get(key, 0))
            x = left + ((step - min_x) / span_x) * chart_width
            y = top + chart_height - (value / max_y) * chart_height
            points.append(f"{x:.1f},{y:.1f}")
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" points="{" ".join(points)}" />')
        legend_x = left + legend_index * 170
        legend.append(
            f'<rect x="{legend_x}" y="{height - 18}" width="12" height="12" rx="3" fill="{color}" />'
            f'<text x="{legend_x + 18}" y="{height - 8}" font-size="12" fill="#334155">{_safe_text(label)}</text>'
        )

    return f"""
    <svg viewBox="0 0 {width} {height}" class="chart-svg" role="img">
        {''.join(grid)}
        <line x1="{left}" y1="{top + chart_height}" x2="{width - right}" y2="{top + chart_height}" stroke="#cbd5e1" stroke-width="1.5" />
        <line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_height}" stroke="#cbd5e1" stroke-width="1.5" />
        {''.join(lines)}
        <text x="{left}" y="{top + chart_height + 24}" font-size="12" fill="#64748b">step {min_x}</text>
        <text x="{width - right}" y="{top + chart_height + 24}" text-anchor="end" font-size="12" fill="#64748b">step {max_x}</text>
        {''.join(legend)}
    </svg>
    """


def _delta(record: dict, end_key: str, start_key: str = "created_step") -> int | None:
    start = record.get(start_key)
    end = record.get(end_key)
    if start is None or end is None:
        return None
    return int(end) - int(start)


def _mean(values: Iterable[object]) -> float | None:
    cleaned = [float(value) for value in values if value is not None]
    if not cleaned:
        return None
    return statistics.mean(cleaned)


def _median(values: Iterable[object]) -> float | None:
    cleaned = sorted(float(value) for value in values if value is not None)
    if not cleaned:
        return None
    return statistics.median(cleaned)


def _percentile(values: Iterable[object], percentile: float) -> float | None:
    cleaned = sorted(float(value) for value in values if value is not None)
    if not cleaned:
        return None
    if len(cleaned) == 1:
        return cleaned[0]
    rank = (percentile / 100.0) * (len(cleaned) - 1)
    lower_index = int(rank)
    upper_index = min(len(cleaned) - 1, lower_index + 1)
    fraction = rank - lower_index
    return cleaned[lower_index] + (cleaned[upper_index] - cleaned[lower_index]) * fraction


def _percentage(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return (numerator / denominator) * 100.0


def _format_steps(value: object) -> str:
    if value is None:
        return "n/a"
    total_seconds = int(round(float(value)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    return f"{minutes:02d}m {seconds:02d}s"


def _format_number(value: object, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _safe_text(value: object) -> str:
    if value is None or value == "":
        return "n/a"
    return html.escape(str(value))


def _as_dict(value: object) -> dict:
    return value if isinstance(value, dict) else {}
