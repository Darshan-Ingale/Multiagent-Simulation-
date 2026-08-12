# Pune Emergency Response SUMO Simulation

This project rebuilds the Pune SUMO scenario into a reusable emergency-response simulation.

## What it does

- Uses the Pune road network generated from `Pune1.osm`
- Runs regular background traffic from `routes.rou.xml`
- Extracts hospital candidates from the OSM data and places them on drivable edges
- Spawns multiple visible ambulances in the SUMO GUI
- Creates visible incidents from live traffic or a spawned patient vehicle
- Dispatches a primary ambulance plus optional support units to each incident
- Sends the primary ambulance to the nearest hospital after pickup
- Returns ambulances to patrol so they can search for the next incident
- Requests traffic-light preemption ahead of active ambulances to simulate green corridors

## Main files

- `control.py`: compatibility entrypoint for running the simulation
- `emergency_sim/app.py`: simulation loop, ambulance agents, dispatch, incidents, and green corridors
- `emergency_sim/map_tools.py`: network helpers plus hospital extraction from `Pune1.osm`
- `emergency_sim/experimental.py`: rollback-safe experimental extension layer for weather, demand, hospital operations, and learned ambulance control
- `tools/rebuild_assets.py`: rebuild helper for regenerating SUMO assets from the Pune OSM file
- `tools/train_dispatch_policy.py`: helper for repeated headless RL training episodes
- `simulation_kpi_dashboard.ipynb`: notebook dashboard for simulation KPIs based on exported metrics

## Run the simulation

GUI mode:

```powershell
python control.py
```

Headless mode:

```powershell
python control.py --nogui --steps 600
```

Useful options:

```powershell
python control.py --ambulances 6 --incident-units 2 --steps 1200 --seed 42
```

Each run now writes structured metrics to `simulation_metrics.json` by default. You can change that path with `--metrics-out`.

```powershell
python control.py --nogui --steps 600 --metrics-out simulation_metrics.json
```

Open `simulation_kpi_dashboard.ipynb` after a run to view the KPI dashboard.

## Rollback-safe experimental feature pack

The repository now includes an optional experimental layer for:

- weather
- time-varying congestion by hour
- event-specific crowd surges
- district-level incident priors
- demographic demand variation
- hospital bed occupancy
- staff load
- ambulance queues
- hospital-specific handover congestion
- learned dispatch policy with replay buffer
- learned patrol and staging policy
- learned hospital-choice policy
- online tabular Q-learning
- checkpointed policy persistence
- Gym-style dispatch, patrol, and hospital decision environment abstractions

These features are opt-in and do not change the default simulation unless you explicitly enable them.

Enable the experimental pack:

```powershell
python control.py --extensions-config experimental_features.json
```

Rollback to the original behavior:

- run `control.py` without `--extensions-config`, or
- set `"enabled": false` inside `experimental_features.json`

The main extension files are:

- `experimental_features.json`
- `emergency_sim/experimental.py`
- `dispatch_policy_checkpoint.json` after training or long runs
- `patrol_policy_checkpoint.json` after training or long runs
- `hospital_policy_checkpoint.json` after training or long runs

Run repeated RL training episodes:

```powershell
python tools/train_dispatch_policy.py --episodes 5 --steps 900 --extensions-config experimental_features.json
```

## Rebuild the SUMO assets from OSM

```powershell
python tools/rebuild_assets.py --end 1800 --period 2.0
```

That command regenerates:

- `city.net.xml`
- `osm.poly.xml`
- `trips.trips.xml`
- `routes.rou.xml`

## Notes

- SUMO 1.25 with `traci` must be installed and available on `PATH`.
- The baseline simulation uses a goal-scoring agentic fleet model: ambulances remember hotspot history, evaluate incident severity and ETA, rebalance city coverage, request corridor priority, transport patients, and then resume proactive patrol.
- The experimental mode extends that with learned high-level ambulance behavior across dispatch, patrol/staging, and hospital choice. SUMO still handles the low-level vehicle motion.
- The default mode remains the original heuristic simulation. The experimental feature pack is isolated behind the `--extensions-config` switch for easy rollback.
- Hospital locations are derived from the Pune OSM extract instead of being hardcoded to arbitrary edges.


