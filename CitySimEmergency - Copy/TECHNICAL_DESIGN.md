# Pune Emergency Response SUMO Simulation

## Technical Design Document Written in Stages

I wrote this document as a staged technical record of how I built the project. I use first-person language intentionally so that I can reuse parts of this document directly in a thesis, project report, methodology chapter, or research paper draft without having to completely rewrite the voice.

This document reflects the current repository state in:

- [control.py](C:/CitySimEmergency - Copy/control.py)
- [emergency_sim/app.py](C:/CitySimEmergency - Copy/emergency_sim/app.py)
- [emergency_sim/experimental.py](C:/CitySimEmergency - Copy/emergency_sim/experimental.py)
- [emergency_sim/map_tools.py](C:/CitySimEmergency - Copy/emergency_sim/map_tools.py)
- [tools/rebuild_assets.py](C:/CitySimEmergency - Copy/tools/rebuild_assets.py)
- [tools/train_dispatch_policy.py](C:/CitySimEmergency - Copy/tools/train_dispatch_policy.py)
- [experimental_features.json](C:/CitySimEmergency - Copy/experimental_features.json)
- [simulation_kpi_dashboard.ipynb](C:/CitySimEmergency - Copy/simulation_kpi_dashboard.ipynb)

## Stage 1. Defining the Problem I Wanted to Solve

I started this project with a clear objective: I wanted to simulate emergency medical response over a realistic urban road network instead of using an abstract grid or a toy traffic model. I chose Pune because I wanted the project to feel geographically grounded and because OpenStreetMap data for the city could be converted into a usable SUMO network.

At this stage, the problem I was trying to solve was not just "move ambulances on a map." I wanted a system that could represent:

- civilian traffic,
- emergency incidents,
- hospitals,
- multiple ambulances,
- congestion,
- emergency routing,
- response timing,
- handover delays,
- and later, learned ambulance decision-making.

The high-level research question I had in mind was:

> How can I model and improve ambulance response behavior in a realistic urban traffic environment using SUMO, staged operational logic, and eventually learned decision policies?

## Stage 2. Rebuilding the Pune Map and Traffic Assets

Once I had the project goals clear, I needed a usable traffic network. I used [Pune1.osm](C:/CitySimEmergency - Copy/Pune1.osm) as the geographic source file and built the SUMO assets from it using [tools/rebuild_assets.py](C:/CitySimEmergency - Copy/tools/rebuild_assets.py).

The rebuild pipeline performs four important steps:

1. It converts the OSM map into a SUMO road network using `netconvert`.
2. It creates visual polygon overlays using `polyconvert`.
3. It generates background trips using `randomTrips.py`.
4. It routes those trips using `duarouter`.

The generated artifacts are:

- [city.net.xml](C:/CitySimEmergency - Copy/city.net.xml)
- [osm.poly.xml](C:/CitySimEmergency - Copy/osm.poly.xml)
- [trips.trips.xml](C:/CitySimEmergency - Copy/trips.trips.xml)
- [routes.rou.xml](C:/CitySimEmergency - Copy/routes.rou.xml)

I also made civilian traffic visually explicit. Instead of leaving vehicles in SUMO's default triangle-like representation, I enforced passenger car rendering in the route generation pipeline. This is handled in [tools/rebuild_assets.py](C:/CitySimEmergency - Copy/tools/rebuild_assets.py), which ensures passenger vehicles use:

- `vClass="passenger"`
- `guiShape="passenger"`

This matters more than it seems. For a research demo or project presentation, visual credibility matters. If the city traffic looks like stylized markers instead of vehicles, the simulation feels less grounded.

The reproducible asset rebuild command is:

```powershell
python tools/rebuild_assets.py --end 1800 --period 2.0
```

## Stage 3. Building the Baseline Simulation Loop

After I had a valid Pune road network, I built the main runtime controller in [emergency_sim/app.py](C:/CitySimEmergency - Copy/emergency_sim/app.py), with [control.py](C:/CitySimEmergency - Copy/control.py) acting as the entrypoint.

The runtime model is simple in structure but rich in behavior. I use TraCI to control SUMO step by step. Each simulation step advances traffic and then lets my Python controller make ambulance-related decisions.

The baseline loop is:

1. advance SUMO by one step,
2. update experimental context if enabled,
3. decay hotspot memory,
4. create an incident if the schedule allows,
5. dispatch ambulances,
6. reposition idle ambulances,
7. update each ambulance state,
8. request or restore green corridors,
9. clean up completed incidents,
10. log status and metrics.

The system is therefore event-driven at the mission level, but simulation-driven at the traffic level.

I kept the simulation lifecycle concentrated in one controller because this made it much easier to reason about:

- startup state,
- ambulance spawning,
- incident creation,
- dispatch,
- patient transport,
- hospital handover,
- metrics flush,
- shutdown and cleanup.

## Stage 4. Representing Hospitals, Incidents, and Ambulances

The next thing I needed was a clean operational model.

### Hospitals

I did not want to hardcode hospitals to arbitrary edges. Instead, I built OSM hospital extraction in [emergency_sim/map_tools.py](C:/CitySimEmergency - Copy/emergency_sim/map_tools.py). The logic scans OSM nodes and ways for hospital-related tags such as:

- `amenity = hospital`
- `healthcare = hospital`

Then I project those coordinates into SUMO space, snap them to drivable edges, and keep a spatially spread set of hospital anchors. If hospital extraction fails, I fall back to synthetic hospital placement on drivable edges so the simulation does not collapse.

### Incidents

I modeled incidents as structured objects rather than just temporary markers. Each incident stores:

- incident ID,
- edge ID,
- lane ID,
- position on lane,
- Cartesian coordinates,
- severity,
- assigned responders,
- hospital target,
- pickup state,
- completion state.

The current incident-generation approach is hybrid:

1. I first try to turn an existing civilian vehicle into an incident.
2. If no suitable candidate exists, I fall back to a random drivable anchor.

That means the current implementation is not purely random-only or purely vehicle-only. It is a mixed strategy designed to keep the scenario alive under different traffic conditions.

### Ambulances

Each ambulance is modeled as an `AmbulanceAgent` with:

- a current state,
- a current role,
- a home hospital,
- an assigned incident,
- a patrol target,
- a mission intent,
- and a short memory log.

The ambulance states currently used are:

- `patrolling`
- `responding`
- `on_scene`
- `to_hospital`
- `handover`

This state machine gave me a practical way to represent emergency behavior without pretending that everything can be reduced to a single shortest-path problem.

## Stage 5. Designing the Rule-Based Agentic Baseline

Before introducing learned behavior, I first built a strong agentic heuristic baseline. I did that deliberately. I wanted a controller that already behaved sensibly before adding RL.

The baseline agentic logic does three important things:

### Dispatch reasoning

In the baseline controller, ambulances are scored against incidents using factors such as:

- incident severity,
- estimated travel time,
- incident age,
- hotspot intensity,
- ambulance mission experience,
- and coverage pressure around the ambulance's home hospital.

This gives a scored ranking rather than a single hardcoded rule.

### Patrol and staging reasoning

Idle ambulances do not wander randomly all the time. I built patrol scoring so that ambulances can:

- stage near hotspot edges,
- protect hospital corridors,
- rebalance coverage gaps,
- or explore a fresh area.

This creates the "agentic" feel of the baseline: each ambulance carries a local intent and acts with some internal reasoning rather than simply waiting passively.

### Hospital selection reasoning

Initially, hospital choice was based primarily on route reachability and travel cost. Once I introduced hospital operational modeling, I extended hospital selection so that queue pressure, bed occupancy, and staff load also influence the decision.

This baseline mattered because it gave me:

- a stable control condition for comparison,
- a fallback mode when RL is disabled,
- and a practical behavior layer I could incrementally replace.

## Stage 6. Adding Realism Beyond Static Traffic

Once the baseline simulation was working, I wanted the city to behave less like a static map and more like an operational environment. I implemented this optional realism layer in [emergency_sim/experimental.py](C:/CitySimEmergency - Copy/emergency_sim/experimental.py), with configuration in [experimental_features.json](C:/CitySimEmergency - Copy/experimental_features.json).

I kept this entire layer rollback-safe. That means the default simulation remains usable without it, and I only enable the richer behavior when I run:

```powershell
python control.py --extensions-config experimental_features.json
```

The realism layer currently includes:

- weather windows,
- time-varying congestion by hour,
- event-specific crowd surges,
- district-level incident priors,
- demographic demand variation,
- hospital bed occupancy,
- hospital staff load,
- hospital queue buildup,
- and variable handover congestion across hospitals.

I treated this as a separate stage because it changes the environment dynamics, not just the ambulance policy. In research terms, this stage changes the task distribution faced by the agents.

## Stage 7. Introducing Learned Ambulance Behavior

This was the stage where I moved from a purely heuristic controller to learned ambulance decision-making.

I want to be precise here, because "end-to-end learned" can mean different things depending on the project. In this repository, the current learned layer is end-to-end at the high-level ambulance mission decision layer, not at the low-level vehicle dynamics layer.

That means:

- SUMO still handles vehicle motion and route execution,
- but the learned layer now makes key ambulance mission decisions.

### What is learned now

In the current experimental mode, I added three learned decision heads:

1. **Dispatch policy**
   This policy chooses the primary ambulance among the best candidate responders for an incident.

2. **Patrol and staging policy**
   This policy chooses where idle ambulances reposition when they are not actively serving an incident.

3. **Hospital-choice policy**
   This policy chooses the hospital destination after patient pickup among the reachable hospital candidates.

These policies are implemented in [emergency_sim/experimental.py](C:/CitySimEmergency - Copy/emergency_sim/experimental.py) using:

- tabular Q-learning,
- replay buffers,
- checkpoint persistence,
- and Gym-style observation/step abstractions.

The learned checkpoints are written to:

- [dispatch_policy_checkpoint.json](C:/CitySimEmergency - Copy/dispatch_policy_checkpoint.json)
- [patrol_policy_checkpoint.json](C:/CitySimEmergency - Copy/patrol_policy_checkpoint.json)
- [hospital_policy_checkpoint.json](C:/CitySimEmergency - Copy/hospital_policy_checkpoint.json)

### Why I chose this design

I chose this staged RL design for practical reasons:

- I could add learning without breaking the baseline mode.
- I could train online from repeated headless episodes.
- I could evaluate dispatch, patrol, and hospital selection separately.
- I could keep the project transparent enough for explanation in a paper.

I did not jump directly to a deep neural controller because:

- the state/action space is still structured and manageable,
- a tabular controller is easier to debug and explain,
- and the current project benefits from interpretability during iteration.

### What is still not learned

Even after this stage, some parts remain heuristic or simulator-driven:

- support-unit assignment,
- scene dwell timing,
- green-corridor actuation,
- incident generation,
- and low-level driving.

So the most accurate description is:

> I implemented a hybrid system in which SUMO handles traffic execution, while an experimental learned control layer handles dispatch, staging, and hospital choice for ambulances.

## Stage 8. Building the KPI and Research Instrumentation Layer

After I had the operational logic working, I needed the project to produce evidence, not just animation. That led to the metrics export pipeline and dashboard work.

The simulation exports structured run data to [simulation_metrics.json](C:/CitySimEmergency - Copy/simulation_metrics.json). The exported data includes:

- run metadata,
- events,
- status history,
- incident lifecycle information,
- ambulance lifecycle information,
- experimental context snapshots,
- and learned-policy statistics.

I then built [simulation_kpi_dashboard.ipynb](C:/CitySimEmergency - Copy/simulation_kpi_dashboard.ipynb) so I could inspect the results after a run without manually parsing raw JSON.

This dashboard lets me analyze:

- total incidents,
- completed incidents,
- resolution time,
- transport time,
- ambulance activity levels,
- recent incidents,
- hospital pressure,
- and learned-policy snapshots.

For a research paper, this stage is important because it turns the simulator into an evaluation environment rather than just a visual prototype.

## Stage 9. Visual Design Choices I Added for Interpretability

I made the SUMO GUI carry semantic meaning instead of showing everything in default colors.

### Vehicle and marker colors

The current visual encoding is:

- idle ambulance: dark red,
- primary active ambulance: bright red,
- support ambulance: orange,
- patient vehicle: orange,
- incident marker: light red,
- hospital marker: blue.

### Ambulance route overlays

I also added route overlays in the GUI so that active ambulance paths are visible during:

- response to an incident,
- and transport to a hospital.

The route colors currently mean:

- red route: primary emergency response path,
- orange route: support response path,
- blue route: patient transport path to hospital.

This stage matters because explainability in a simulation is not only numerical. Visual semantics help with debugging, presentations, and qualitative interpretation.

## Stage 10. Current System Architecture

At the current stage, the architecture is split into five practical layers:

1. **Map and asset layer**
   Built from OSM into SUMO network and route assets.

2. **Runtime simulation layer**
   Managed in [emergency_sim/app.py](C:/CitySimEmergency - Copy/emergency_sim/app.py), which owns incidents, ambulances, dispatch, transport, and metrics.

3. **Experimental realism layer**
   Managed in [emergency_sim/experimental.py](C:/CitySimEmergency - Copy/emergency_sim/experimental.py), which adds weather, demand, congestion, hospital operations, and learning.

4. **Training layer**
   Managed in [tools/train_dispatch_policy.py](C:/CitySimEmergency - Copy/tools/train_dispatch_policy.py), which runs repeated headless episodes.

5. **Analysis layer**
   Managed in [simulation_kpi_dashboard.ipynb](C:/CitySimEmergency - Copy/simulation_kpi_dashboard.ipynb), which turns exported metrics into KPI views.

This separation is one of the reasons the project has stayed manageable. Each stage of the build added capability, but I kept the integration boundaries explicit.

## Stage 11. Limitations I Would State Honestly in a Paper

I would describe the current system honestly as a strong experimental platform, not a finished city-scale deployment model.

The main limitations are:

- low-level vehicle control is still handled by SUMO rather than a learned agent,
- support-responder allocation is still heuristic,
- handover and scene times are still modeled, not learned,
- the learned layer is tabular Q-learning rather than deep RL,
- map connectivity in the imported OSM network can still produce routing warnings,
- and training is still online and relatively lightweight compared with large-scale RL pipelines.

These limitations do not make the project weak. They simply define its current maturity. In fact, being explicit about them makes the research framing stronger.

## Stage 12. Reproducibility Commands I Use

### Rebuild the city assets

```powershell
python tools/rebuild_assets.py --end 1800 --period 2.0
```

### Run the baseline GUI simulation

```powershell
python control.py
```

### Run the baseline headless simulation

```powershell
python control.py --nogui --steps 600
```

### Run the experimental learned-control version

```powershell
python control.py --extensions-config experimental_features.json
```

### Run the experimental learned-control version headless

```powershell
python control.py --nogui --steps 700 --extensions-config experimental_features.json
```

### Train the learned policies

```powershell
python tools/train_dispatch_policy.py --episodes 5 --steps 900 --extensions-config experimental_features.json
```

### Open the KPI dashboard

First generate a metrics file, then open:

- [simulation_kpi_dashboard.ipynb](C:/CitySimEmergency - Copy/simulation_kpi_dashboard.ipynb)

## Stage 13. How I Would Describe the Project in One Research Paragraph

If I needed a clean paper-ready description, I would write it like this:

> I developed a SUMO-based emergency-response simulation over a Pune road network reconstructed from OpenStreetMap. The system models civilian traffic, incidents, hospitals, ambulance dispatch, patient transport, green-corridor signaling, hospital handover delays, and structured KPI export. I first built a rule-based agentic baseline in which ambulances make scored dispatch and patrol decisions. I then extended the simulator with a rollback-safe experimental layer that introduces weather, hourly congestion, district-level demand priors, event surges, demographic demand variation, hospital operational constraints, and learned high-level ambulance control. In the current implementation, tabular Q-learning policies with replay buffers and checkpointing are used for primary dispatch, patrol/staging, and hospital choice, while SUMO continues to manage low-level traffic execution.

## Stage 14. What This Document Is Meant to Support

I wrote this document so I can reuse it for:

- technical viva preparation,
- thesis methodology writing,
- project report chapters,
- system architecture explanation,
- reproducibility notes,
- and future feature planning.

Because I wrote it in stages, it also shows the evolution of the system rather than only the final state. That is useful in research writing because it makes the development logic easier to justify.
