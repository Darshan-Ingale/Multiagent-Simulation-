# Pune Emergency Response Simulation

## Updated Mermaid Architecture Diagrams

This document contains Mermaid diagrams for the current version of the project. The diagrams reflect the updated system in which the experimental layer can learn high-level ambulance behavior across:

- primary dispatch,
- patrol and staging,
- hospital choice.

The diagrams are intended for:

- technical documentation,
- project reports,
- thesis writing,
- and research paper figures.

## 1. Updated System Architecture Overview

```mermaid
flowchart LR
    User["Researcher / Operator"] --> CLI["CLI Entry Point\ncontrol.py"]
    CLI --> App["Main Simulation Controller\nemergency_sim/app.py"]

    subgraph Assets["Scenario Assets"]
        OSM["Pune1.osm"]
        Net["city.net.xml"]
        Poly["osm.poly.xml"]
        Trips["trips.trips.xml"]
        Routes["routes.rou.xml"]
        Config["city.sumocfg"]
        ExpConfig["experimental_features.json"]
    end

    subgraph Offline["Offline Preparation Layer"]
        Rebuild["tools/rebuild_assets.py"]
        Netconvert["SUMO netconvert"]
        Polyconvert["SUMO polyconvert"]
        RandomTrips["SUMO randomTrips.py"]
        Duarouter["SUMO duarouter"]
    end

    OSM --> Rebuild
    Rebuild --> Netconvert --> Net
    Rebuild --> Polyconvert --> Poly
    Rebuild --> RandomTrips --> Trips
    Rebuild --> Duarouter --> Routes

    Config --> App
    Net --> App
    Routes --> App
    Poly --> App
    OSM --> MapTools["Map and Hospital Utilities\nemergency_sim/map_tools.py"]
    Net --> MapTools
    MapTools --> App
    ExpConfig --> Experimental["Experimental Controller\nemergency_sim/experimental.py"]
    Experimental --> App

    subgraph Runtime["Runtime Control Layer"]
        Incidents["Incident Generation"]
        Dispatch["Dispatch Layer"]
        Patrol["Patrol / Reposition Layer"]
        HospitalLogic["Hospital Selection / Handover"]
        Green["Green Corridor Controller"]
        Metrics["Metrics Export"]
        Visuals["Route Overlay / POIs / Colors"]
    end

    App --> Incidents
    App --> Dispatch
    App --> Patrol
    App --> HospitalLogic
    App --> Green
    App --> Metrics
    App --> Visuals

    subgraph SUMO["SUMO Runtime"]
        TraCI["TraCI API"]
        SumoCore["sumo / sumo-gui"]
        Civilians["Civilian Vehicles"]
        Ambulances["Ambulance Vehicles"]
        POIs["Incidents / Hospitals / Patients"]
        TLS["Traffic Lights"]
    end

    App <--> TraCI
    TraCI <--> SumoCore
    SumoCore --> Civilians
    SumoCore --> Ambulances
    SumoCore --> POIs
    SumoCore --> TLS

    Metrics --> MetricsFile["simulation_metrics.json"]
    MetricsFile --> Dashboard["simulation_kpi_dashboard.ipynb"]
```

## 2. Runtime Control Loop

```mermaid
flowchart TD
    Start["Start main()"] --> Launch["Launch sumo or sumo-gui via TraCI"]
    Launch --> Bootstrap["Bootstrap"]
    Bootstrap --> Types["Define vehicle types"]
    Types --> Hospitals["Publish hospital POIs"]
    Hospitals --> Spawn["Spawn ambulances"]
    Spawn --> Loop["Per-step control loop"]

    Loop --> Step["traci.simulationStep()"]
    Step --> ExperimentalTick["Experimental tick\nweather / congestion / hospital ops"]
    ExperimentalTick --> Hotspots["Decay hotspot memory"]
    Hotspots --> IncidentCheck["Maybe create incident"]
    IncidentCheck --> Dispatch["Dispatch open incidents"]
    Dispatch --> Reposition["Reposition idle ambulances"]
    Reposition --> AmbulanceTick["Tick each ambulance state machine"]
    AmbulanceTick --> RouteOverlay["Refresh ambulance route overlays"]
    RouteOverlay --> Green["Update green corridors"]
    Green --> Cleanup["Cleanup completed incidents"]
    Cleanup --> Status["Log status snapshot"]
    Status --> Continue{"More steps?"}
    Continue -->|Yes| Loop
    Continue -->|No| Shutdown["Shutdown"]

    Shutdown --> SavePolicies["Save experimental checkpoints"]
    SavePolicies --> Flush["Flush metrics"]
    Flush --> Close["Close TraCI"]
```

## 3. Ambulance Mission State Machine

```mermaid
stateDiagram-v2
    [*] --> Patrolling

    Patrolling --> Responding: Incident assigned
    Responding --> OnScene: Reach incident
    OnScene --> ToHospital: Primary unit picks up patient
    OnScene --> Patrolling: Support unit released
    ToHospital --> Handover: Reach hospital
    Handover --> Patrolling: Handover complete

    Responding --> Patrolling: Assignment cleared
    ToHospital --> Patrolling: Vehicle removed after delivery
    Handover --> Patrolling: Respawn / reset
```

## 4. Learned Ambulance Control Architecture

```mermaid
flowchart TD
    subgraph Inputs["Operational Inputs"]
        Severity["Incident Severity"]
        ETA["Travel Time Estimates"]
        Coverage["Coverage Pressure"]
        Hotspots["Hotspot Memory"]
        District["District Demand Context"]
        Weather["Weather State"]
        Congestion["Congestion State"]
        HospitalOps["Queue / Bed / Staff State"]
    end

    subgraph Baseline["Heuristic Candidate Generation"]
        DispatchScores["Rank Dispatch Candidates"]
        PatrolScores["Rank Patrol / Staging Options"]
        HospitalScores["Rank Reachable Hospitals"]
    end

    Severity --> DispatchScores
    ETA --> DispatchScores
    Coverage --> DispatchScores
    Hotspots --> DispatchScores
    District --> DispatchScores
    Weather --> DispatchScores
    Congestion --> DispatchScores

    ETA --> PatrolScores
    Coverage --> PatrolScores
    Hotspots --> PatrolScores
    District --> PatrolScores
    Weather --> PatrolScores

    ETA --> HospitalScores
    HospitalOps --> HospitalScores
    District --> HospitalScores
    Weather --> HospitalScores

    subgraph Learned["Experimental Learned Control Layer"]
        DispatchEnv["Dispatch Gym-style Env"]
        DispatchPolicy["Dispatch Q-learning Policy"]
        PatrolEnv["Patrol Gym-style Env"]
        PatrolPolicy["Patrol Q-learning Policy"]
        HospitalEnv["Hospital Gym-style Env"]
        HospitalPolicy["Hospital Q-learning Policy"]
        Replay["Replay Buffers"]
        Checkpoints["Checkpoint Files\n dispatch / patrol / hospital"]
    end

    DispatchScores --> DispatchEnv --> DispatchPolicy
    PatrolScores --> PatrolEnv --> PatrolPolicy
    HospitalScores --> HospitalEnv --> HospitalPolicy

    DispatchPolicy --> DispatchAction["Choose primary ambulance"]
    PatrolPolicy --> PatrolAction["Choose staging target"]
    HospitalPolicy --> HospitalAction["Choose destination hospital"]

    DispatchAction --> Replay
    PatrolAction --> Replay
    HospitalAction --> Replay
    Replay --> DispatchPolicy
    Replay --> PatrolPolicy
    Replay --> HospitalPolicy
    DispatchPolicy --> Checkpoints
    PatrolPolicy --> Checkpoints
    HospitalPolicy --> Checkpoints
```

## 5. Experimental Realism Layer

```mermaid
flowchart LR
    Config["experimental_features.json"] --> Experimental["ExperimentalController"]

    subgraph Demand["Demand and Environment Modeling"]
        Clock["Operational Clock"]
        Weather["Weather Windows"]
        Congestion["Hourly Congestion"]
        Districts["District Grid and Priors"]
        Demographics["Demographic Variation"]
        Events["Event Surge Modeling"]
    end

    subgraph Hospitals["Hospital Operations Modeling"]
        Beds["Bed Occupancy"]
        Staff["Staff Load"]
        Queue["Ambulance Queue"]
        Handover["Dynamic Handover Duration"]
    end

    subgraph RL["Learned Decision Heads"]
        DispatchRL["Dispatch Policy"]
        PatrolRL["Patrol Policy"]
        HospitalRL["Hospital Policy"]
    end

    Experimental --> Clock
    Experimental --> Weather
    Experimental --> Congestion
    Experimental --> Districts
    Experimental --> Demographics
    Experimental --> Events
    Experimental --> Beds
    Experimental --> Staff
    Experimental --> Queue
    Experimental --> Handover
    Experimental --> DispatchRL
    Experimental --> PatrolRL
    Experimental --> HospitalRL
```

## 6. Multi-Policy Training Workflow

```mermaid
flowchart TD
    Trainer["tools/train_dispatch_policy.py"] --> Episodes["Run N headless episodes"]
    Episodes --> Launch["Call main simulation with\n--extensions-config experimental_features.json"]
    Launch --> Simulation["Simulation episode"]

    subgraph DuringEpisode["During each episode"]
        PatrolDecision["Choose patrol / staging action"]
        DispatchDecision["Choose primary dispatch action"]
        HospitalDecision["Choose hospital action"]
        MissionOutcome["Observe assignment, transport, handover, completion"]
        Reward["Compute policy rewards"]
        Replay["Replay buffer updates"]
        QUpdate["Q-table updates"]
    end

    Simulation --> PatrolDecision
    Simulation --> DispatchDecision
    Simulation --> HospitalDecision
    PatrolDecision --> MissionOutcome
    DispatchDecision --> MissionOutcome
    HospitalDecision --> MissionOutcome
    MissionOutcome --> Reward
    Reward --> Replay
    Replay --> QUpdate
    QUpdate --> Save["Save dispatch / patrol / hospital checkpoints"]
    Save --> Next{"More episodes?"}
    Next -->|Yes| Episodes
    Next -->|No| Learned["Learned checkpoint files"]
```

## 7. Metrics and Analytics Pipeline

```mermaid
flowchart LR
    Simulation["Simulation Run"] --> Metrics["simulation_metrics.json"]

    subgraph MetricsGroups["Recorded Metric Groups"]
        RunMeta["Run Metadata"]
        Events["Lifecycle Events"]
        Status["Status History"]
        Incidents["Per-incident Records"]
        Ambulances["Per-ambulance Records"]
        Experimental["Experimental Snapshot"]
        RLStats["Dispatch / Patrol / Hospital RL Snapshots"]
    end

    Metrics --> RunMeta
    Metrics --> Events
    Metrics --> Status
    Metrics --> Incidents
    Metrics --> Ambulances
    Metrics --> Experimental
    Metrics --> RLStats

    Metrics --> Dashboard["simulation_kpi_dashboard.ipynb"]
    Dashboard --> KPIs["KPI Summary Cards"]
    Dashboard --> Charts["Operational Charts"]
    Dashboard --> Tables["Incident / Ambulance Tables"]
    Dashboard --> Research["Paper Figures / Analysis"]
```

## 8. Rollback-Safe Boundary

```mermaid
flowchart LR
    Baseline["Baseline Mode\npython control.py"] --> Divider["Rollback-safe boundary"]
    ExperimentalFlag["--extensions-config experimental_features.json"] --> Experimental["Experimental Mode"]
    Experimental --> Divider

    Divider --> Heuristic["Heuristic baseline remains available"]
    Divider --> Learned["Learned control remains optional"]
    Divider --> Rollback1["Remove --extensions-config to revert"]
    Divider --> Rollback2["Set enabled = false in experimental_features.json"]
    Divider --> Rollback3["Ignore checkpoint and training files"]
```

## 9. Suggested Figure Usage

If I were using these diagrams in a paper or report, I would use them like this:

- Diagram 1 for the overall system architecture figure.
- Diagram 2 for the runtime methodology section.
- Diagram 3 for the ambulance operational state machine.
- Diagram 4 for the learned-control system figure.
- Diagram 5 for the realism and environment-modeling section.
- Diagram 6 for the training methodology section.
- Diagram 7 for the analytics and evaluation section.
- Diagram 8 for explaining why the experimental layer is safe to compare against the baseline.
