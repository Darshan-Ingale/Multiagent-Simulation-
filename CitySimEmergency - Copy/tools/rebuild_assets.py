from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET


PASSENGER_TYPE_ID = "passenger"
PASSENGER_VTYPE_ATTRIBUTES = {
    "id": PASSENGER_TYPE_ID,
    "vClass": "passenger",
    "guiShape": "passenger",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild SUMO assets from the Pune OSM extract.")
    parser.add_argument("--osm", default="Pune1.osm", help="Source OSM file.")
    parser.add_argument("--net", default="city.net.xml", help="Output SUMO network file.")
    parser.add_argument("--polygons", default="osm.poly.xml", help="Output polygons file.")
    parser.add_argument("--trips", default="trips.trips.xml", help="Output trips file.")
    parser.add_argument("--routes", default="routes.rou.xml", help="Output routes file.")
    parser.add_argument("--end", type=int, default=1800, help="Simulation horizon used to seed traffic demand.")
    parser.add_argument("--period", type=float, default=2.0, help="Seconds between generated trips.")
    return parser.parse_args()


def locate_sumo_home() -> Path:
    env_home = shutil.which("sumo")
    if env_home:
        return Path(env_home).resolve().parent.parent
    env_home = shutil.which("sumo.exe")
    if env_home:
        return Path(env_home).resolve().parent.parent
    configured = Path(sys.prefix)
    raise RuntimeError("SUMO was not found on PATH. Install SUMO or add sumo.exe to PATH.")


def run_command(command: list[str]) -> None:
    print("Running:", " ".join(command))
    subprocess.run(command, check=True)


def ensure_passenger_route_types(xml_path: Path, element_names: tuple[str, ...]) -> None:
    tree = ET.parse(xml_path)
    root = tree.getroot()

    for child in list(root):
        if child.tag == "vType" and child.get("id") == "civilian":
            root.remove(child)

    passenger_type = next(
        (child for child in root if child.tag == "vType" and child.get("id") == PASSENGER_TYPE_ID),
        None,
    )
    if passenger_type is None:
        root.insert(0, ET.Element("vType", PASSENGER_VTYPE_ATTRIBUTES))
    else:
        passenger_type.set("vClass", PASSENGER_VTYPE_ATTRIBUTES["vClass"])
        passenger_type.set("guiShape", PASSENGER_VTYPE_ATTRIBUTES["guiShape"])

    for element in root:
        if element.tag in element_names and not element.get("type"):
            element.set("type", PASSENGER_TYPE_ID)

    ET.indent(tree, space="    ")
    tree.write(xml_path, encoding="UTF-8", xml_declaration=True)


def main() -> int:
    args = parse_args()
    root_dir = Path(__file__).resolve().parent.parent
    sumo_home = locate_sumo_home()
    tools_dir = sumo_home / "tools"
    typemap_dir = sumo_home / "data" / "typemap"

    osm_path = (root_dir / args.osm).resolve()
    net_path = (root_dir / args.net).resolve()
    polygon_path = (root_dir / args.polygons).resolve()
    trips_path = (root_dir / args.trips).resolve()
    routes_path = (root_dir / args.routes).resolve()

    run_command(
        [
            str((sumo_home / "bin" / "netconvert.exe").resolve()),
            "--osm-files",
            str(osm_path),
            "--output-file",
            str(net_path),
            "--geometry.remove",
            "--roundabouts.guess",
            "--ramps.guess",
            "--junctions.join",
            "--tls.guess-signals",
            "--tls.discard-simple",
            "--output.original-names",
        ]
    )

    polyconvert = (sumo_home / "bin" / "polyconvert.exe").resolve()
    polygon_typemap = (typemap_dir / "osmPolyconvert.typ.xml").resolve()
    if polyconvert.exists() and polygon_typemap.exists():
        run_command(
            [
                str(polyconvert),
                "--net-file",
                str(net_path),
                "--osm-files",
                str(osm_path),
                "--type-file",
                str(polygon_typemap),
                "--output-file",
                str(polygon_path),
            ]
        )
    else:
        print("Skipping polygon generation because polyconvert or the polygon typemap is missing.")

    run_command(
        [
            sys.executable,
            str((tools_dir / "randomTrips.py").resolve()),
            "-n",
            str(net_path),
            "-o",
            str(trips_path),
            "-e",
            str(args.end),
            "-p",
            str(args.period),
            "--vehicle-class",
            "passenger",
            "--validate",
            "--fringe-factor",
            "3",
        ]
    )
    ensure_passenger_route_types(trips_path, ("trip",))

    run_command(
        [
            str((sumo_home / "bin" / "duarouter.exe").resolve()),
            "--net-file",
            str(net_path),
            "--route-files",
            str(trips_path),
            "--output-file",
            str(routes_path),
            "--ignore-errors",
            "--repair",
        ]
    )
    ensure_passenger_route_types(routes_path, ("vehicle",))

    print("Rebuilt SUMO assets from", osm_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
