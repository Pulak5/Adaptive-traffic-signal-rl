"""Generate 2x2 and 4x4 SUMO arterial grids, demand profiles, and .sumocfg files."""

from __future__ import annotations

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# Ensure SUMO_HOME/tools is importable if sumolib is not in site-packages
try:
    import sumolib  # type: ignore[import-not-found]
except ImportError:
    sumo_home = os.environ.get("SUMO_HOME", "/usr/share/sumo")
    tools_dir = os.path.join(sumo_home, "tools")
    if tools_dir not in sys.path:
        sys.path.append(tools_dir)
    import sumolib  # type: ignore[import-not-found]


def _run_netgenerate(grid_number: int, net_path: Path) -> None:
    """Invoke SUMO netgenerate to create a grid network."""
    net_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "netgenerate",
        "--grid",
        f"--grid.number={grid_number}",
        "--grid.length=250",
        "--grid.attach-length=250",
        "--default.lanenumber=2",
        "--tls.guess=true",
        "--tls.default-type=static",
        "-o",
        str(net_path),
    ]
    subprocess.run(cmd, check=True)


def _collect_cross_grid_pairs(net_path: Path) -> dict[str, list[tuple[str, str]]]:
    """Dynamically discover valid NS and EW cross-grid (from_edge, to_edge) pairs."""
    net = sumolib.net.readNet(str(net_path))
    edges = [e for e in net.getEdges() if not e.isSpecial()]
    src_edges = [e for e in edges if len(e.getIncoming()) == 0] or edges
    dst_edges = [e for e in edges if len(e.getOutgoing()) == 0] or edges

    xs = [n.getCoord()[0] for n in net.getNodes()]
    ys = [n.getCoord()[1] for n in net.getNodes()]
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    min_dist = 0.45 * max(span_x, span_y, 250.0)

    pairs: dict[str, list[tuple[str, str]]] = {"NS": [], "EW": []}

    for src in src_edges:
        sx, sy = src.getFromNode().getCoord()
        for dst in dst_edges:
            if src.getID() == dst.getID():
                continue
            dx, dy = dst.getToNode().getCoord()
            dist = ((dx - sx) ** 2 + (dy - sy) ** 2) ** 0.5
            if dist < min_dist:
                continue
            path, _ = net.getShortestPath(src, dst)
            if not path:
                continue
            axis = "NS" if abs(dy - sy) >= abs(dx - sx) else "EW"
            pairs[axis].append((src.getID(), dst.getID()))

    if not pairs["NS"] or not pairs["EW"]:
        raise RuntimeError(f"Failed to discover NS/EW OD pairs in {net_path}")

    # Cap to a clean representative subset if very large (e.g. 4x4)
    for axis in ("NS", "EW"):
        if len(pairs[axis]) > 24:
            step = max(1, len(pairs[axis]) // 24)
            pairs[axis] = pairs[axis][::step][:24]

    return pairs


def _write_route_file(
    output_path: Path,
    regimes: list[tuple[str, int, int, float, float]],
    od_pairs: dict[str, list[tuple[str, str]]],
) -> None:
    """Write a SUMO <routes> XML file with <flow> elements for each regime."""
    root = ET.Element(
        "routes",
        attrib={
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
            "xsi:noNamespaceSchemaLocation": "http://sumo.dlr.de/xsd/routes_file.xsd",
        },
    )

    for regime_name, begin, end, ns_vph, ew_vph in regimes:
        for axis, total_vph in (("NS", ns_vph), ("EW", ew_vph)):
            axis_pairs = od_pairs[axis]
            per_pair_vph = total_vph / len(axis_pairs)
            for idx, (from_edge, to_edge) in enumerate(axis_pairs):
                ET.SubElement(
                    root,
                    "flow",
                    attrib={
                        "id": f"{regime_name}_{axis.lower()}_{idx}",
                        "begin": str(begin),
                        "end": str(end),
                        "from": from_edge,
                        "to": to_edge,
                        "vehsPerHour": f"{per_pair_vph:.2f}",
                        "departLane": "best",
                        "departSpeed": "max",
                    },
                )

    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output_path, encoding="utf-8", xml_declaration=True)


def _write_sumocfg(cfg_path: Path, net_filename: str, route_filename: str) -> None:
    """Write a valid .sumocfg file with 1.0s step length and teleporting disabled."""
    root = ET.Element(
        "configuration",
        attrib={
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
            "xsi:noNamespaceSchemaLocation": "http://sumo.dlr.de/xsd/sumoConfiguration.xsd",
        },
    )
    inp = ET.SubElement(root, "input")
    ET.SubElement(inp, "net-file", attrib={"value": net_filename})
    ET.SubElement(inp, "route-files", attrib={"value": route_filename})

    time_el = ET.SubElement(root, "time")
    ET.SubElement(time_el, "begin", attrib={"value": "0"})
    ET.SubElement(time_el, "end", attrib={"value": "3600"})
    ET.SubElement(time_el, "step-length", attrib={"value": "1.0"})

    proc = ET.SubElement(root, "processing")
    ET.SubElement(proc, "time-to-teleport", attrib={"value": "-1"})

    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ")
    tree.write(cfg_path, encoding="utf-8", xml_declaration=True)


def generate_grid(grid_label: str, grid_number: int, scale_factor: float) -> None:
    """Generate network, uniform/rush-hour routes, and sumocfg for a grid."""
    base_dir = Path(f"nets/{grid_label}")
    net_name = f"grid_{grid_label}.net.xml"
    uniform_name = f"uniform_{grid_label}.rou.xml"
    rush_name = f"rush_hour_{grid_label}.rou.xml"
    cfg_name = f"grid_{grid_label}.sumocfg"

    net_path = base_dir / net_name
    print(f"[{grid_label}] Generating {grid_number}x{grid_number} network: {net_path}")
    _run_netgenerate(grid_number=grid_number, net_path=net_path)

    od_pairs = _collect_cross_grid_pairs(net_path)

    uniform_regimes = [
        ("uniform", 0, 3600, 900.0 * scale_factor, 900.0 * scale_factor),
    ]
    rush_regimes = [
        ("offpeak", 0, 900, 900.0 * scale_factor, 900.0 * scale_factor),
        ("morning_ns", 900, 2100, 2400.0 * scale_factor, 700.0 * scale_factor),
        ("evening_ew", 2100, 3600, 700.0 * scale_factor, 2400.0 * scale_factor),
    ]

    _write_route_file(base_dir / uniform_name, uniform_regimes, od_pairs)
    _write_route_file(base_dir / rush_name, rush_regimes, od_pairs)
    _write_sumocfg(base_dir / cfg_name, net_filename=net_name, route_filename=uniform_name)
    print(f"[{grid_label}] Generated {uniform_name}, {rush_name}, and {cfg_name}.")


def main() -> None:
    """Generate 2x2 and 4x4 SUMO networks, routes, and configurations."""
    generate_grid("2x2", grid_number=2, scale_factor=1.0)
    generate_grid("4x4", grid_number=4, scale_factor=2.0)


if __name__ == "__main__":
    main()
