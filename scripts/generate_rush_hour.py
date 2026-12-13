"""Generate a 3,600s tidal rush-hour route file for the 1x1 SUMO network."""

from __future__ import annotations

import os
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


def _classify_axis(dx: float, dy: float) -> str:
    """Classify an edge vector as 'NS' (North-South) or 'EW' (East-West)."""
    return "NS" if abs(dy) >= abs(dx) else "EW"


def _collect_directional_od_pairs(
    net_path: Path,
    center_node_id: str = "B1",
) -> dict[str, list[tuple[str, str]]]:
    """Inspect the SUMO network and return NS/EW (from_edge, to_edge) pairs via B1."""
    net = sumolib.net.readNet(str(net_path))
    if not net.hasNode(center_node_id):
        raise ValueError(f"Center junction '{center_node_id}' not found in {net_path}")

    center_node = net.getNode(center_node_id)
    cx, cy = center_node.getCoord()

    pairs: dict[str, list[tuple[str, str]]] = {"NS": [], "EW": []}

    for in_edge in center_node.getIncoming():
        if in_edge.isSpecial():
            continue
        fx, fy = in_edge.getFromNode().getCoord()
        axis = _classify_axis(fx - cx, fy - cy)

        for out_edge in in_edge.getOutgoing().keys():
            if out_edge.isSpecial():
                continue
            pairs[axis].append((in_edge.getID(), out_edge.getID()))

    if not pairs["NS"] or not pairs["EW"]:
        raise RuntimeError(
            f"Could not find both NS and EW OD pairs through '{center_node_id}': {pairs}"
        )
    return pairs


def generate_rush_hour_routes(
    net_path: Path = Path("nets/1x1/single.net.xml"),
    output_path: Path = Path("nets/1x1/rush_hour.rou.xml"),
    center_node_id: str = "B1",
) -> Path:
    """Generate a 3,600s tidal rush-hour route file with three traffic regimes.

    Regimes:
        - 0-900s (Off-Peak Balanced): ~700 veh/hr NS, ~700 veh/hr EW (~1,400 total)
        - 900-2100s (Morning Rush - NS Surge): ~2,700 veh/hr NS, ~700 veh/hr EW
        - 2100-3600s (Evening Rush - EW Surge): ~700 veh/hr NS, ~2,700 veh/hr EW

    Args:
        net_path: Path to the input SUMO ``.net.xml`` file.
        output_path: Path to write the generated ``.rou.xml`` file.
        center_node_id: ID of the central signalized junction.

    Returns:
        Path to the generated route file.
    """
    if not net_path.exists():
        raise FileNotFoundError(f"Network file not found: {net_path}")

    od_pairs = _collect_directional_od_pairs(net_path, center_node_id=center_node_id)

    regimes: list[tuple[str, int, int, float, float]] = [
        ("offpeak", 0, 900, 700.0, 700.0),
        ("morning_ns_surge", 900, 2100, 2700.0, 700.0),
        ("evening_ew_surge", 2100, 3600, 700.0, 2700.0),
    ]

    root = ET.Element(
        "routes",
        attrib={
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
            "xsi:noNamespaceSchemaLocation": "http://sumo.dlr.de/xsd/routes_file.xsd",
        },
    )

    for regime_name, begin, end, ns_vph, ew_vph in regimes:
        axis_rates = {"NS": ns_vph, "EW": ew_vph}
        for axis, total_vph in axis_rates.items():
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
    return output_path


if __name__ == "__main__":
    out = generate_rush_hour_routes()
    print(f"Generated rush-hour demand profile: {out}")
