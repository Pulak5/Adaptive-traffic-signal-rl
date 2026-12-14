"""Generate Genders & Razavi (2016) Table II Weibull/Burr non-Poisson arrivals."""

from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

try:
    import sumolib  # type: ignore[import-not-found]
except ImportError:
    sumo_home = os.environ.get("SUMO_HOME", "/usr/share/sumo")
    tools_dir = os.path.join(sumo_home, "tools")
    if tools_dir not in sys.path:
        sys.path.append(tools_dir)
    import sumolib  # type: ignore[import-not-found]


def _sample_inverse_weibull(
    rng: np.random.Generator, alpha: float = 0.65, beta: float = 5.8, max_headway: float = 90.0
) -> float:
    """Sample a headway from Inverse Weibull(alpha, beta) with tail cap."""
    u = float(rng.uniform(1e-6, 1.0 - 1e-6))
    val = beta * ((-np.log(u)) ** (-1.0 / alpha))
    return float(min(max_headway, max(1.0, val)))


def _sample_burr_xii(
    rng: np.random.Generator,
    alpha: float = 1.4,
    beta: float = 5.9,
    k: float = 1.0,
    max_headway: float = 60.0,
) -> float:
    """Sample a headway from Burr Type XII(alpha, beta, k)."""
    u = float(rng.uniform(1e-6, 1.0 - 1e-6))
    val = beta * (((1.0 - u) ** (-1.0 / k) - 1.0) ** (1.0 / alpha))
    return float(min(max_headway, max(0.8, val)))


def generate_weibull_burr_routes(
    net_path: Path = Path("nets/1x1/single.net.xml"),
    output_path: Path = Path("nets/1x1/weibull_burr.rou.xml"),
    horizon: float = 3600.0,
    seed: int = 42,
) -> Path:
    """Generate 3,600s non-Poisson Weibull/Burr vehicle arrivals for 1x1 B1."""
    if not net_path.exists():
        raise FileNotFoundError(f"Network file not found: {net_path}")

    net = sumolib.net.readNet(str(net_path))
    center = net.getNode("B1")
    rng = np.random.default_rng(seed)

    through_pairs: list[tuple[str, str]] = []
    turning_pairs: list[tuple[str, str]] = []

    for in_edge in center.getIncoming():
        if in_edge.isSpecial():
            continue
        for out_edge, conns in in_edge.getOutgoing().items():
            if out_edge.isSpecial():
                continue
            dirs = {c.getDirection() for c in conns}
            if "s" in dirs:
                through_pairs.append((in_edge.getID(), out_edge.getID()))
            elif dirs & {"l", "r", "L", "R"}:
                turning_pairs.append((in_edge.getID(), out_edge.getID()))

    vehicles: list[tuple[float, str, str, str]] = []
    veh_counter = 0

    # Through approaches: Burr Type XII (~350 veh/hr per approach)
    for from_e, to_e in through_pairs:
        t = float(rng.uniform(0.0, 5.0))
        while t < horizon:
            vehicles.append((t, f"burr_{veh_counter}", from_e, to_e))
            veh_counter += 1
            t += _sample_burr_xii(rng, alpha=1.4, beta=5.9)

    # Turning movements: Inverse Weibull (~120 veh/hr per movement)
    for from_e, to_e in turning_pairs:
        t = float(rng.uniform(0.0, 15.0))
        while t < horizon:
            vehicles.append((t, f"weib_{veh_counter}", from_e, to_e))
            veh_counter += 1
            t += _sample_inverse_weibull(rng, alpha=0.65, beta=5.8)

    vehicles.sort(key=lambda item: item[0])

    root = ET.Element(
        "routes",
        attrib={
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
            "xsi:noNamespaceSchemaLocation": "http://sumo.dlr.de/xsd/routes_file.xsd",
        },
    )

    for depart, vid, from_e, to_e in vehicles:
        veh_el = ET.SubElement(
            root,
            "vehicle",
            attrib={
                "id": vid,
                "depart": f"{depart:.2f}",
                "departLane": "best",
                "departSpeed": "max",
            },
        )
        ET.SubElement(veh_el, "route", attrib={"edges": f"{from_e} {to_e}"})

    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output_path, encoding="utf-8", xml_declaration=True)
    return output_path


if __name__ == "__main__":
    out = generate_weibull_burr_routes()
    print(f"Generated Weibull/Burr non-Poisson route file: {out}")
