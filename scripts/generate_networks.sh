#!/usr/bin/env bash
set -e

# Default SUMO_HOME to /usr/share/sumo if unset
SUMO_HOME="${SUMO_HOME:-/usr/share/sumo}"
export SUMO_HOME

mkdir -p nets/1x1

echo "[1/4] Generating 1x1 signalized intersection network (nets/1x1/single.net.xml)..."
netgenerate \
    --grid \
    --grid.number=3 \
    --grid.length=250 \
    --default.lanenumber=2 \
    --tls.guess=true \
    --tls.default-type=static \
    -o nets/1x1/single.net.xml

echo "[2/4] Generating uniform traffic demand (nets/1x1/uniform.rou.xml)..."
python "$SUMO_HOME/tools/randomTrips.py" \
    -n nets/1x1/single.net.xml \
    -r nets/1x1/uniform.rou.xml \
    -e 3600 \
    --period 1.5 \
    --fringe-factor 10 \
    --seed 42 \
    --validate

echo "[3/4] Generating bursty traffic demand (nets/1x1/bursty.rou.xml)..."
python "$SUMO_HOME/tools/randomTrips.py" \
    -n nets/1x1/single.net.xml \
    -r nets/1x1/bursty.rou.xml \
    -e 3600 \
    --binomial 4 \
    --period 1.2 \
    --fringe-factor 10 \
    --seed 42 \
    --validate

echo "[4/5] Generating tidal rush-hour traffic demand (nets/1x1/rush_hour.rou.xml)..."
python scripts/generate_rush_hour.py

echo "[5/5] Generating 2x2 and 4x4 multi-intersection networks and routes..."
python scripts/generate_multi_networks.py

echo "Done! Generated 1x1, 2x2, and 4x4 network and route files."
