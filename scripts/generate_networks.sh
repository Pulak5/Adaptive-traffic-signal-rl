#!/usr/bin/env bash
set -e

# Default SUMO_HOME to /usr/share/sumo if unset
SUMO_HOME="${SUMO_HOME:-/usr/share/sumo}"
export SUMO_HOME

mkdir -p nets/1x1

echo "[1/3] Generating 1x1 signalized intersection network (nets/1x1/single.net.xml)..."
netgenerate \
    --grid \
    --grid.number=3 \
    --grid.length=250 \
    --default.lanenumber=2 \
    --tls.guess=true \
    --tls.default-type=static \
    -o nets/1x1/single.net.xml

echo "[2/3] Generating uniform traffic demand (nets/1x1/uniform.rou.xml)..."
python "$SUMO_HOME/tools/randomTrips.py" \
    -n nets/1x1/single.net.xml \
    -r nets/1x1/uniform.rou.xml \
    -e 3600 \
    --period 1.5 \
    --fringe-factor 10 \
    --seed 42 \
    --validate

echo "[3/3] Generating bursty traffic demand (nets/1x1/bursty.rou.xml)..."
python "$SUMO_HOME/tools/randomTrips.py" \
    -n nets/1x1/single.net.xml \
    -r nets/1x1/bursty.rou.xml \
    -e 3600 \
    --binomial 4 \
    --period 1.2 \
    --fringe-factor 10 \
    --seed 42 \
    --validate

echo "Done! Generated network and route files in nets/1x1/."
