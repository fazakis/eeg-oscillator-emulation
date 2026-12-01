#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
for artifact in synthetic-table schalk-table synthetic-nmse ridge-example slope-maps schalk-nmse schalk-traces; do
    python "scripts/$artifact.py"
done
(cd outputs && sha256sum --check ../tests/manuscript.sha256)
