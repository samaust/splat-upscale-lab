#!/usr/bin/env bash
# Does a body from SeedVR2 with a head from three photos also win on real people?  experiments/real_scans.sh
# Four scans of real people (data/scans) instead of the characters of the scoreboard, with twice as large pictures:
# the start is fitted to 120 photos of 512 pixels, and everything is measured at 2048.
# Needs tools/setup.sh, the setups of anchorsplat and video_upscale, and a GPU with 48 GB.
# RUNS="1 2" repeats everything, SIZE=1024 is as in the scoreboard. The other settings are in experiments/scoreboard.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ $# -gt 0 ] || set -- HSR0015-Body-054 HSR0040-Body-004 HSR0042-Body-003 HSR0102-Body-034
export SIZE="${SIZE:-2048}" RUNS="${RUNS:-1}"
export RESULTS="${RESULTS:-outputs/real_scans-$SIZE}"
export ONLY="${ONLY:-low anchorsplat seedvr2 photos3 photos3_body seedvr2_photos3}"
export PARTS="${PARTS:-prepare start splat photo combined score}"
exec experiments/scoreboard.sh "$@"
