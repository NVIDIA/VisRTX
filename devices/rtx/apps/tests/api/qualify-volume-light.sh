#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Run on one reserved GPU. See VolumeLightQualification.md.
set -eu
if [[ $# != 3 ]]; then
  echo "usage: bash $0 CONFIGURED_BUILD_DIR CONFIG NEW_LOG_DIR" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
build=$(cd "$1" && pwd)
config=$2
cache=$build/CMakeCache.txt
[[ -f $cache ]] || { echo "Missing $cache" >&2; exit 2; }
if grep -q '^VISRTX_TEST_VOLUME_LIGHT_MODE:' "$cache"; then
  echo 'Start with an ordinary build: unset VISRTX_TEST_VOLUME_LIGHT_MODE.' >&2
  exit 2
fi
bin=$build
if grep -q '^CMAKE_CONFIGURATION_TYPES:' "$cache"; then
  bin=$build/$config
fi
export LD_LIBRARY_PATH="$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir "$3"  # Never overwrite another run's measurements.
cd "$3"

build_tests() {
  cmake --build "$build" --config "$config" --target "$@"
}
restore() {
  cmake -UVISRTX_TEST_VOLUME_LIGHT_MODE "$build" &&
    build_tests TestMdlVolumeLight TestMdlVolumeLightDomain TestMdlVolumeSingleScatter
}
measure() {
  local log=$1 exe=$2
  shift 2
  echo "Running $exe $* (output: $PWD/$log)"
  "$bin/$exe" "$@" > "$log" 2>&1
}

# The sample-count arguments do not switch estimators. Rebuild the library
# and matching binaries; restore the original mode even after a failed gate.
(
  trap 'rc=$?; restore || exit 1; exit "$rc"' EXIT
  cmake -DVISRTX_TEST_VOLUME_LIGHT_MODE:STRING=reference "$build"
  build_tests TestMdlVolumeLight
  measure reference.log TestMdlVolumeLight --traversal-reference

  cmake -DVISRTX_TEST_VOLUME_LIGHT_MODE:STRING=probes "$build"
  build_tests TestMdlVolumeLight TestMdlVolumeLightDomain TestMdlVolumeSingleScatter
  measure partial.log TestMdlVolumeLightDomain --partial-snapshot
  measure connections.log TestMdlVolumeLight --connections
  measure intervals.log TestMdlVolumeSingleScatter --intervals
  measure sparse-intervals.log TestMdlVolumeSingleScatter --sparse-intervals
  python3 "$here/check-volume-light-budget.py" connections.log intervals.log sparse-intervals.log
)
measure direct.log TestMdlVolumeLight --matched-time
python3 "$here/check-volume-light-cost.py" reference.log direct.log
