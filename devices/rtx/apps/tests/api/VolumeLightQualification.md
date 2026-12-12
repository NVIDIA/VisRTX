# MDL volume-light qualification

Ordinary `TestMdlVolumeLight`, `TestMdlVolumeLightDomain` and
`TestMdlVolumeLightPaths` use the normal device. The procedure below also
checks the traversal comparison, one-connection budget and partial-snapshot
ownership. These require different **test libraries**, not ANARI parameters;
they are a developer qualification rather than default CTest cases.

Start from an ordinary Linux RTX build configured with `-DVISRTX_BUILD_TESTS=ON`
and `-DVISRTX_ENABLE_MDL_SUPPORT=ON`, with `VISRTX_TEST_VOLUME_LIGHT_MODE`
unset. Use a release configuration (for single-config generators, set
`CMAKE_BUILD_TYPE=Release`). The build must be exclusively yours for the
duration: the script reconfigures it in place. Do not install a qualification
variant, or run the normal suite against it. Use Bash, Python 3 and the same
available GPU for the whole run. For example, from the repository root:

```sh
build=$PWD/_out/_cmake
# Choose a new private output directory with an existing parent, outside code history.
logs=/path/to/private/results/volume-light-run-1
CMAKE_BUILD_PARALLEL_LEVEL=8 gpu-broker run --wait 120 --seconds 900 -- \
  bash devices/rtx/apps/tests/api/qualify-volume-light.sh "$build" Release "$logs"
```

Without `gpu-broker`, run the same Bash command on a reserved local GPU. The
script keeps the matching build-tree library first on `LD_LIBRARY_PATH`. It
exits nonzero on a failed build, image test or checker. The raw samples,
per-frame GPU durations, membership/partition results and printf traces are
local to the specified directory; do not commit them.

| CMake selection | Command(s) and gate |
| --- | --- |
| `-DVISRTX_TEST_VOLUME_LIGHT_MODE=reference` | `TestMdlVolumeLight --traversal-reference`: publish an empty emitter proposal while retaining the full traversal scene; require zero snapshot entries. Quality traversal only, 256 spp per frame. |
| `-DVISRTX_TEST_VOLUME_LIGHT_MODE=probes` | `TestMdlVolumeLightDomain --partial-snapshot`: publish at most the first eligible slot. Two distinct colored domains, one registered; both must contribute to quality and interactive. `TestMdlVolumeLight --connections` and `TestMdlVolumeSingleScatter --intervals` / `--sparse-intervals`: the interactive shader prints each logical connection for the bounded one-spp fixtures. Do not use this library for timing. |
| `-UVISRTX_TEST_VOLUME_LIGHT_MODE` (normal) | `TestMdlVolumeLight --matched-time`: full proposal, one registered source in the benchmark; quality 160 spp (surface) or 128 spp (phase), interactive 8 spp. |

The script rebuilds the normal library and tests on exit from the variant
runs, including on test failure. After a hard interruption, restore manually:

```sh
cmake -UVISRTX_TEST_VOLUME_LIGHT_MODE "$build"
cmake --build "$build" --config Release --target TestMdlVolumeLight TestMdlVolumeLightDomain TestMdlVolumeSingleScatter
```

To inspect or recheck a completed run without a GPU:

```sh
t=devices/rtx/apps/tests/api
python3 "$t/check-volume-light-budget.py" "$logs/connections.log" "$logs/intervals.log" "$logs/sparse-intervals.log"
python3 "$t/check-volume-light-cost.py" "$logs/reference.log" "$logs/direct.log"
```

The budget is per **pixel and clipped interval**, at both march rates (.03125
and 2): zero connections with all lights off; at most one logical lighting
connection otherwise, not one per march step or one per shadow traversable.
In these positive, homogeneous receiver fixtures, every non-empty combination
of physical light, volume emitter and ambient makes exactly one connection.
A point in vacuum or a purely absorbing medium need not make any. Every active
family must appear in the image. The two-slab probe also checks that
clipped-away intervals produce no connections. Its sparse variant checks
that no connection starts in vacuum and no pixel makes two connections to
the same interval. The partial-snapshot test checks world membership and
both color means in the binary itself.

For cost, the emitting box is small, bright and separated from the receiver.
Each binary verifies its mean against independent quadrature. After three
warm frames, the checker compares four timed frames and 16 paired groups of
independent pixel streams. For each receiver, the 95% paired difference
interval must lie inside ±max(.01, .05 × traversal mean); the traversal mean
must exceed .1. For quality, direct/traversal GPU time must be between 0.5
and 2, and direct GPU-ms per group × group variance must be lower. Interactive
has a mean gate only. These are fixture-specific tests, not a general speedup
or a finite-variance guarantee for self-lighting.
