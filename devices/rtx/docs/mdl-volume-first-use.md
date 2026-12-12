# Measuring first use of an MDL volume

`BenchmarkMdlVolumeFirstUse` uses the ANARI commit/flush path. It is a developer
benchmark built with the MDL-enabled API tests, not a CTest timing gate. Run
**each case in a fresh process**. `single` prepares one volume. `same` and
`distinct` each prepare eight separate material/volume pairs with disjoint
extents. The former uses one source; the latter changes constants in the
expression body so there are eight compiled implementations. The executable
checks the live implementation count, volume validity and frame sample progress,
and fails on device errors.

| Interval (wall time) | What it includes |
| --- | --- |
| `cold_materials` | Create and commit materials; flush. Includes source loading and the ordinary surface targets, **not** volume preparation. |
| `cold_volumes` | Create and commit the volumes; flush. Includes first-use material preparation, binding and uploads. No render. |
| `first_frame` | First 1×1 Quality render and wait: BVH, OptiX modules, pipeline/SBT, GPU launch. **Not** an isolated JIT timer. |
| `reuse_frame` | Render and wait again without changing the scene. |
| `warm_materials`, `warm_volumes` | Repeat the first two intervals with new objects and the same sources, keeping the original bindings alive. |

Device/context initialization, camera/frame setup and world attachment are not
part of the reported intervals. The times do not sum to process startup time.

## Run

For a Release multi-config build, set `build` to the actual build directory:

```sh
cmake --build "$build" --config Release --target BenchmarkMdlVolumeFirstUse
bin="$(realpath "$build/Release")" # single-config: use the binary directory
export LD_LIBRARY_PATH="$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ldd "$bin/BenchmarkMdlVolumeFirstUse" | grep visrtx # verify build, not install
```

Run on one GPU, with other load held constant. The example uses `gpu-broker` on
a broker-managed host. The first repetition primes the normal disk caches;
compare subsequent independent process runs and reverse the thread order every
other repetition. Keep cache policy identical at 1 and 8 threads. To look at a
**cache-disabled** first frame separately, set `OPTIX_CACHE_MAXSIZE=0` and
`CUDA_CACHE_DISABLE=1` in that run. It can be much slower; do not compare it
against a disk-warm baseline.

```sh
gpu-broker run --seconds 900 -- bash -eu -c '
  for rep in 0 1 2 3; do
    threads="1 8"; if ((rep % 2)); then threads="8 1"; fi
    for mode in single same distinct; do
      for t in $threads; do
        echo "rep=$rep mode=$mode threads=$t"
        VISRTX_MDL_COMPILE_THREADS=$t "$1/BenchmarkMdlVolumeFirstUse" "$mode"
      done
    done
  done' _ "$bin"
```

To count actual SDK target requests (not just registry slots), do a **separate,
untimed** GDB run on an unstripped build. Save the following as `entries.gdb`:

```gdb
set pagination off
set print thread-events off
set disable-randomization off
set breakpoint pending on
break visrtx::libmdl::Core::compileTarget
commands
  silent
  printf "target_entry thread=%d\n", $_thread
  continue
end
run
quit $_exitcode
```

```sh
gpu-broker run -- env VISRTX_MDL_COMPILE_THREADS=8 gdb -nx -batch \
  -x entries.gdb --args "$bin/BenchmarkMdlVolumeFirstUse" distinct
```

Count entries between `begin` markers; repeat for `same` and at one worker.
These fixtures need no directional retry. On the serial volume path, only one
thread enters this synchronous, non-recursive function during `cold_volumes`:
peak volume target concurrency is one. A count of distinct caller threads is
**not** a measure of peak concurrency on a parallel path. In particular, don't
count the earlier surface compiles (concurrent same-source requests can race
before publication even though they share a final slot).

## Scheduling decision

Keep first-volume preparation lazy and synchronous. Multiple distinct cold
volumes incur a measurable serial cost; instances sharing a source pay for one
volume target, not one each. Unlike [surface prefetch](adr/0009-coordinator-thread-and-worker-pool-for-mdl-loading.md),
`MDLVolume::finalize` calls `MDL::prepareVolume` and needs its result before
publishing validity and GPU data. There isn't a batch of pending volume requests
at that point. Moving just `compileVolume` to a worker and waiting would still
serialize first use; waiting on the coordinator can also deadlock a worker
that needs it for texture resolution.

Revisit scheduling if representative scenes warrant a **split-phase** request
and collection path. Compare end-to-end with the same scenes and caches at one
worker; verify actual overlapping *volume* targets, not parallel surface
compilation or faster OptiX module builds. Preserve per-source defaults, one
publication per implementation, the single-worker escape hatch and ADR 0009's
SDK transaction, resolver and lifetime rules. Surface-only use should still
compile no volume target.
