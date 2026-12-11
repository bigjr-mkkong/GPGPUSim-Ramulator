# Remote-weight memory path: implementation and owner handoff

The shared `Ramulator` bridge now supports a direct remote-read path selected by
an address manifest. With `remote_enable = on`, data ranges marked `weight` use
one global payload link; KV, activations and workspace stay on the existing
local DRAM path. With the option absent or `off`, all requests remain local.
This is a memory-subsystem implementation and synthetic validation, not a
Qwen decoder or full-model throughput result.

## Request path and insertion point

1. `src/gpgpu-sim/l2cache.cc`, `memory_sub_partition::cache_cycle()` performs
   the configured L2 lookup. Hits reply normally; misses/bypass traffic enter
   `m_L2_dram_queue` through `L2interface::push()` in `l2cache.h`.
2. `memory_partition_unit::dram_cycle()` arbitrates subpartitions, borrows their
   existing credits, and applies `m_dram_latency_queue`. The generated configs
   retain `-dram_latency 100` **core cycles** (about 142.857 ns at 700 MHz).
   This shared frontend delay precedes both local and remote service.
3. `Ramulator::FromGpusimDram_push()` is the insertion point. It classifies the
   original `mem_fetch` address and payload size. Remote requests enter the
   global service queue and never call `GPUwrapper::send()`; local requests
   retain their existing queue, callback and controller mapping.
4. `gpgpu_sim::cycle()` calls the shared `Ramulator::tick()` once per DRAM tick,
   before cycling the individual memory partitions. `advance_time()` moves a
   completion to a bounded `to_gpgpusim` queue. The existing partition code
   returns it to the original subpartition and returns arbitration credits.

Only the Ramulator bridge and its manifest parser change memory behavior.
GPU instruction execution, cache lookup, partition striping and the local
DRAM controller are unchanged. `busy()` now includes requests waiting in the
bridge and remote responses, preventing shutdown before they drain.

The fork has a conventional line cache, not a sector-cache implementation.
An L2 miss sets `mem_fetch::get_data_size()` to 128 bytes while retaining the
original byte address (`baseline_cache::send_read_request()` in `gpu-cache.cc`).
For routing, a full-line transfer is therefore aligned down to the line base;
the original address and `mem_fetch` are not modified. Smaller, naturally
aligned power-of-two transfers (including 32/64-byte bypass or split requests)
charge their actual payload size. Each incoming piece consumes one credit;
the bridge does not synthesize extra sector requests. Zero, non-power-of-two,
oversized or unaligned partial transfers fail when manifest routing is active.
The original local backend still services a configured cache line even for a
smaller incoming payload; this existing approximation is not changed.

## Address contract

`memory_manifest` is a CSV path, relative to the simulator's working directory
unless absolute. Its exact header and one example row are:

```csv
name,base,size_bytes,kind
q_proj,0x100000000,52428800,weight
```

The parser (`src/ramulator/MemoryManifest.cc`) requires:

- Exactly four unquoted fields; LF and CRLF are accepted. No comments or blank
  rows. Names are unique and use letters, digits, `_`, `-`, `.`, or `/`.
- A lowercase `0x` prefix on hexadecimal addresses; unsigned decimal byte sizes.
  Zero lengths, integer overflow, overlaps and duplicate names fail at startup.
  Addresses must fit the legacy backend's signed `long` (below 2^63 on this
  64-bit Linux host).
- Kinds `weight`, `kv`, `activation`, or `workspace`. Allocation bases and sizes
  must align to the configured line size; pad small allocations explicitly.
  Adjacent ranges are allowed. A transfer must fit wholly inside one range.
- Every **data** request reaching the bridge must be covered. Unknown addresses
  fail with their transfer base and size rather than silently becoming local.
  Instruction requests (`INST_ACC_R`) are explicitly local and outside the
  tensor manifest; their routing trace has empty name/kind fields.

Use the same manifest bytes and tensor layout for all three configurations.
Every `weight` row becomes remote in `hbm3_remote`; emit the seven matrix ranges
separately so their counters can be reconciled. No random routing, request
fractions, address-offset guessing or host-to-device address translation is used.
Remote writes, writebacks and atomics fail when they reach the bridge. Benchmark
weights must remain read-only, including while resident in caches.

**Kernel-owner action still required:** emit the manifest from actual allocations
or the tracer in the simulator address space. `--routing-trace` records each
accepted request's UID, partition, original address, normalized transfer base,
payload size, matched name/kind, route and acceptance time. Compare these against
the benchmark/tracer before production. Membership checks cannot detect a
semantically wrong manifest whose addresses happen to cover the wrong tensors.
If tracing rewrites addresses, agree and test an explicit mapping at that
interface before running; no such mapping is implemented here. The small
`tests/fixtures/remote-addresses.csv` file is **test data, not a decoder manifest**.

## Link timing and credits

These Ramulator config keys select the path; they are assumptions, not measured
PCIe or host-memory characteristics:

```ini
remote_enable = on
memory_manifest = addresses.csv
remote_bandwidth_gbs = 24
remote_rtt_ns = 1000
remote_outstanding_limit = 1024
memory_path_stats = memory-path.stats
# Optional accepted-request trace; potentially large in production:
memory_routing_trace = memory-routing.csv
```

Bandwidth is decimal GB/s, numerically equal to bytes/ns. For an accepted
request at time `a` with payload `b`, the single shared link uses:

```text
start = max(a, previous_link_free)
link_free = start + b / bandwidth
ready = link_free + RTT
```

Long-double nanosecond accounting retains fractional service time between
requests. Ready events are observed at the next DRAM tick; serialization is not
rounded up separately for every request. Time is the wrapper's lifetime tick
count times its checked `tCK`, independent of core-cycle counter resets between
kernels. The RTT excludes the shared frontend delay, cache lookup and downstream
return stalls. Multiple requests overlap their RTTs, but cannot replicate link
bandwidth across partitions or physical memory channels.

The outstanding cap includes serialized requests, RTT wait and ready responses
blocked before entry to `to_gpgpusim`. A full cap makes `FromGpusimDram_push()`
return false and leaves the request in the caller's queue for retry. Acceptance
is counted only once. The credit is released on transfer into the finite bridge
response queue; that queue and the downstream L2 queues enforce further
backpressure. At most `cap + sum(return_queue_capacity)` remote requests can
occupy those stages together. A stalled consumer cannot create an unbounded
remote completion buffer. Existing partition iteration order determines admission
order; there is no new fairness or link arbitration policy.

At 24 GB/s and 1000 ns, bandwidth-delay product is 24,000 bytes: 375 transactions
of 64 bytes or 187.5 transactions of 128 bytes. The cap also covers transfer and
return-buffer wait, so these are illustrative concurrency scales, not exact
saturation guarantees.

## Memory configurations and launch

From the parent project root, generate configs with an **actual** benchmark
manifest (use the fixture only for bridge smoke tests):

```sh
python3 third_party/GPGPUSIM/scripts/generate_memory_configs.py \
  --manifest /absolute/path/to/benchmark-addresses.csv \
  --output /tmp/qwen-memory-24g --hbm-gib 24 --routing-trace
```

The output directory must not exist. It contains `hbm3_local`, `hbm3_remote`,
and `vlpddr_local`, each with `gpgpusim.config`, `ramulator.cfg`, an identical
copy of `addresses.csv`, and the existing interconnect/power assets.
`generation.json` records the input manifest hash and assumptions; `profiles.csv`
records geometry and bandwidth. To create the secondary capacity case, use a
different output directory with `--hbm-gib 16`. Sensitivity flags are
`--remote-bandwidth-gbs 16|32|48`, `--remote-rtt-ns 500|2000`, and
`--remote-outstanding-limit 128|512|2048` (the vertical bars mean alternatives,
not literal shell arguments).

| Profile | Capacity | Physical channels | Data rate | DRAM tick clock | Peak GB/s |
|---|---:|---|---:|---:|---:|
| HBM3 primary | 24 GiB | 32 x32 slices | 6400 MT/s | 3200 MHz | 819.2 |
| HBM3 secondary | 16 GiB | 32 x32 slices | 6400 MT/s | 3200 MHz | 819.2 |
| VLPDDR | 76 GiB | 76 x16 channels, 19 x64 blades | 8533 MT/s | 4266.5 MHz | 1297.016 |

This prompt specifies **HBM3**, so these configs use the existing 6400 MT/s HBM3
reference, not the earlier 9600 MT/s HBM3E study. Both HBM capacities keep all
32 slices, with 768/512 MiB per slice respectively. Address decoding remains
whole-line striping with modulo/division for physical channels and rows.
The GPU has six logical memory partitions, 12 L2 slices, 768 KiB L2, 16 shader
clusters, and 700 MHz core/interconnect/L2 clocks in every mode.

The generated configs use 512 scheduler entries per logical partition in every
mode, retaining 116 response entries. The old 16-entry scheduler would restrict
six partitions to 96 scheduled requests, obscuring the larger requested link
caps. This is an explicit memory-buffer study assumption; it does not establish
hardware queue area or cost. Original checked-in configs are not overwritten.
All other compute/cache settings are identical; memory clock and bus width
differ as shown above. L2 cacheability is retained for remote weights: cache
hits avoid the link and returning remote lines may fill L2. This models a
cacheable direct-host-read abstraction, not HBM spill, DMA migration, or a
measured UVA cache/coherence policy. CPU memory contention, page faults, TLB
timing, packet headers, separate PCIe request/completion directions and CPU/GPU
coherence are not modeled.

**Timing qualification:** existing profiles share CL=20 ns, RCD=18 ns, RP=18 ns,
RAS=42 ns, RC=61 ns and other explicit assumptions, using the LPDDR4 bank state
machine and BL16. Their code is regression-tested; their timing is **not vendor
calibrated**. HBM pseudochannel command timing and LPDDR CK/WCK synchronization
remain absent. No physical specifications or calibration measurements were
invented for this task. Device capacity affects geometry and statistics; the
legacy CUDA runtime still reports a hard-coded 1 GiB and does not enforce the
intended allocation capacity. Placement counts must therefore be analytical.

For an already compatible, built GPGPU-Sim runtime, run the identical benchmark
executable from each generated configuration directory. The memory options
require no code edits or new GPU command-line flags. The fork's native build
automatically includes new `src/ramulator/*.cc` files.

**Full-runtime build blocker in this checkout:** `nvcc` is unavailable;
`setup_environment` hardcodes `/safari/dromedary/root/cuda` and accepts CUDA
2.3–4.2 only. There is no supplied decoder/tracer executable or manifest.
Thus sourcing that script and running `make` does not establish a usable BF16
decoder environment here. The kernel/SLURM owner must supply a compatible
frontend/toolchain (and consistently disclose any FP16 fallback), then build
the fork and run the same executable/config layout. No production jobs were
submitted and no decoder run is claimed.

## Counters and reconciliation

`memory-path.stats` is rewritten with cumulative wrapper-lifetime counters on
each `finish()`; use differences of snapshots for individual kernels if needed.
`memory_path.*` counters include:

- `local/remote_accepted_requests`, `local/remote_completed_requests`, and the
  corresponding byte counts. Acceptance means entry to the bridge. Completion
  means transfer to its bounded response queue. Local writes retain the fork's
  posted acknowledgement behavior; their completion counter is **not** physical
  write completion. The backend still drains queued writes.
- `local/remote_outstanding`, `local/remote_high_water`, `remote_service_queue`
  (serialization plus RTT), `remote_ready_queue`, and `bridge_response_queue`.
- `remote_credit_stall_attempts` and `local_backend_stall_attempts` count rejected
  attempts, including retries; they are not request totals or global cycles.
  `remote_response_stall_partition_ticks` counts blocked ready heads per
  partition per DRAM tick, and can exceed the global tick count.
- `remote_link_busy_ns` is observed serialization time through the current
  simulation time; `remote_link_free_ns` can be in the future while work is
  queued. `remote_latency_sum/mean/max_ns` spans acceptance through response-queue
  entry, including link queueing and return backpressure but excluding admission
  retries. `local/remote_achieved_gbs` is completed payload bytes divided by the
  entire elapsed wrapper time, including idle and drain time.
- `dram_cycles` and `time_ns` identify the time domain. Do not compare raw cycle
  counts between HBM3 and VLPDDR.

Each `memory_range.NAME` line contains four decimal fields in order:
`local_requests local_bytes remote_requests remote_bytes`. Sum these to
reconcile data traffic with the manifest; instruction traffic is local but
outside these per-tensor totals. Byte totals count actual payloads, not unique
tensor bytes. Cache hits, merges and repeated misses affect traffic volume.
`ramulator.stats` remains the **local DRAM only** statistics stream and overlaps
these local counters; do not add them together. It charges the configured line
size per local request. Remote-only tests require its request and payload
counters to remain zero.

## Reproduce validation and next owner steps

From the parent project root (C++11 and Python 3; no CUDA needed):

```sh
make -C third_party/GPGPUSIM/tests -j4 BUILD=/tmp/memory-tests
python3 third_party/GPGPUSIM/tests/test_remote_memory.py \
  --build /tmp/memory-tests --results /tmp/memory-smoke -v
python3 -m unittest discover -s tests -v
```

Use a fresh `--results` directory. It retains exact generated configs, commands,
accepted-address traces, stats and stdout/stderr for each case. Tests use real
`mem_fetch` objects and the production bridge/backend, without executing GPU
kernels or L2 lookups. Coverage includes disabled-mode equality, same addresses
in both modes, mixed local reads/writebacks and remote reads, 32/64/128-byte
requests, repeated addresses, line expansion, global cap/bandwidth across six
partitions, fractional service, slow consumers, drain, malformed manifests,
unsupported writes, and both capacity profiles. The generated launch configs
are also exercised directly by the bridge test.

The saved [smoke evidence](../tests/remote_memory_evidence/README.md) records
actual results, source hashes, base commit IDs, commands and initial harness
failures. It includes a before/after comparison against the unmodified bridge.

Kernel owner: provide and verify the real allocation/trace manifest, include all
data traffic (including temporary allocations), and keep the seven matrix
layouts identical across modes. Verify that the executable can use this legacy
frontend before submitting long work. SLURM owner: run the three modes, preserve
configs/manifests/commits and reconcile per-range traffic, then report block
latency in time units. No `T_HL`, `T_HR` or `T_V` has been measured here.

The shared placement arithmetic remains 38 local + 10 remote layers for 24 GiB,
23 + 25 for 16 GiB: each local layer is 525 MiB; fixed reservations are 768 MiB
KV + 2970 MiB embedding/LM-head matrices + 512 MiB workspace = 4250 MiB.
Recompute for actual allocations. Reconstruct only the transformer stack as
`38*T_HL + 10*T_HR`, `23*T_HL + 25*T_HR`, or `48*T_V`; `B/T_stack` is an estimate
of stack-only tokens/s. Embedding, LM head, sampling and other omitted work
prevent a full end-to-end throughput claim.

An optional optimistic DMA control must reserve staging space separately.
One extra 525 MiB layer buffer reduces local layer counts to 37/22 (11/26
remote); two extra buffers reduce them to 36/21 (12/27 remote). With `N_remote`
from that recalculated placement, an ideal-overlap stack lower bound is
`max(48*T_HL, N_remote*525*2^20/link_bytes_per_second)`, assuming local execution
costs stay unchanged and ignoring HBM staging writes, start/end effects and
copy/compute contention. This is only an analytical bound; the implemented
remote path is direct reads, and no DMA or area/cost result is claimed.
