# Memory path smoke evidence

This records synthetic tests of the modified production Ramulator bridge and
backend. No decoder kernels, full GPU application, physical calibration, or
production/SLURM jobs ran. The actual benchmark/tracer address manifest was not
available. See [the owner handoff](../../docs/Remote_Memory.md) for implementation,
configuration and remaining integration requirements.

- [remote-tests.log](remote-tests.log): ten passing test groups, including
  the generated HBM3 local/remote and VLPDDR configs at both HBM capacities.
- [existing-tests.log](existing-tests.log): eight passing existing regressions.
- [baseline-comparison.log](baseline-comparison.log): byte-identical original
  versus modified bridge Ramulator stats for the unchanged local workload.
- [measurements.csv](measurements.csv): 34 successful direct bridge measurements.
  These are small synthetic tests, not application throughput observations.
- [runs.json](runs.json): 65 positive/negative cases with exact command,
  Ramulator config, manifest, stdout/stderr and small path-stat output, plus
  hashes for the larger routing traces and local DRAM stats. Six additional
  generated-profile smoke executions are covered by the config-generation test.
- [provenance.json](provenance.json): parent/submodule base commit IDs, exact
  tested source hashes, tool versions, commands and initial test-harness failures.
- [syntax-check.log](syntax-check.log): production memory/GPU translation-unit
  syntax checks. These do not constitute a full linked GPU-runtime build.

Selected measured results:

| Test | Actual result |
|---|---|
| One 64 B remote read, 24 GB/s + 1000 ns RTT | 1002.8125 ns; expected 1002.6667 ns, observed on a 0.3125 ns tick |
| 8192 x 64 B, default remote link, six partitions | 22.9492 GB/s over 22,845.625 ns, including initial RTT and drain |
| Serialization-only streams, 16/24/32/48 GB/s | One and six producers have identical elapsed times; no result exceeds the configured rate |
| Deliberately stalled returns, global cap 12 | High-water 12, response stalls recorded, all 128 requests drain exactly once |
| Mixed weights/KV/activation/workspace, 256 requests | 64 remote and 192 local; only weight ranges remote |
| Q/K/V/O/gate/up/down ranges | Seven distinct names and identical per-tensor addresses in local and remote modes |
| HBM3 / VLPDDR geometry | 24 or 16 GiB at 819.2 GB/s / 76 GiB at 1297.016 GB/s |

The original local comparison uses the executable built before editing from
submodule `4b5f9bc9c8c5b4e46f11afc8709d8c6cc2de7199`. The new implementation is
an uncommitted working-tree patch at the time of this snapshot; the source
hashes identify it. Parent base is `1953eed7237c3d4b42c8497a34465024c39415cb`.

Full raw per-case artifacts were retained locally in
`/tmp/memory-agent-validation`; they are temporary and are not all copied into
this repository. Recreate them with the commands in the handoff. The fixture
and seven-matrix addresses are synthetic test inputs, not a claimed mapping of
an actual Qwen allocation or trace.

Initial harness failures were fixed before the recorded passing run: whitespace
and an exported-name mismatch in reading existing Ramulator stats, and a test
that incorrectly assumed partition arbitration preserved input tensor order.
The latter now compares exact addresses by tensor name. These were validation
harness errors, not fabricated or omitted passing results.
