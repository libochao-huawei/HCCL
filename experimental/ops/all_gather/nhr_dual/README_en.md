# AllGather NHR_DUAL

[简体中文](./README.md) | English

## Motivation and design

NHR_DUAL targets AllGather across multiple racks in an Ascend 950DT superpod.
It overlaps communication between servers within a rack with communication across racks to improve
multi-rack AllGather bandwidth.

It splits each rank's data into two halves. The first phase runs intra-rack NHR on one half and
inter-rack NHR on the other; the second phase exchanges the communication dimensions.

Both paths preserve weighted dual-die channels: a 6:2 port ratio produces a 3:1 data split.

Tentatively named `NHR_DUAL`, the algorithm targets large-message bandwidth in superpods with a two-level topology.

The full communicator runs MeshConcur after the two NHR phases. A communicator with one rank per
server runs only NHR_DUAL.

## Usage

Prepare dependencies as described in the [build guide](../../../../docs/en/build/build.md), then run
from the repository root:

```bash
bash build.sh --full --experimental
```

Select AICPU expansion mode and enable the runtime switch before creating
the communicator. Use the same configuration on every rank:

```bash
export HCCL_OP_EXPANSION_MODE=AICPU_TS
unset HCCL_ALGO
export HCCL_EXPERIMENTAL_NHR_DUAL=true
```

Once enabled, NHR_DUAL takes priority when the topology requirements are met and each NPU's full AllGather
output size divided by the number of participating servers is greater than 8MiB.
With eight ranks per server, this is equivalent to an input size greater than 1MiB per rank;
with one rank per server, it is equivalent to an input size greater than 8MiB per rank.

While initializing the communicator's cost model, NHR_DUAL probes the channels selected by the native algorithms.
Unsupported protocols, dual-die configurations, or channel layouts exclude NHR_DUAL from selection, leaving
native algorithms as candidates. This requires all ranks to have consistent eligibility conditions.
The probe does not allocate communication resources, and its result is cached with the cost model.
Failures during actual resource allocation or communication execution are outside this fallback mechanism.

## Topology requirements

- All ranks must belong to one superpod, with RankGraph metadata confirming that the superpod covers all ranks.
- Only UB communication is supported: inter-server NHR uses UB_CTP; MeshConcur uses UB_CTP or UB_MEM.
- Each logical rack contains eight servers; 2–16 racks are supported.
- Sequence mode uses the same number of ranks per server, greater than one. Sole mode uses one rank per server.
- Ranks are contiguous and ordered by rack, server, and local rank.
  Each cross-server subcommunicator contains one rank per server.
- The algorithm uses the AICPU engine and dual-die channels.

## Validation and status

The native baseline is selected explicitly through `HCCL_ALGO`. Full-communicator tests use MeshConcur+NHR:

```bash
export HCCL_OP_EXPANSION_MODE=AICPU_TS
export HCCL_EXPERIMENTAL_NHR_DUAL=false
export HCCL_ALGO="allgather:sequence{meshconcur,nhr}"
```

For same-device communication (one rank per server), set `HCCL_ALGO` to `allgather:sole{nhr}`.

Tests passed with two racks (128 NPUs) and three racks (192 NPUs).
Results for four racks (256 NPUs) are shown below:

| Output per NPU | Native NHR, symmetric memory (GB/s) | NHR_DUAL, symmetric memory (GB/s) | Bandwidth change | Native NHR, default mode (GB/s) | NHR_DUAL, default mode (GB/s) | Bandwidth change |
|---|---:|---:|---:|---:|---:|---:|
| 512MiB | 416.37 | 451.52 | +8.4% | 390.33 | 427.64 | +9.56% |
| 1GiB | 441.15 | 485.83 | +10.1% | 420.92 | 461.86 | +9.72% |
| 2GiB | 464.97 | 511.58 | +10.0% | 443.97 | 485.17 | +9.28% |
| 4GiB | 484.18 | 544.24 | +12.4% | 441.71 | 492.90 | +11.59% |
| 8GiB | 499.66 | **574.57** | **+15.0%** | 450.35 | **502.48** | **+11.57%** |

### 512 NPUs (eight racks)

Default mode (symmetric memory disabled):

| Output per NPU | Native NHR (GB/s) | NHR_DUAL (GB/s) | Bandwidth change |
|---|---:|---:|---:|
| 512MiB | 380.14 | 411.83 | +8.34% |
| 1GiB | 407.15 | 452.00 | +11.01% |
| 2GiB | 434.25 | 482.19 | +11.04% |
| 4GiB | 432.04 | 485.50 | +12.37% |
| 8GiB | 441.82 | 492.66 | +11.51% |

Symmetric-memory mode:

| Output per NPU | Native NHR (GB/s) | NHR_DUAL (GB/s) | Bandwidth change |
|---|---:|---:|---:|
| 512MiB | 323.49 | 296.92 | -8.21% |
| 1GiB | 429.86 | 480.95 | +11.89% |
| 2GiB | 457.52 | 508.33 | +11.11% |
| 4GiB | 479.84 | 540.86 | +12.72% |
| 8GiB | 495.01 | 571.80 | +15.51% |

### Same-device communication (eight concurrent groups, 64 ranks per group)

The test uses eight racks and 64 servers, with eight NPUs per server and ranks ordered to preserve rack affinity.

In these tests, `-m 1` enables symmetric memory.

| Output per NPU | Default native NHR (GB/s) | Default NHR_DUAL (GB/s) | Bandwidth change | `-m 1` native NHR (GB/s) | `-m 1` NHR_DUAL (GB/s) | Bandwidth change |
|---|---:|---:|---:|---:|---:|---:|
| 512MiB | 169.13 | 193.92 | +14.66% | 350.33 | 240.13 | -31.46% |
| 1GiB | 167.68 | 214.94 | +28.19% | 159.89 | 234.72 | +46.81% |
| 2GiB | 169.28 | 210.22 | +24.19% | 146.81 | 243.96 | +66.17% |
| 4GiB | 171.03 | 219.49 | +28.34% | 141.47 | 224.35 | +58.59% |
| 8GiB | 165.35 | 215.01 | +30.03% | 150.67 | 222.59 | +47.73% |

With an 8GiB output per NPU, the individual NPU measurements from the same server are shown below.
Physical NPU IDs, logical device IDs, and group IDs match; each NPU is rank 0 in its communicator.

| NPU | Default native NHR (GB/s) | Default NHR_DUAL (GB/s) | Bandwidth change | `-m 1` native NHR (GB/s) | `-m 1` NHR_DUAL (GB/s) | Bandwidth change |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 165.35 | 215.01 | +30.03% | 150.67 | 222.59 | +47.73% |
| 1 | 165.26 | 215.05 | +30.12% | 151.50 | 222.00 | +46.53% |
| 2 | 166.92 | 213.51 | +27.91% | 151.38 | 223.05 | +47.34% |
| 3 | 167.41 | 213.84 | +27.73% | 150.79 | 223.97 | +48.53% |
| 4 | 166.47 | 213.22 | +28.08% | 151.84 | 220.74 | +45.38% |
| 5 | 166.47 | 213.53 | +28.27% | 151.33 | 221.81 | +46.58% |
| 6 | 167.48 | 215.31 | +28.56% | 151.67 | 223.64 | +47.45% |
| 7 | 167.08 | 215.36 | +28.90% | 150.84 | 225.23 | +49.32% |
