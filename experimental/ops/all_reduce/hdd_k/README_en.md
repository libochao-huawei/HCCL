# HDD(k) AllReduce (AICPU)

English | [简体中文](./README.md)

HDD(k) is an experimental, parameterized AllReduce algorithm registered as
`AicpuAllReduceSoleHDDK`. It runs on the AICPU engine and selects a halving factor `k` using a preset latency and
bandwidth model. An environment variable can override the selected factor.

The implementation uses `HDDK` in C++ symbols, `hdd_k` in paths, and `HDD_K` in environment-variable names.

The module follows the prototype lifecycle described in the [experimental directory guide](../../../README_en.md).
The default build excludes experimental code. At runtime, HDD(k) requires `HCCL_EXPERIMENTAL_HDD_K=true`; the
compile-time gate `hddKEnabled` is currently `true`.

## Motivation

For `p = 2^n` ranks, `k` controls how many halving steps precede whole-range exchanges:

- `k = n`: recursive halving-doubling, with `2n` exchange steps
- `k = 0`: recursive doubling, with `n` full-payload exchange steps
- `0 < k < n`: a mixed schedule, with `n + k` exchange steps

The implementation evaluates every `k` in `[0, n]` to trade transfer volume against latency and local reduction
cost. The model parameters are compiled into the template.

## Design

### Exchange schedule

Each executor loop divides its payload into `p` chunks. The first `p - 1` chunks contain `floor(count / p)`
elements each; the last includes the remainder. Each rank tracks its chunk range `[lo, hi)` and exchanges data
with the hypercube neighbour `myRankIdx_ ^ d` in the matched rank list.

| Phase | Step indices | Distance | Operation | Range afterwards |
|---|---|---|---|---|
| Halving | `s = 0 .. k - 1` | `2^s` | Exchange complementary halves with write-reduce | Halves |
| Doubling | `s = k .. n - 1` | `2^s` | Exchange the held range through staging, then reduce locally | Unchanged |
| Gather | `s = k - 1 .. 0` | `2^s` | Exchange the held range without reduction; pull from peer CCL in the last step | Doubles |

A phase with no step indices is skipped.

For `k > 0`, the first halving step sends its outgoing half directly from input. Only the retained half is copied
into the CCL buffer before communication. The last gather step reads the missing half from peer CCL directly into
output, leaving only the locally held half to copy afterwards. With balanced chunks and distinct user/CCL buffers,
this reduces local-copy payload from `2 * D` to `D`, or HBM read/write traffic from `4 * D` to `2 * D`.

The executor requires the complete input and output payload ranges (`count` elements of the selected data type) to
be disjoint from the entire CCL workspace. It returns `HCCL_E_PARA` for any overlap, including exact aliases and shifted
CCL views, before queuing copies or communication. Validation covers all payload loops and the doubling staging
region. Aliasing between the user input and output buffers follows the existing AllReduce requirements.

The template retains internal CCL-alias paths, exercised directly by its unit tests. These paths do not extend the
executor's buffer contract. All ranks use reads in the last gather step, and the read wrapper waits for the peer to
finish reading before CCL can be reused for the next loop. At `k = 0`, both full-buffer copies remain for the
executor's disjoint buffers. All operations use one main thread. A single-rank communicator takes a direct
input-to-output local-copy path.

For equal-sized chunks, the per-rank sent volume divided by the loop payload size is
`2 * (1 - 2^-k) + (n - k) * 2^-k`, excluding local copies. At `k = n`, this becomes `2 * (1 - 1/p)`.

### Graph mode and symmetric memory

HDD(k) keeps CCL staging in both `OPBASE` and graph (`OFFLOAD`) modes, including when
`param.supportSymmetricMemory` is `true`. Shared AICPU resource allocation provides local and peer CCL buffers
in both modes. All remote data addresses use `channel.remoteCclMem`, and each loop remains bounded by CCL
workspace capacity.

HDD(k) does not use registered peer graph buffers or symmetric user windows for zero-copy communication. It does
not consume `enableRemoteMemAccess` or enable symmetric user-window remapping in the executor. The first-step
send from local input and last-step read into local output still apply; neither requires a peer user-buffer address.
The executor's input/output disjointness contract is unchanged in these modes.

### Adaptive selection of k

`SelectKFactor` first checks `HCCL_HDD_K_OVERRIDE`. A valid override returns immediately. Otherwise, it evaluates
all candidates from `0` through `n` and keeps the one with the smallest estimated time. Equal estimates retain
the smaller `k`.

The objective includes:

- Exchange latency: `(n + k) * ALPHA`
- Halving and gather transfers: twice the estimated transfer time at each halving step
- Doubling transfers: the estimated transfer time of the held range at each remaining step
- Local doubling reductions: `(n - k) * (D / 2^k) * GAMMA`
- CCL copies: `2 * D / B_HBM` for `k > 0`, or `4 * D / B_HBM` for `k = 0` with multiple ranks

The copy estimate assumes balanced chunks and distinct standard user input/output buffers. A single rank has
one copy, estimated as `2 * D / B_HBM`. Copy costs participate in factor selection because the savings depend on `k`.

Here `D` is `OpParam::inputSize` in bytes. Bandwidth for step index `s` is `B_SRV * utilization` when
`s < podDimension`, and `B_POD` otherwise. The compiled presets are:

| Parameter | Value |
|---|---|
| `ALPHA` | `2` microseconds |
| `B_SRV` | `(6 * 48 + 2 * 53.125) * 1000` bytes per microsecond |
| `B_POD` | `48 * 1000` bytes per microsecond |
| `B_HBM` | `0.7 * 4000 * 1000` bytes per microsecond |
| `GAMMA` | `3 / B_HBM` microseconds per byte |
| Default `podDimension` | `3` |

Utilization comes from the 23-entry `CLOS_UB_UTIL` lookup table. The lookup uses the last entry whose byte bound
does not exceed the query, with endpoint values used outside the table range. With zero-based step indices,
halving step `d` sends `D >> (d + 1)` bytes and queries utilization at that size; doubling uses `D >> k`.

The template selects `k` during construction using the original `param.inputSize`. The executor reuses that
factor for all payload loops; it does not select a new factor for the final, shorter loop.

### Selector cost coefficients

`CalcCostCoeff` supplies coefficients to HCCL algorithm selection using the common NHR transfer, local copy,
local reduction, latency, and launch estimators. This is separate from `SelectKFactor`.

The coefficient calculation currently fixes `k = n` as a placeholder. It does not use the adaptive result or
`HCCL_HDD_K_OVERRIDE`. Consequently, selector coefficients describe the halving-doubling endpoint even when
execution uses a different `k`.
For the modeled endpoint with balanced chunks and distinct standard user/CCL buffers, the local-copy coefficient
charges one payload: two half-buffer copies, or one direct copy for a single rank.

### Buffer usage

| Selected factor | CCL scratch capacity required per loop |
|---|---|
| `k = n` | One loop payload |
| `k < n` | Two loop payloads, including the doubling staging region |

The executor divides CCL buffer capacity by this scratch multiple, rounds down to `HCCL_MIN_SLICE_ALIGN`, and
converts the result to an element count. It then processes the input in loops with matching input/output offsets.
Zero loop capacity is rejected. `KernelRun` also checks the staging-region capacity when `k < n`.

### Code layout

```text
hdd_k/
├── CMakeLists.txt                              # add_subdirectory(template / executor)
├── executor/
│   ├── CMakeLists.txt                          # attaches the executor to the hccl target
│   ├── ins_v2_all_reduce_hdd_k_executor.h
│   └── ins_v2_all_reduce_hdd_k_executor.cc       # runtime gate, registration, orchestration
└── template/
    ├── CMakeLists.txt
    └── aicpu/
        ├── CMakeLists.txt                      # attaches the template to the hccl target
        ├── hdd_k_cost_model.h                  # internal candidate-cost evaluator
        ├── ins_temp_all_reduce_hdd_k.h
        └── ins_temp_all_reduce_hdd_k.cc         # factor selection, resources, cost, exchanges
```

The module CMake files attach both `.cc` files to the host `hccl` target. The shared
[experimental operator CMake file](../../CMakeLists.txt) also attaches them to the device target
`hccl_aicpu_kernel` when it exists.

The [executor](executor/ins_v2_all_reduce_hdd_k_executor.cc) handles gating, topology probes, and payload loops.
The [template](template/aicpu/ins_temp_all_reduce_hdd_k.cc) chooses `k`, requests channels to all `n` hypercube
neighbours, and executes the three phases.

### Registration and selection

- `REGISTER_EXEC_V2` registers `AicpuAllReduceSoleHDDK` with `InsV2AllReduceHDDKExecutor`, `TopoMatchOneLevel`, and
  `InsTempAllReduceHDDK`
- Executor registration is compiled for both host and AICPU. Selector attributes and their environment-gate and
  rank-count callbacks are explicitly guarded by `#ifndef AICPU_COMPILE`
- The engine is `OpExecuteConfig::AICPU_TS`; the declared level-0 topology mask includes `MESH_1D`, `CLOS`, and
  `MESH_1D_CLOS`, with level-1 NHR support enabled
- PCIe is unsupported. `isSupportLevel0PcieMix` is explicitly `false`, and `CalcCostCoeff` also rejects any topology
  flagged `level0PcieMix`. The template checks all hypercube neighbours before queuing work and returns
  `HCCL_E_NOT_SUPPORT` if a selected channel uses PCIe
- `topoCustomCheck` requires a power-of-two rank count; the executor repeats this check in `CalcCostCoeff`
- Attributes explicitly set `algoTypes = {AlgoType::NHR}` because `ParseAlgName` does not recognize `HDDK`
- `TopoMatchOneLevel` must find a suitable physical layer containing all communicator ranks
- Enabled HDD(k) returns `true` from `opPriorityCheck`, giving it priority after eligibility checks; explicit
  `HCCL_ALGO` preferences and other priority candidates can still affect the final selection
- Disabled HDD(k) returns no cost coefficients and is removed before ranking
- HDD(k) also returns no cost coefficients when `GetDeterministicLevel(comm)` reports `DETERMINISTIC_ENABLE`
  or `DETERMINISTIC_STRICT`, including when an algorithm preference is configured. The query uses the communicator
  configuration when supported and falls back to `HCCL_DETERMINISTIC` otherwise. Different `k` factors can change
  the floating-point reduction order

## Build and usage

Prepare the Linux build environment described in the [build guide](../../../../docs/en/build/build.md), then run
from the repository root:

```bash
# Build the host library and AICPU device code with experimental operators.
bash build.sh --pkg --full --experimental
```

Install the resulting host and device package as described in the build guide before running an AllReduce
workload on the AICPU engine.

The compile-time gate in `IsHddKEnabled()` is currently `constexpr bool hddKEnabled = true;`. Setting it to
`false` disables HDD(k) regardless of the environment. With the current source, enable automatic factor selection
using the same environment on all ranks:

```bash
export HCCL_EXPERIMENTAL_HDD_K=true
unset HCCL_HDD_K_OVERRIDE
unset HCCL_HDD_K_POD_DIMENSIONS
```

For example, on an eight-rank communicator (`n = 3`), force the intermediate schedule `k = 2`:

```bash
export HCCL_HDD_K_OVERRIDE=2
```

### Environment variables

| Variable | Accepted value | Default |
|---|---|---|
| `HCCL_EXPERIMENTAL_HDD_K` | Exact string `true` enables HDD(k) | Disabled |
| `HCCL_HDD_K_OVERRIDE` | Integer `k` in `[0, log2(rankSize)]` | Automatic selection |
| `HCCL_HDD_K_POD_DIMENSIONS` | Nonnegative integer representable by `int` | `3` |

The two integer settings use `std::from_chars` and require the entire value to parse. Empty, malformed,
out-of-`int`-range, or whitespace-padded values are treated as unset. A parsed out-of-range `k` produces a warning
and falls back to automatic selection. A parsed negative POD dimension produces a warning and uses `3`.

`HCCL_HDD_K_POD_DIMENSIONS` changes the bandwidth-model boundary only. A value of `0` uses `B_POD` at every step;
a value at least `n` uses the server-bandwidth branch at every step. This setting is not consulted when a valid
`HCCL_HDD_K_OVERRIDE` is present.

Unset `HCCL_HDD_K_OVERRIDE` to return to automatic factor selection. Unset `HCCL_EXPERIMENTAL_HDD_K` to disable
HDD(k) for a subsequent run.

### Check execution

Look for `InsV2AllReduceHDDKExecutor` and `InsTempAllReduceHDDK` in execution logs. Resource logs include `n` and
`k`. With debug logging enabled, automatic selection logs each candidate's estimated cost and `auto mode picked`,
while a valid override logs `HCCL_HDD_K_OVERRIDE=... applied`.

### Run CPU unit tests

The standalone tests build the HDD(k) executor and template with CPU stubs. They run without CANN or NPU hardware.
Run these commands from the repository root with CMake, a C++17 compiler, and `nm`. GoogleTest is optional.

```bash
cmake -S test/ut/hdd_k -B /tmp/hccl-hdd-k-ut
cmake --build /tmp/hccl-hdd-k-ut
ctest --test-dir /tmp/hccl-hdd-k-ut -V
```

Use a fresh build directory if you previously built the tests from their old location.
A successful standalone run reports four passing CTest entries.

| CTest entry | Component | Checks |
|---|---|---|
| `hdd_k_host_symbols` | Host executor | `IsHddKEnabled`, `CalcCostCoeff`, and an external reference to `IsPowerOfTwo` |
| `hdd_k_device_symbols` | AICPU executor | Absence of `IsPowerOfTwo` |
| `hdd_k_device_template_symbols` | AICPU template | Defines `KernelRun` and has no external reference to `IsPowerOfTwo` |
| `hdd_k_test` | CPU runner | AllReduce results, data transfers, cost estimates, and executor selection |

The three symbol checks use `nm`. Both executor objects must contain `Orchestrate` and the factory
`CreateAicpuAllReduceSoleHDDK`. Both AICPU objects must be free of `DlHcommFunction`, `IsHddKEnabled`, and
`AlgAttrsRegistry` symbols.

`hdd_k_test` prints `Passed 721 AllReduce cases` and `Passed 192 execution-mode cases`.
It checks INT32 AllReduce results and local-copy payload for all factors on 1, 2, 4, 8, and 16 ranks, including uneven
chunks, in-place buffers, CCL aliases, differing peer output layouts, nonzero offsets, multiple loops, SUM/MIN/MAX,
and copy-cost selection. A 64-rank case covers three halving, three doubling, and three gather steps. Additional
tests check invalid settings, resource limits, and executor selection guards.
Executor buffer tests check rejection of workspace aliases before any work is queued, adjacency, empty payloads,
and full-operation validation across multiple loops. The transfer stub rejects partially overlapping local copies.
CCL-alias result cases call the template directly and do not describe supported executor inputs.
PCIe guard tests check selection exclusion and rejection before any copies or communication for every factor and
hypercube distance on eight ranks.
The execution-mode cases exercise `OPBASE`/`OFFLOAD`, symmetric-memory and remote-access flags, all factors on
eight ranks, separate/in-place buffers, and SUM/MIN/MAX over multiple loops with an uneven final loop. They
verify unchanged results and local-copy payload using CCL-only peer addresses.

`hdd_k_model_test.cc` checks candidate costs against an independent double-precision reference over logarithmic
payloads and utilization-bin boundaries for `n = 1..6`. It checks the analytic Doubling/HD endpoints, equal-cost
ties, POD dimensions, malformed and out-of-range environment values, and override precedence.
Additional tests cover `CalcRes` requests for all ranks and factors on 1 through 64 power-of-two ranks. Exchange
traces are checked for XOR peers, single-bit distances, aligned contiguous ownership, slice addresses/extents,
`n + k` rounds, and closure to the full range. Multi-rank `Orchestrate` cases use aligned and padded workspace
capacities, exact and short final loops, in-place buffers, all factors, and automatic selection. Zero aligned
capacity must fail before queuing work. The runner prints separate model, resource-request, and executor counts.
Automatic selection also covers a mixed factor chosen from the full input and reused across smaller CCL loops.

The standalone tests use SDK and framework stubs. They do not validate CANN API compatibility, HCOMM transport,
or hardware performance. The mode cases set flags during CPU expansion without capturing or replaying graphs
or accessing real symmetric-memory windows.

On Linux with CANN, run `bash build.sh -u --experimental`. When CMake creates the `executor_guards_test` target,
it also includes the `HddKRegistration` tests. These use the production registries to check executor lookup,
algorithm attributes, and rank filtering. They run separately from the four standalone CTest entries.

## Status

| Item | State |
|---|---|
| Executor, registration, and runtime gate | Implemented |
| Halving, doubling, and gather for `k` in `[0, n]` | Implemented |
| Automatic factor selection and environment overrides | Implemented with compiled model presets |
| Selector cost coefficients | Implemented with placeholder `k = n` |
| Host and device build integration | Present in CMake |
| HDD(k)-specific CPU UT | Implemented under `test/ut/hdd_k/`; SDK integration remains unverified |
| HDD(k)-specific SDK ST and hardware benchmarks | Pending |

## Limitations

- Rank count must be a nonzero power of two
- Deterministic mode must be disabled, including when `HCCL_HDD_K_OVERRIDE` fixes `k`
- Execution uses the AICPU engine and one main thread
- Input and output payload ranges must be disjoint from the entire CCL workspace
- Topology matching must provide one physical layer containing all ranks; there is no hierarchical schedule
- PCIe channels and PCIe-mixed topologies are unsupported; the PCIe read schedule is not implemented or validated
- `PROD`, `HCCL_DATA_TYPE_INT64`, `HCCL_DATA_TYPE_UINT64`, and `HCCL_DATA_TYPE_FP64` are excluded by attributes
- `k < n` requires an additional staging region equal to the loop payload
- Automatic `k` selection uses the original input size and fixed presets, including the utilization table
- Selector cost coefficients still assume `k = n` and can differ from the executed schedule

## Follow-up work

Track module follow-up work here, following the experimental directory policy:

- [ ] Align selector cost coefficients with the executed `k`
- [ ] Calibrate the adaptive model presets and utilization table against hardware measurements
- [ ] Evaluate factor selection for individual payload loops
- [ ] Add SDK ST and hardware coverage for endpoint and intermediate factors, uneven chunks, and buffer loops

Implement and validate the following once physical NPU hardware is available:

- [ ] Add PCIe support with read exchanges and the required buffer preparation.
- [ ] Add direct access to peer user buffers through symmetric memory to reduce CCL staging and local copies.
