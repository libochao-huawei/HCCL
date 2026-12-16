# RFC: HDD(k) Payload-Adaptive AllReduce

- Start Date: 2026-11-26
- RFC PR Number: cann/hccl#4373
- Related Issue: cann/hccl#1041

> Takes number 0005 (`INDEX.md` has 0001 to 0004 allocated); a number-claiming PR touching one line of `INDEX.md` merges first. Chinese version: `docs/zh/rfcs/0005-hddk-adaptive-allreduce.md`.

---

## Summary

HDD(k) is a family of hypercube AllReduce algorithms for `N = 2^n` ranks, proposed for integration into HCCL under the algorithm name `AicpuAllReduceSoleHDDK`. HDD stands for **H**alving-**D**oubling / **D**oubling: these two classical algorithms are the endpoints, and one integer `k` in `[0, n]` sets how many recursive-halving ReduceScatter rounds precede the Doubling rounds.

| `k` | Schedule | Rounds |
|---|---|---|
| `0` | Doubling: `n` full-payload exchanges, latency-optimal | `n` |
| `n` | Halving-Doubling (HD): halve to the bottom, gather back, bandwidth-optimal | `2n` |
| `0 < k < n` | Halve `k` times, hold the shard through `n−k` exchanges, gather back | `n + k` |

The reason to expose the parameter is an exact identity, not a regime-dependent advantage. With `Ξ(k)` the per-rank transfer volume in units of payload `S`, `Ξ(n-1) = Ξ(n)` holds **exactly**: `HDD(n-1)` moves the same bytes as HD in one fewer round. HD's only compensation is reduction work, and the two accountings of it must not be mixed here. HD skips the one explicit shard reduction that `HDD(n-1)` still performs, of size `2S/N`, but its extra Halving round reduces a further `S/N` inline, so the **net** saving is `S/N`. That net pays for the extra round only above a payload proportional to `N·α/γ` in the all-reduction accounting of the next section; in the explicit-only accounting the saving is `2S/N` and the threshold correspondingly `N·α/(2γ)` (M3). Below that, HD loses on time, though it keeps the lower scratch multiple. The value is therefore not any single `k` but choosing `k` per call from the payload size.

A development prototype of HDD(k), including its template and executor, has been implemented and evaluated on the Checker simulator. The prototype covers the schedule for every `k`, adaptive selection, and three environment variables. **The prototype is not yet part of the upstream HCCL repository.** The proposed implementation will be contributed under `experimental/ops/all_reduce/hdd_k/` through separate implementation PRs following acceptance of this RFC.

Unless explicitly stated otherwise, descriptions of existing implementation behaviour throughout this RFC refer to the development prototype, not to the current upstream HCCL repository. Source paths, symbols and interfaces specific to HDD(k) describe the proposed upstream implementation.

This RFC describes the prototype design, preliminary simulation results, and the proposed integration contract. Two limitations of the current prototype are **deliberate** at this stage:

1. **Selector cost coefficients are pinned at `k = n`.** `CalcCostCoeff` must still return a non-empty result for HDD(k) to enter the selector model. The selector calls it during `FilterByTopoAndCalibrate`, before `opPriorityCheck`, including for candidates with positive `HCCL_ALGO` priority. Forced priority bypasses the coefficient values when ranking admitted candidates; it does not bypass this admission step. The prototype therefore supplies selector cost coefficients corresponding to HD, although those values do not determine the forced-priority choice. Changing the pricing has no basis until hardware measurement calibrates the coefficients.
2. **Selection ignores CCL buffer capacity.** The cost model is single-batch, correct where the payload fits one batch (Open Issue 1).

Scope: power-of-two rank counts, AICPU engine, entirely inside `experimental/`, and included in a build only when `--experimental` is passed. Once included, runtime eligibility requires both the internal compile-time `constexpr bool hddKEnabled` and `HCCL_EXPERIMENTAL_HDD_K=true`; the runtime variable is unset by default. No public API change. Preliminary validation of the development prototype has been performed on the Checker simulator over 115 configuration and payload points. These results cannot yet be independently reproduced from the upstream repository. **The prototype has CPU UT under `test/ut/hdd_k/` and no ST today**; contributing the UT to the repository and supplying the ST are part of what this RFC commits to, and Phase 2 depends on both. Sufficiency on target hardware remains to be confirmed by test.

## Background and Motivation

AllReduce reduces the same-position data of several participants into one result and delivers it to all of them. One communicator sees both small element counts and large blocks:

- **Small messages**: fixed startup, notify and synchronization costs dominate.
- **Large messages**: transfer volume, reduction cost, memory bandwidth and link utilization dominate.
- **Intermediate sizes**: additionally affected by the drop in effective bandwidth after chunking.

A single fixed algorithm therefore does not suit every scenario. Current practice judges by experience what counts as small data (latency-optimal Doubling) and what counts as large (bandwidth-optimal Halving-Doubling), against human-set thresholds. HDD(k) selects the operating point by payload size with a theoretical basis for the optimality, preserving identical result semantics. The gain must cover staging, batching and selection overhead; where a scenario shows no stable gain, falling back to the product default must remain allowed. The algorithm targets AllReduce only.

### What the parameter buys

The α+β model is `α·log₂N·Λ + β·2(N-1)/N·S·Ξ'`. Doubling has `Λ = 1` (fewest rounds), HD has `Ξ' = 1` (transfer at the lower bound), and HDD(k) parameterizes the interval between them. Normalizing each term by its own lower bound, so `1` means optimal:

```text
T(k) = Λ(k)·n·α  +  Ξ'(k)·2(N-1)/N·S·β  +  Γ'(k)·(N-1)/N·S·γ

Λ(k)  = 1 + k/n
Ξ'(k) = [2 + (n-k-2)/2^k] · N/(2(N-1))
Γ'(k) = [1 + (n-k-1)/2^k] · N/(N-1)
```

`Ξ'` and `Γ'` are the normalized forms of `Ξ` and `Γ`; `Λ` is already normalized and has no unprimed counterpart. `Γ'` counts all reduction, including the part done inline with the Halving write, whereas the unprimed `Γ(k) = (n-k)/2^k` used elsewhere in this document is the explicit Doubling-phase part only (M3).

For `N = 8`, verified cell by cell against hand derivation:

| k | 0 (Doubling) | 1 | 2 | 3 (HD) |
|---|---|---|---|---|
| Λ | 1 | 4/3 | 5/3 | 2 |
| Ξ' | 12/7 | 8/7 | 1 | 1 |
| Γ' | 24/7 | 12/7 | 8/7 | 1 |

Three structural consequences, none an artifact of `N = 8`:

- **`Λ` is linear in `k` and spans exactly `1` to `2` for any `N`**, so Doubling and HD bound the whole available latency range.
- **Bandwidth optimality is reached one notch before the end, then stays flat.** With `m = n - k`, `Ξ' = 1` requires `(m-2)·2^m = -2`, true only at `m = 0` and `m = 1`.
- **Reduction optimality is reached only at HD.** `Γ' = 1` requires `(m-1)·2^m = -1`, true only at `m = 0`.

The second point is the dominance result quoted in the Summary: with the un-normalized `Ξ(k) = 2(1 - 2^-k) + (n-k)·2^-k`, adjacent notches differ by `(n-k-1)/2^(k+1)`, exactly zero at `k = n-1`. The crossover depends on `N`, the link parameters and the local reduction rate, which is what a size-blind fixed choice cannot track.

### Scope

`N` logical participants, equal-length contiguous data, `N = 2ⁿ`, `k` in `[0, n]`, with one operation possibly split into batches by temporary-buffer capacity. Input element order is unchanged and every participant ends with the reduction over all elements. Not promised here: non-power-of-two sizes, unequal-length collectives, membership change mid-communication, fault-tolerant reconstruction, arbitrary non-commutative reduction. `rank` is a logical participant, so only with one device per rank does `N` equal the device count, and the mapping from logical partners to physical dies and ports belongs to the platform adaptation layer. Model estimates explain the selection mechanism rather than predicting hardware, and simulation results do not replace on-board data.

## Terminology

| Term | Meaning |
|---|---|
| HDD(k) | This family. HDD stands for Halving-Doubling / Doubling, its two endpoints |
| HD, Doubling | The `k = n` and `k = 0` endpoints |
| `N`, `n`, `k` | `N = 2ⁿ`, `n = log₂N`; `k` is the halving depth |
| RS / AR / AG phase | The Halving, Doubling and Gather phases |
| `S`, `M` | Per-rank input bytes of the whole operation; bytes of the current batch |
| `Ξ(k)`, `Γ(k)` | Per-rank transfer volume and explicit local-reduction volume, in units of payload |
| `Λ`, `Ξ'`, `Γ'` | Normalized round count, transfer volume and total reduction volume, each `1` at its own lower bound. `Λ` has no unprimed form; `Γ'` counts all reduction where `Γ` counts the explicit part only |
| `α`, `β`, `γ` | Per-round latency, per-byte transfer time, per-byte local reduction time |
| `B_ccl`, batch | CCL buffer capacity; one complete HDD(k) execution over one buffer-sized slice |
| Scratch multiple | `CalcScratchMultiple(k)`: `2` for `k < n` (work plus staging), `1` for `k = n` |
| `podDimension` | Dimension index from which a round crosses the slow link |
| Checker | The simulation platform the timings were measured on and the cost model compared against |

## Architecture and Interface Contract

All code lands under `experimental/`; no file under `src/` is modified. The module uses `HDDK` in type and registration names, such as `InsV2AllReduceHDDKExecutor` and `AicpuAllReduceSoleHDDK`, the repository's own PascalCase and camelCase in functions and variables, such as `IsHddKEnabled` and `hddKEnabled`, `hdd_k` in paths and `HDD_K` in environment-variable names. Its CMake files attach both translation units to the host `hccl` target, and the shared experimental-operator CMake file also attaches them to the device target `scatter_aicpu_kernel` where it exists.

### Overall architecture

```text
experimental/ops/all_reduce/hdd_k/
├── CMakeLists.txt
├── executor/ins_v2_all_reduce_hdd_k_executor.{h,cc}   # gate, registration, batching, cost coefficients
└── template/aicpu/ins_temp_all_reduce_hdd_k.{h,cc}    # cost model, k selection, resources, exchanges
```

| Module | Responsibility |
|---|---|
| `InsV2AllReduceHDDKExecutor` | Gate, registration, power-of-two check, CCL-buffer batching, selector cost coefficients |
| `InsTempAllReduceHDDK` | Chooses `k`, requests channels to all `n` hypercube neighbours, runs the three phases |
| Cost model (template-internal) | `SelectKFactor`'s single-batch objective over the candidate set, evaluated from the compiled presets. Independent of the template-level `CalcCostCoeff`, which feeds the common HCCL estimators |

```mermaid
flowchart TD
    A["HcclAllReduce()"] --> B{"Built with<br/>--experimental?"}
    B -->|"no"| C["HDD(k) not compiled/registered"]
    B -->|"yes"| D{"hddKEnabled and<br/>HCCL_EXPERIMENTAL_HDD_K"}
    D -->|"disabled"| E["Candidate not added to selector model"]
    D -->|"enabled"| F["FilterByTopoAndCalibrate:<br/>CalcCostCoeff, priced at k = n"]
    F -->|"empty coefficients"| G["Candidate dropped before priority"]
    F -->|"non-empty coefficients"| H{"opPriorityCheck and HCCL_ALGO"}
    H -->|"forced priority"| I["HDD(k) selected;<br/>coefficient values bypassed"]
    I --> J["Executor: split payload into CCL-buffer batches"]
    J --> K["Template: SelectKFactor at construction"]
    K --> L["PreCopy, k RS rounds, n-k AR rounds, k AG rounds, PostCopy"]
```

`k` is decided once, in the template at construction, from `param.inputSize`. The executor reuses it for every batch and the selector never sees it.

### External interfaces

No new public API; `HcclAllReduce()` is unchanged and algorithm choice is transparent to the caller.

| Variable | Accepted value | Default |
|---|---|---|
| `HCCL_EXPERIMENTAL_HDD_K` | Exact string `true` enables the algorithm | Disabled |
| `HCCL_HDD_K_OVERRIDE` | Integer `k` in `[0, log2(rankSize)]` | Automatic selection |
| `HCCL_HDD_K_POD_DIMENSIONS` | Nonnegative integer representable by `int` | `3` |

Both integer variables use `std::from_chars` and require the entire value to parse, so empty, malformed, out-of-range or whitespace-padded values count as unset; an out-of-range `k` warns and falls back to automatic selection, and a negative pod dimension warns and uses `3`. `HCCL_HDD_K_POD_DIMENSIONS` moves the bandwidth-model link boundary only and is skipped when a valid `k` override is present; `0` uses `B_POD` at every step and a value of at least `n` uses the server-bandwidth branch at every step. **All ranks must receive identical settings**: a divergent `k` is a deadlock, not a degradation. `HCCL_EXPERIMENTAL_HDD_K` is **not safe to leave enabled in production**: while priority is forced, an admitted eligible candidate takes HDD(k) whether or not it is faster. The forced-priority row of the Risk Assessment states the mechanism and the cases that can still change the outcome. **During the experimental phase, HDD(k) is eligible for selection only when the effective HCCL deterministic mode is disabled.** The selector calls the executor's `CalcCostCoeff` during `FilterByTopoAndCalibrate`, before `opPriorityCheck`, including for candidates with positive `HCCL_ALGO` priority. If the effective deterministic mode is non-disabled when the selector model is built, `CalcCostCoeff` returns no coefficients and the candidate is dropped before priority is applied. `opPriorityCheck` can prioritize only candidates that survive this step: forced priority bypasses coefficient values for ranking, not the non-empty-result admission check. This guarantee assumes deterministic mode is established before selector model construction; a mode change after model construction is not covered (Open Issue 6). Compatibility Considerations states what that uncovered case requires of this variable. `HCCL_HDD_K_OVERRIDE` fixes the algorithm parameter `k` for reproducible performance evaluation; it does not guarantee bitwise numerical reproducibility and does not override deterministic-mode restrictions. See Compatibility Considerations. Build with `bash build.sh --pkg --full --experimental` to include the experimental implementation; without `--experimental`, it is not compiled and the executor is not registered. This build option is separate from runtime enablement. Inside a build that contains the code, `IsHddKEnabled()` requires both the internal compile-time `constexpr bool hddKEnabled` and the runtime variable `HCCL_EXPERIMENTAL_HDD_K`, which is unset by default. **All ranks must also come from the same `--experimental` build product**: on a rank whose library was built without it, `AicpuAllReduceSoleHDDK` is never registered, so that rank falls back to the existing selection path while the others run `n + k` rounds, which deadlocks rather than degrades. Where build products are mixed, `HCCL_EXPERIMENTAL_HDD_K` must be left unset on every rank.

### Dependency interfaces

| Dependency | Source | Usage |
|---|---|---|
| `InsCollAlgBase` | `src/ops/op_common/algorithm/executor/executor_v2_base.h` | Executor base class |
| `REGISTER_EXEC_V2`, `CollAlgExecRegistryV2` | `src/ops/op_common/algorithm/executor/registry/` | Registers `AicpuAllReduceSoleHDDK` |
| `TopoMatchOneLevel` | `src/ops/op_common/algorithm/topo_match/` | Must yield one physical layer containing all ranks |
| Transfer, copy, reduce, latency, launch estimators | `src/ops/op_common/selector/` | Used by `CalcCostCoeff` |
| `OpParam`, `AlgResourceRequest` | `src/ops/op_common/` | Shared types, no wrapper layer |
| `HCCL_MIN_SLICE_ALIGN` | `src/common/` | Batch capacity alignment |

Registration: engine `OpExecuteConfig::AICPU_TS`; level-0 mask `MESH_1D | CLOS | MESH_1D_CLOS` with level-1 NHR enabled; `topoCustomCheck` requires a power-of-two rank count, repeated in `CalcCostCoeff`; `algoTypes = {AlgoType::NHR}` because `ParseAlgName` has no `HDDK` token, a workaround tracked as Open Issue 7. Executor registration is compiled for both host and AICPU, with the selector attributes and their environment-gate and rank-count callbacks guarded by `#ifndef AICPU_COMPILE`. PCIe is unsupported: `isSupportLevel0PcieMix` is `false`, `CalcCostCoeff` rejects any topology flagged `level0PcieMix`, and the template returns `HCCL_E_NOT_SUPPORT` if a selected channel uses PCIe (Open Issue 12).

## Impact Analysis

- **Performance.** The gain is confined to the region where the model switches `k`; elsewhere the schedule coincides with an endpoint. Because the selector prices the algorithm as HD, the gain is realized only when HDD(k) is reached explicitly or through the priority check after it survives candidate filtering. Above the payload where the CCL buffer forces multi-batch execution, every `k < n` runs at half the batch payload of `k = n`. Selection does not account for that, being unaware of batching, and keeps the `k` chosen from `param.inputSize`: large payloads happen to favour `k = n` under the single-batch model, but between the multi-batch threshold and that point a selected `k < n` runs at half the batch payload (Open Issue 1).
- **Memory.** `k < n` needs two batch payloads in the CCL buffer (work plus staging region), `k = n` needs one. This is the dominant integration cost and the reason selection must become batching-aware.
- **Build, release and existing functionality.** The implementation is included only when `--experimental` is passed; otherwise it is not compiled or registered. In a build that includes it, `IsHddKEnabled()` also requires the internal `hddKEnabled` compile-time constant and the runtime variable. With `HCCL_EXPERIMENTAL_HDD_K` unset, the runtime gate returns early, no coefficients are produced, and the candidate is dropped before ranking. No new dependencies or release-pipeline changes are introduced.

## Compatibility Considerations

Backward compatible by default. This section is the normative statement of the gating; other sections reference it rather than restate it. The controls are distinct: `--experimental` determines whether the `experimental/` implementation is included in the build; inside such a build, `IsHddKEnabled()` checks the internal compile-time `constexpr bool hddKEnabled` and the runtime environment variable. The runtime variable is unset by default. No API change.

**Reduction order varies with payload size.** The hypercube exchange accumulates contributions in an order that depends on `k`, and `k` depends on payload size, so the bitwise result does too. HDD(k) is **not batch-invariant**. During the experimental phase it is therefore eligible for selection only when the effective HCCL deterministic mode is disabled. The selector calls the executor's `CalcCostCoeff` during `FilterByTopoAndCalibrate`, before `opPriorityCheck`, including for candidates with positive `HCCL_ALGO` priority. If the effective deterministic mode is non-disabled when the selector model is built, `CalcCostCoeff` returns no coefficients and the candidate is removed before priority is applied; a positive priority cannot restore it. Forced priority bypasses coefficient values when ranking admitted candidates, not the earlier non-empty-result admission check. This exclusion therefore holds when deterministic mode is established before selector model construction; a mode change after model construction is not covered. Where that can happen, the runtime variable must be left unset on every rank. Phase 3 removes the forced-priority path (Open Issue 6). `HCCL_HDD_K_OVERRIDE` fixes the algorithm parameter `k` for reproducible performance evaluation; it does not guarantee bitwise numerical reproducibility and does not override deterministic-mode restrictions. Support for deterministic execution may be introduced in a subsequent phase after dedicated numerical reproducibility validation.

| Phase | Gate | Entry condition |
|---|---|---|
| 1 (this RFC) | `--experimental` build inclusion; inside that build, `hddKEnabled`, which is `true` in the current source, plus the runtime variable, which is unset by default | Design reviewed and merged |
| 2 | Same build and runtime layers; `hddKEnabled` stays `true`, so the runtime variable is the only control a user sets | Parameters calibrated on target platform; empty-range convention fixed; UT and ST delivered to the repository and green; AR-path completion semantics reviewed; baselines and test matrix frozen by the test team |
| 3 | Default-eligible under the selector | Coefficients unpinned and driving selection; non-power-of-two fail-over confirmed |

## Detailed Design

### M1 Executor: gating and batching

```text
m(k) = CalcScratchMultiple(k) = (k == n) ? 1 : 2
c(k) = align_down(B_ccl / m(k), HCCL_MIN_SLICE_ALIGN)      // bytes, then converted to elements
r(k) = ceil(S / c(k))
batch sizes: r(k) - 1 batches of c(k), then a final batch of S - (r(k)-1)·c(k)
```

Batches are full-capacity slices plus one remainder, not equal-size slices; input and output offsets advance together and the work region is reused once the previous batch completes. Zero capacity is rejected, and for `k < n` `KernelRun` checks the staging region fits before the pre-copy. 20 MiB per rank with 16 MiB of temporary memory splits into 8, 8, 4 MiB for `k < n` against 16, 4 MiB for `k = n`, so `k` changes the number of launches for the whole operation, not only one batch's communication.

All ranks must use identical batch sizes and address conventions, since a locally feasible plan is not sufficient for consistent paired communication, and alignment of the capacity does not imply item-wise alignment of the tail batch. If capacity cannot hold one legal processing unit, a fallback is chosen jointly or an error raised before communication starts.

### M2 Template: exchange schedule

Each batch divides its payload into `N` chunks, the first `N - 1` carrying `floor(q / N)` elements and the last the remainder, where `q` is the batch's element count. Each rank tracks a contiguous chunk range `[lo, hi)` and exchanges with `myRankIdx_ ^ d`, where the XOR applies to the position in the ordered rank list and not to the rank ID, which may differ.

| Phase | Step indices | Distance | Operation | Range afterwards |
|---|---|---|---|---|
| Halving (RS) | `s = 0 .. k-1` | `2^s` | Exchange complementary halves, reduce inline with the write | Halves |
| Doubling (AR) | `s = k .. n-1` | `2^s` | Exchange the held range through staging, then reduce locally | Unchanged |
| Gather (AG) | `s = k-1 .. 0` | `2^s` | Exchange the held range, copy only; the last step reads from the peer's CCL buffer | Doubles |

A phase with no step indices is skipped, a single-rank communicator takes a local-copy path, and all operations use one main thread. `[lo, hi)` always has a power-of-two length aligned to that length, so the midpoint split is exact. Two invariants must be asserted rather than assumed:

- **`d` is a single bit by construction** (`1U << step`), and the retained half is chosen by testing that bit, `(r & d) == 0`, not by comparing `r` against `p`. The two rules agree only while `d` is a single bit, so generalizing `d` would silently compute wrong sums. There is no runtime assertion today; the UT pins the construction instead, and adding an assertion is a follow-up.
- **Both partners send before either receives** in the Halving and Doubling phases, so the send side must be non-blocking or the schedule deadlocks at the first round. The last Gather step instead reads from the peer's CCL buffer, and the read wrapper waits for the peer to finish reading before that buffer is reused for the next batch.

**Chunk ownership is bit-reversed** (for `N = 4`, `k = 2`, positions 0, 1, 2, 3 own chunks 0, 2, 1, 3). Gather restores in reverse order, so a plain AllReduce is unaffected, but it matters to anything reading the reduce-scatter intermediate result mid-collective, such as fused communication and computation (Open Issue 10). Input is staged into the CCL buffer before the exchanges and the result back out afterwards. The executor requires the whole input and output payload ranges to be disjoint from the entire CCL workspace and returns `HCCL_E_PARA` on any overlap, including exact aliases and shifted CCL views, before queuing any copy or communication, so on a supported input both copies always happen. The template keeps CCL-alias paths for its own unit tests, and those do not extend the executor's contract. For `k ≥ 1` the first Halving step sends its outgoing half straight from the user input buffer and the last Gather step receives the peer's half straight into the user output buffer, so only the kept half is pre-copied and only the rank's own half is post-copied: `2S/B_hbm` of HBM time. `k = 0` has neither step and keeps both full copies, `4S/B_hbm`. The staging cost is therefore not independent of `k` and does not cancel out of selection (M3). CCL staging is kept in both `OPBASE` and graph (`OFFLOAD`) modes, including when `param.supportSymmetricMemory` is set: remote addresses are always `channel.remoteCclMem`, registered peer graph buffers and symmetric user windows are not used for zero-copy, and `enableRemoteMemAccess` is not consumed (Open Issue 13).

### M3 Template: `SelectKFactor`

A valid `HCCL_HDD_K_OVERRIDE` returns immediately. Otherwise every candidate in `[0, n]` is evaluated and the smallest estimate wins, ties retaining the smaller `k`.

```text
Cost(k, S, n, P):
    t = 0
    for d in 0 .. k-1:                        # RS and AG as a pair; message is half the held range S >> d
        t += 2 * P.alpha + 2 * transfer(S >> (d + 1), link(d))
    for d in k .. n-1:                        # AR phases, shard size fixed
        t += P.alpha + transfer(S >> k, link(d))
    t += ((n - k) / 2^k) * S * P.gamma        # explicit local reduction, AR phases only
    t += (2 * S + (k == 0 and n > 0 ? 2 * S : 0)) / P.B_hbm   # staging copies, k-dependent (M2)
    return t

k* = argmin over k in [0, n] of Cost(k, S, n, P)
     the constant 2S / P.B_hbm cancels and may be dropped; the (k == 0) part may not

transfer(bytes, l) = bytes / (l == SERVER ? P.B_srv * P.util(bytes) : P.B_pod)
link(d)            = (d < podDimension) ? SERVER : POD    # POD is undiscounted (M5)
```

The second term is doubled to count the Halving transfers and the mirrored Gather transfers; `transfer(m, link(d))` is the per-link transfer time written elsewhere as `τ_ℓ(d)(m)`, evaluated at the bytes actually sent, so a Halving step uses `S >> (d+1)` for both the volume and the utilization query. The implementation currently queries at `S >> d` instead, which M5 records. Utilization scales the SERVER link only; the POD link uses `B_POD` undiscounted (M5). `S` is `param.inputSize`, so this is a single-batch cost. The staging term is `2S/B_hbm` for every `k`, plus a further `2S/B_hbm` at `k = 0` with more than one rank, so it cancels between any two candidates with `k ≥ 1` and moves only the `k = 0` comparison. Charging it unconditionally is exact rather than an approximation: the executor rejects any overlap between the user payload ranges and the CCL workspace (M2), so both copies always happen on a supported input and there is no zero case to branch on. A single-rank communicator has `n = 0`, takes the local-copy path and is charged one copy, `2S/B_hbm`, which is why the second pair is conditioned on `n > 0` as well as `k = 0`.

**Why exhaustive evaluation and not a closed-form ladder.** The closed form `S*_k = 2^(k+1)·α / [(n-k-1)·β + (n-k+1)·γ + 1(k = 0)·2^(k+2)/B_hbm]`, in the explicit-reduction accounting this cost model charges, gives "use the largest `k` whose threshold the payload has passed", which is useful as a self-check but relies on the thresholds being ordered with no candidate skipped. **The Checker data already contains a skipped candidate**: at `N = 32` the optimum jumps from `k = 2` straight to `k = 4`. Exhaustive evaluation costs at most `n + 1` closed-form evaluations per call and needs no such premise (Alternative 4). In the all-reduction accounting of the Background section the `γ` coefficient is `(n-k)` rather than `(n-k+1)`, which doubles the threshold at the final switch and leaves the others essentially unchanged.

**Why the `γ` coefficient is `(n-k)/2^k`.** The fourth term charges only the **explicit** local reduction in the Doubling phases. RS receives into a range different from the one it is sending, so incoming data is reduced inline with the write, with no second memory pass and no staging. AR exchanges the **same** range, so adding the partner's data while still sending it would send partially reduced data and count it twice; incoming data must land in staging and be reduced afterwards, two reads and one write. AG only copies. For `N = 8`, in units of `S·γ`:

| k | 0 (Doubling) | 1 | 2 | 3 (HD) |
|---|---|---|---|---|
| Fourth term of the cost model | 3 | 1.0 | 0.25 | 0 |
| All reduction, including communication reduction | 3 | 1.5 | 1.0 | 0.875 |

**The two rows are not interchangeable.** The first is what the model charges, and it moves the final switch, where `Ξ` is flat and only arithmetic decides, by roughly a factor of two; the second is the complexity measure for like-for-like comparison with classical algorithms, and is the measure `Γ'` is based on. The first must **not** be read as "Halving has no real reduction cost": that cost exists but is borne by the communication-reduce interface and not itemized as a separate task, and on target hardware the two paths may differ and may overlap communication, so an engineering model needs per-phase parameters rather than a theoretical volume times a constant.

### M4 `CalcCostCoeff`: executor entry point and template cost model

`CalcCostCoeff` exists at two levels. The executor-level entry point is selector-facing: it applies the gate, the AICPU_TS check, the deterministic-mode check and the power-of-two check, the deterministic check reading `GetDeterministicLevel(comm)` and returning no coefficients when it reports `DETERMINISTIC_ENABLE` or `DETERMINISTIC_STRICT`, including when an algorithm preference is configured, querying the communicator configuration where supported and falling back to `HCCL_DETERMINISTIC` otherwise, runs topology matching, builds `CalcCostCoeffParam` and delegates, returning no coefficients when disabled. The selector calls this executor-level entry point during `FilterByTopoAndCalibrate`, before `opPriorityCheck`, including for candidates with positive `HCCL_ALGO` priority. A non-empty coefficient result is required for admission to the selector model; an empty result drops the candidate before priority is applied. Thus, when the effective deterministic mode is non-disabled at model-construction time, the candidate cannot be restored by priority. Forced priority bypasses coefficient values for ranking among admitted candidates, not this earlier admission check. The template-level function implements the HDD(k) cost model, repeats the power-of-two check and guards against an empty port list, and returns the A, B, C and D coefficients. Topology-dependent orchestration stays in the executor, algorithm-specific estimation in the template.

The template-level model is pinned at `k = n`, so the selector prices a schedule other than the one that runs; the reasoning is in the Summary and Alternative 2. It is also a different model from the one `SelectKFactor` uses: it feeds `Ξ(k)` and `Γ(k)` into the common NHR transfer, local-copy, local-reduce, latency and launch estimators, whereas `SelectKFactor` evaluates the compiled `α`, `β` and `γ` presets directly. Unpinning therefore means more than substituting `k`. Target form once unpinned: latency `r(k)·(n + k)`; transfer `Ξ(k)·S`, split by link where the estimator allows; local reduction `Γ(k)·S` with `Γ(k) = (n-k)/2^k`; local copy `S` for `k ≥ 1` and `2S` for `k = 0`, with no zero case because the executor rejects overlap with the CCL workspace (M2); launch unchanged. The per-byte reduction term has no natural slot in a pure latency-bandwidth selector model and is expressed through the common local-reduce estimator rather than as a new coefficient class, which keeps the change inside `experimental/`.

### M5 Model parameters

The presets compiled into the template are Checker parameters. The table below gives role and dimension; the current values are `constexpr` literals in `ins_temp_all_reduce_hdd_k.cc` and are not duplicated here, since Open Issue 3 replaces them with calibrated ones.

| Parameter | Role | Dimension |
|---|---|---|
| `ALPHA` | Fixed latency of one round (remote record plus remote wait) | µs |
| `B_SRV` | Base bandwidth of one class of logical dimension (striped multi-port, times utilization) | B/µs |
| `B_POD` | Fixed bandwidth of the other class (single port, undiscounted) | B/µs |
| `B_HBM` | Memory bandwidth used by local reduction and by the staging copies | B/µs |
| `GAMMA` | Per-byte local reduction cost, `3 / B_HBM`, i.e. two reads and one write | µs/B |
| `podDimension` | Link boundary dimension, default `3` | Dimension index |
| Utilization table | the 23-entry `CLOS_UB_UTIL` table, specified to be queried at the message size: `D >> (d+1)` for Halving step `d` and `D >> k` for Doubling, where `D` is the batch payload; largest entry not exceeding the query, endpoints clamped; the implementation currently deviates, see below | Dimensionless |

The current implementation queries the table at `D >> d` for Halving step `d`, the held range rather than the `D >> (d+1)` it sends. That is the remaining half of the off-by-one already corrected in the transfer term, and it is to be fixed with the implementation: wherever the table rises with message size it overstates utilization for every Halving step, making halving look cheaper and biasing selection toward larger `k`. Parameters move behind a small struct populated from the platform descriptor, falling back to the presets where it has no entry, so Checker behaviour is unchanged. Two properties of the model are worth stating explicitly:

- **`γ` is an effective figure absorbing overlap, not a pure hardware rate.** An RS and AG pair at one dimension costs measurably less than two serial rounds: the reduction is fully hidden and part of the transfer overlaps. Overlap is pervasive rather than attributable phase by phase, so the model folds it into `γ` and adds no per-phase term. The utilization table likewise rounds down without interpolation, so the model is evaluated only at the payloads actually used, which are powers of two, and switch points are reported as brackets.
- **Rank mapping is managed separately from `k`**: mapping decides who communicates with whom, `k` decides data sizes and phase arrangement. On a hierarchical fabric, map the low rank bits to the fastest level so only rounds above the intra-server bit width cross the slow boundary and the deepest dimension crosses once. Group layout may be strided rather than contiguous.

## Algorithm Design

`k` rounds of HD-style ReduceScatter, `n-k` rounds of Doubling-style AllReduce, `k` rounds of HD-style AllGather, `n+k` total. Two integers carry the whole schedule: the distance `d` and the contiguous chunk range `[lo, hi)`.

```python
# N = 2**n ranks and N chunks, both numbered 0..N-1.
# exchange(p, out, in_): send chunks out to p while receiving chunks in_ into recv.
#                        The send side must be non-blocking.
lo, hi = 0, N

d = 1                                          # Halving: k rounds
for _ in range(k):
    p = r ^ d
    mid = (lo + hi) // 2
    if (r & d) == 0:                           # the rank with a 0 in bit d keeps the lower half
        exchange(p, out=(mid, hi), in_=(lo, mid)); hi = mid
    else:
        exchange(p, out=(lo, mid), in_=(mid, hi)); lo = mid
    data[lo:hi] += recv[lo:hi]                 # reduced inline with the write
    d *= 2

for _ in range(n - k):                         # Doubling: n-k rounds
    p = r ^ d
    exchange(p, out=(lo, hi), in_=(lo, hi))    # same range both ways, received into staging
    data[lo:hi] += recv[lo:hi]                 # separate local reduction
    d *= 2
# every chunk in [lo, hi) is now fully reduced

d = 1 << (k - 1) if k else 0  # Gather: k rounds
while d >= 1:
    p = r ^ d
    length = hi - lo
    if (r & d) == 0:
        in_lo, in_hi = hi, hi + length
        exchange(p, out=(lo, hi), in_=(in_lo, in_hi))
        hi = in_hi
    else:
        in_lo, in_hi = lo - length, lo
        exchange(p, out=(lo, hi), in_=(in_lo, in_hi))
        lo = in_lo
    data[in_lo:in_hi] = recv[in_lo:in_hi]  # copy, no reduction
    d //= 2

assert (lo, hi) == (0, N)
```

Halving both shrinks the active range and grows the contribution set, Doubling only grows the contribution set, and Gather only grows the result range: after Halving each active element holds `2ᵏ` ranks' contributions over a range of `M/2ᵏ`, after Doubling all `N` over the same range, after Gather all `N` over the full `M`.

**Worked example, `N = 4`, `k = 1`, SUM, four elements per rank.** Rank `r` holds 1, 2, 3, 4 scaled by `10^r`, so rank 2 holds 100, 200, 300, 400 and rank 3 holds 1000, 2000, 3000, 4000, and the reduction is 1111, 2222, 3333, 4444. Round 1 (Halving) pairs 0 with 1 and 2 with 3: rank 0 sends the upper half 3, 4, keeps 1, 2, and merges rank 1's 10, 20 to get 11, 22, while rank 2 keeps 100, 200 and merges rank 3's 1000, 2000 to get 1100, 2200. Round 2 (Doubling) pairs 0 with 2 and 1 with 3: ranks 0 and 2 both hold the lower half and merge 11, 22 with 1100, 2200 to get 1111, 2222, the other pair reaching 3333, 4444. Round 3 (Gather) copies the complementary half back, so every rank ends with 1111, 2222, 3333, 4444 in `n+k = 3` rounds.

### Correctness

Two invariants. The **range invariant**: what a partner sends and what the peer receives cover the same element range, complementary at Gather. The **contribution invariant**: the two contribution sets merged by each reduction do not overlap and the merged set equals their union. Halving establishes contributions within a group, Doubling merges groups up to all `N` ranks, and Gather copies completed results, so every output element holds exactly one contribution per participant. This depends on a uniform rank order, a uniform `k`, a uniform batch layout and correct completion semantics. **Correct pairing in the mathematical sense does not substitute for the engineering guarantees on send-data lifetime, receive visibility and temporary-region reuse.** For floating-point data, contribution completeness and bit-identical results are different acceptance targets, since operation order affects rounding, so type and operator follow the product's approved tolerance and special-value conventions.

When the element count is not divisible by `N` the remainder goes to the last chunk (`N = 4`, `q = 7` gives 1, 1, 1, 4). Range pairing still holds, but per-round bytes no longer halve exactly, so performance analysis must use each rank's actual range bytes and attend to the slowest rank. `q < N` produces zero-length chunks, whose empty-message, notify and empty-reduction conventions are unspecified (Open Issue 9).

### Complexity

Rounds `n + k`; per-rank transfer `Ξ(k)·M`; per-rank total reduction `[(1 - 2⁻ᵏ) + (n-k)·2⁻ᵏ]·M` including communication reduction, of which `Γ(k)·M = (n-k)/2ᵏ·M` is explicit; temporary capacity one batch payload at `k = n` and two at `k < n`; selection at most `n + 1` closed-form evaluations per call. Endpoints check out in the explicit accounting that `Cost()` charges: `k = 0` gives `n·α + n·M·β + n·M·γ`, which is Doubling, and `k = n` gives `2n·α + 2(N-1)/N·M·β` with no reduction term, which is HD. `Cost()` also charges the M2 staging term, `4M/B_hbm` at `k = 0` with more than one rank and `2M/B_hbm` at `k = n` or on a single rank, which an endpoint assertion must include or subtract. In the all-reduction accounting the `k = n` reduction is `(N-1)/N·M·γ` rather than zero, so a `Cost(n)` assertion must use the explicit figure.

```text
cost of one notch up in k:        + α
bandwidth saved:                  (n-k-1) · M/2^(k+1) · β      (zero at k = n-1)
reduction saved (explicit term):  (n-k+1) · M/2^(k+1) · γ
staging saved (k = 0 only):       2M / B_hbm
```

`dΞ/dk` vanishes at `k* = n - 2 + 1/ln 2 ≈ n - 0.557`, so the Pareto set is `k = 0 .. n-1` and below `k = n-1` the family degrades relatively quickly. Round count is `O(log N)` while transfer volume moves from `O(M log N)` toward `O(M)` as `k` varies, so the family must not be written unconditionally as `O(M)`. `k = n−1` and `k = n` have equal transfer volume, but the latter uses one more round and lowers the temporary multiple from 2 to 1, so equal volume does not imply equal completion time.

For `N = 8`, and like-for-like against the classical methods (one batch of `M` bytes evenly divided, commutative reduction, no hierarchy or pipelining):

| k | Rounds | Sent | All reduction | Explicit reduction | Temporary |
|---|---|---|---|---|---|
| 0 | 3 | 3M | 3M | 3M | 2M |
| 1 | 4 | 2M | 1.5M | 1.0M | 2M |
| 2 | 5 | 1.75M | 1.0M | 0.25M | 2M |
| 3 | 6 | 1.75M | 0.875M | 0 | M |

| Algorithm | Rounds | Per-rank sent | Per-rank reduction |
|---|---|---|---|
| Doubling | `n` | `nM` | `nM` |
| HD | `2n` | `2(1−1/N)M` | `(1−1/N)M` |
| Standard two-phase Ring | `2(N−1)` | `2(1−1/N)M` | `(1−1/N)M` |
| HDD(k) | `n+k` | `[2(1−2⁻ᵏ)+(n−k)2⁻ᵏ]M` | `[(1−2⁻ᵏ)+(n−k)2⁻ᵏ]M` |

A real product may add chunking, pipelining or hierarchy, so its internal task count need not match, and even at equal bytes path conflicts and scheduling cost differ: **a theoretical table cannot produce a performance ranking on the target platform**.

## Test Plan

The Checker simulation and the CPU UT are done in the development prototype, which is not yet part of the upstream repository, so neither is reproducible from it today. Everything else in this section is a commitment of this RFC rather than existing coverage.

| Item | Status |
|---|---|
| Checker simulation, 115 configuration and payload points | **Complete**, summarized below |
| UT, `test/ut/hdd_k/`, run by `bash build.sh -u --experimental` or standalone CMake | **Complete in the prototype, not yet upstream.** Three CTest entries reporting 721 AllReduce cases and 192 execution-mode cases; compiles the production template against CPU transfer stubs, so it needs neither CANN nor NPU hardware. Delivered with the code PRs and still gates Phase 2 |
| ST, proposed `test/st/algorithm/testcase/all_reduce_testcase_hdd_k.cc` | **Not started.** Delivered with the code PRs; gates Phase 2 |
| On-board verification | **Not started.** Needs target hardware and a frozen B0 |
| Baselines, test matrix, data construction, result recording | Specified in the companion evaluation report; the test team confirms and freezes them |

Both paths follow the convention of RFC 0001 (ST testcase under `test/st/algorithm/testcase/`) and RFC 0003 (UT under `test/ut/<module>/`). The UT path exists in the prototype; the ST path is proposed and not yet created.

### Completed: Checker simulation validation

115 rows on Checker: 5 configurations by 23 payload sizes (1 KB to 4 GB), every candidate `k`. Relative conclusions only; absolute times are in the evaluation report and the model parameters are in the template source. Configurations: `N = 4` and `N = 8` intra-pod (4 and 8 servers, 1 device each), `N = 16` and `N = 32` inter-pod (2 and 4 pods of 8 servers), `N = 64` intra-pod (1 pod of 64 servers). Every candidate `k` was timed at every payload and the optimum is the fastest measured time, not a cost-model selection. A bracket is the last payload at which the old `k` was still fastest and the first at which the new one was.

| Configuration | Where each `k` is optimal | Switch brackets |
|---|---|---|
| `N = 4` | 0 to 2 MB; 1 at 4 to 8 MB; 2 from 16 MB | 2 to 4 MB, 8 to 16 MB |
| `N = 8` | 0 to 1 MB; 1 at 2 to 4 MB; 2 at 8 to 16 MB; 3 from 32 MB | 1 to 2 MB, 4 to 8 MB, 16 to 32 MB |
| `N = 16` | 0 to 256 KB; 1 at 512 KB to 1 MB; 2 at 2 MB; 3 at 4 to 8 MB; 4 from 16 MB | 256 to 512 KB, 1 to 2 MB, 2 to 4 MB, 8 to 16 MB |
| `N = 32` | 0 to 256 KB; 1 at 512 KB; 2 at 1 MB; **4** at 2 to 16 MB; 5 from 32 MB | 256 to 512 KB, 512 KB to 1 MB, **1 to 2 MB (k jumps 2 to 4)**, 16 to 32 MB |
| `N = 64` | 0 to 512 KB; 1 at 1 MB; 2 at 2 MB; 3 at 4 to 8 MB; 4 at 16 to 32 MB; 5 at 64 to 128 MB; 6 from 256 MB | 512 KB to 1 MB, 1 to 2 MB, 2 to 4 MB, 8 to 16 MB, 32 to 64 MB, 128 to 256 MB |

1. **The intermediate members carry value.** Some `0 < k < n` wins on **25 of 115 rows**. Against the stronger baseline of a perfect two-way choice between Doubling and HD by size, the maximum additional gain is 8.9% (`N = 4`, 4 MB), 9.0% (`N = 8`, 4 MB), 11.6% (`N = 16`, 1 MB), 11.3% (`N = 32`, 512 KB) and **21.6%** (`N = 64`, 2 MB). Against always using Doubling the optimum is up to 73 to 81% faster at large payloads for `N ≥ 16`, and 37 to 50% for `N = 4` and `N = 8`; against always using HD, up to 49 to 51% faster at small payloads, that being the gap between the endpoints themselves.
2. **`Ξ(n-1) = Ξ(n)` is visible in measurement.** At the payload where the two come closest the gap is 0.05% to 2.30% in every configuration, being 2.30%, 1.10%, 0.10%, 0.05% and 0.21% at `N = 4`, `8`, `16`, `32` and `64`, and taken uniformly at the last payload where `k = n-1` still wins it tightens monotonically with `N` over the three link-uniform configurations: 2.64% at `N = 4`, 1.28% at `N = 8` and 0.21% at `N = 64`. They move the same bytes, and the difference is one round of `α` against `S·γ/N` of arithmetic in the all-reduction accounting, which is the ratio the trend follows. `N = 16` and `N = 32` are left out of this comparison because they are inter-pod, where a different `β` rather than `N` would account for part of the change; their values, 0.66% and 0.35%, sit in the same sequence. For `N = 64` the bracket coincides with the 256 MB batching step in point 4, so the first payload at which `k = n` wins is not comparable there.
3. **A closed-form ladder already fails inside the working range.** At `N = 32` the optimum jumps from `k = 2` to `k = 4` and `k = 3` is never optimal, so the ladder gives the wrong answer while exhaustive evaluation is unaffected. This is the measured basis for M3.
4. **The CCL-buffer batching effect is observable and matches M1.** The ratio `t[k=n-1] / t[k=n]` jumps at exactly 256 MB in all five configurations (for `N = 64`, from 0.998 to 1.107) and partly relaxes at 512 MB, consistent with `k < n` needing two payloads and batching at half the payload of `k = n`. This is the measured basis for Open Issue 1.

The closed form `S*_(n-1) = N·α/γ`, in the all-reduction accounting and evaluated at the `α` and `γ` presets in the template source (M5), lands within one octave below the measured bracket for the three link-uniform configurations and overshoots for the two inter-pod ones, as its single-uniform-link assumption predicts, which is a further reason the cost function must distinguish links. The bracket geometric mean divided by `N` is constant across the three link-uniform configurations and constant across the two inter-pod ones, in a ratio of exactly 4, which confirms the `S* ∝ N·α/γ` scaling, in that same all-reduction accounting, on the uniform set and quantifies the overshoot on the other. These are simulation conclusions and do not replace on-board data; the parameters and utilization table are uncalibrated Checker presets. The staging change in M2 and M3 postdates the `N = 4`, `8`, `16` and `32` runs; only `N = 64` was re-measured after it. The term cancels in the difference between two candidates with `k ≥ 1`, but not in a ratio and not in an absolute time, so only one kind of conclusion is protected. Switch brackets are decided by the sign of a difference and are unaffected above `k = 1`, which the re-measurement confirms directly: at `N = 64` the measured optimum is the same `k` at all 23 payloads before and after it, so the `N = 32` skipped candidate that M3 and Alternative 4 rest on is not at risk. Every percentage in points 1, 2 and 4 is a ratio and is not protected: in the four un-re-measured rows the point 2 gaps, the point 4 batching ratios and the point 1 gains against both endpoints are all in the old staging regime, as are the `k = 0` to `k = 1` brackets. For scale, re-measuring `N = 64` moved its point 2 gap from 0.19% to 0.21%, its 256 MB ratio from 1.098 to 1.107 and its gain against always-Doubling from 70.3% to 72.9%, while leaving every bracket and the 51.4% endpoint gap unchanged.

### Implemented in the prototype: UT

Implemented under `test/ut/hdd_k/` in the development prototype, so it is not reproducible from the upstream repository until the code PRs land. The template and executor build against SDK and framework stubs, so the suite does not validate CANN API compatibility, the real HCOMM transport or hardware performance, and the execution-mode cases set their flags during CPU expansion rather than exercising graph capture and replay or real symmetric-memory windows. The required coverage is below; mapping each case onto the suite as it stands belongs to the implementation PR review rather than to this RFC:

- **Selection**: brute-force reference for `n = 1..6` over a log-spaced sweep; ties retain the smaller `k`; `CalcCostCoeff` covered separately at both levels, since the two cost paths are independent and no cross-equality between them is assertable: the executor entry point returns nothing when disabled and rejects non-power-of-two rank counts, and the template level rejects non-power-of-two rank counts and an empty port list; and `Cost(0)` and `Cost(n)` asserted against the analytic Doubling and HD endpoints, the HD endpoint being the discriminating one since `k = 0` has no Halving phase.
- **Batching**: `r(k)` and the tail remainder; `HCCL_MIN_SLICE_ALIGN` rounding; zero capacity rejected; and the staging check at the buffer boundary for `k < n`. A case asserting that a candidate whose capacity rounds to zero is skipped rather than clamped belongs with the batching-aware selector, since selection does not see the buffer today and the exclude-or-clamp choice is undecided (Open Issue 1).
- **Environment parsing**: valid; empty; leading space; trailing garbage; out of `int` range; negative; `k` outside `[0, n]` warns and falls back; negative pod dimension warns and uses `3`; a valid `k` override suppresses pod-dimension consultation.
- **CCL-alias paths**: the result cases that call the template directly with an aliased CCL buffer, which exercise the paths M2 reserves for the UT and do not describe supported executor inputs.
- **Schedule invariants**: partner equals list position `^ 2^d`; the distance at step `s` is exactly `1 << s`, hence single-bit by construction; `[lo, hi)` stays power-of-two and aligned; emitted ranges contiguous; the range closes to `[0, N)`.

### To be delivered: ST

Required cases, none of which exist today:

- `rankSize` of 1, 2, 4, 8, 16, where `rankSize = 1` exercises the local-copy path and non-power-of-two must fail over cleanly rather than crash.
- `k` of `0`, `1`, `n-1`, `n` by override plus automatic selection, and the smallest payload at every rank count so the first round is exercised everywhere.
- Element counts divisible and non-divisible by `N` so the remainder chunk runs, and `q < N` so the zero-length-chunk convention is exercised rather than assumed.
- Payloads below, at and above one batch capacity, so the multi-batch path and the short final batch both run.
- In-place and out-of-place, plus rejection with `HCCL_E_PARA` of any overlap between the user payload ranges and the CCL workspace, including exact aliases and shifted CCL views, asserted to happen before any copy or communication is queued.
- FP16, BF16, FP32, INT32 with SUM, MAX, MIN; `PROD`, `INT64`, `UINT64` and `FP64` are excluded by attributes, and the exclusion is asserted rather than assumed.
- `HCCL_ALGO` interaction, and regression with `HCCL_EXPERIMENTAL_HDD_K` unset.
- Deterministic mode: if the effective deterministic mode is non-disabled before selector model construction, the candidate is dropped by `FilterByTopoAndCalibrate` when `CalcCostCoeff` returns no coefficients. Verify this also holds with an explicit positive-priority `HCCL_ALGO` request and while `opPriorityCheck` is forced.

### To be delivered: on-board verification

Payload sweep per rank count, recording the selected `k` against HD and Doubling, switch points reported as brackets and checked against prediction, powers of two only. Determinism characterization records that identical input with identical `k` gives bit-identical output and a different `k` a documented difference; this is a record of behaviour, not a pass or fail on invariance, and it is the groundwork for the dedicated numerical reproducibility validation that any later support for deterministic execution would require.

**Detection signatures**, for confirming the algorithm is running, expressed for a batch payload of `M` bytes: `n + k` rounds; transfer sizes falling `M/2`, `M/4` to `M/2^k`, then a plateau of `n - k` rounds at `M/2^k`, then the mirrored rise; every partner differing in exactly one bit; one contiguous byte range per transfer, starting at `g · M/2^k` where `g` is the index of the chunk group the rank holds. For `k = 0`, the descending and rising portions are empty and the `n`-round plateau is at `M`; for `k = n`, the plateau is empty. Across a sweep the plateau shrinks from `n` to one for `k < n`, which neither endpoint can do, since HD falls then rises with no plateau and Doubling is flat. Logs carry `InsV2AllReduceHDDKExecutor`, `InsTempAllReduceHDDK`, `n` and `k` in resource logs, and per-candidate cost with the selection or override record at debug level.

The baseline system (product default B0, fixed-`k` controls B1 and B2, a classical comparison B3, and the offline per-case optimum B4 as a selection ceiling), the full test matrix, the data-construction rules and the result-recording and baseline-change rules are specified in the companion evaluation report, which the test team confirms and freezes before the implementation is finalized. Phase 2 entry requires that freeze.

## Risk Assessment

Ordered by severity, with hang and wrong-result risks first: for a collective they dominate, since a performance miss costs time while a liveness or correctness failure costs the job. Items whose fix is tracked elsewhere reference the Open Issue rather than restating it.

| Risk | Severity | Impact | Mitigation |
|---|---|---|---|
| **Forced algorithm priority.** When the gate is on, `opPriorityCheck` returns `true` for the HDD(k) candidate if it survives `FilterByTopoAndCalibrate`; the selector then ignores coefficient values for ranking, so an admitted eligible AllReduce takes HDD(k) irrespective of whether it is faster, unless an explicit `HCCL_ALGO` preference or another priority candidate changes the outcome | High, operational | Enabling the variable changes behaviour for power-of-two, single-level AllReduce candidates that pass selector filtering, including sizes where HDD(k) loses to the product default; the discrepancy is invisible outside a debug log. The deterministic-mode filter is not bypassed: an empty result from `CalcCostCoeff` drops the candidate before priority is applied when deterministic mode is set before model construction | Included only with `--experimental`; inside that build, the internal `hddKEnabled` constant and default-off runtime variable must also enable it. It is not safe to leave the runtime variable enabled in production. Phase 3 entry requires coefficients to drive selection, and Open Issue 6 decides whether forced priority is then removed |
| **Blocking send deadlocks the schedule**, since both partners send before either receives in the Halving and Doubling phases | High, liveness | Hang at the first round, not a degradation | Stated as an invariant in M2; ST runs every `k` including both endpoints at the smallest payload on every rank count, so the first round is exercised everywhere |
| **`d` not a single bit**, which the bit test `(r & d) == 0` relies on | High, wrong result | Silently wrong sums with no error raised | `d` is `1U << step`, so single-bit by construction; there is no assertion today, leaving this latent under any generalization of `d`. UT pins the construction; adding a runtime assertion is a follow-up |
| **Send-data lifetime, receive visibility and staging reuse.** AR receives into staging while sending from the work region, and the work region is reused across batches | High, wrong result | Partner data read before the transfer completes, or a region rewritten while in flight, corrupts partial sums. The correctness argument covers pairing only and explicitly not this | AR-path completion semantics reviewed as a separate item before Phase 2; ST covers multi-batch so work-region reuse is exercised; UT asserts the range invariants that make the overlap visible |
| **Zero-length chunks when `q < N`**, where the empty-message, notify and empty-reduction conventions are unspecified | High, liveness or wrong result | Hang or an omitted contribution at small element counts, a regime real callers hit | The convention is a Phase 2 entry condition (Open Issue 9); ST covers `N−1`, `N`, `N+1` elements and `q < N` |
| **Divergent environment settings or build products across ranks** | High, liveness | Deadlock, since round counts differ. A rank built without `--experimental` does not register the algorithm and falls back, so a mixed fleet deadlocks even with identical variable settings | Documented requirement for both; a collective consistency check is Open Issue 5 |
| **Payload-dependent reduction order** | Medium, reproducibility | Not batch-invariant: the bitwise result changes with payload size, breaking workloads that assume reproducibility | If the effective deterministic mode is non-disabled before selector model construction, `CalcCostCoeff` returns no coefficients during `FilterByTopoAndCalibrate` and the candidate is dropped before `opPriorityCheck`, including when `HCCL_ALGO` gives it positive priority. Forced priority bypasses coefficient values for ranking, not this admission check. A deterministic-mode change after model construction is not covered (Open Issue 6); for that case the only control is operational, leaving the variable unset on every rank, and the ordering itself is asserted in code while the ST case that would verify it is not delivered. `HCCL_HDD_K_OVERRIDE` serves reproducible performance evaluation and is not a bitwise-reproducibility control; stated in Compatibility |
| **Selection evaluated at a payload never transferred.** `k` comes from `param.inputSize` and is reused for every batch including the short tail | Medium, performance | Wrong `k` above one batch capacity, and a tail batch running a `k` chosen for the full input. Measured as the 256 MB discontinuity | No control in place: the single-batch limit is a property of the cost model, not an enforced bound, and multi-batch execution is reachable in Phase 1. `HCCL_HDD_K_OVERRIDE` is the only workaround today; the fix is Open Issue 1 |
| **Utilization table rounds down without interpolation** | Medium, performance and stability | Cost-curve jumps at table steps, so near-tie candidates can flip between adjacent sizes or between runs, compounding the reproducibility risk | Evaluate only at the payloads used; report switch points as brackets; apply a stable-selection margin before treating a small model difference as a gain |
| **Uncalibrated Checker presets** | Medium, performance | A platform that behaves differently selects the wrong `k`; with an uneven tail chunk the `S >> (d+1)` message-size assumption is also wrong | Parameters move behind the platform descriptor; `HCCL_HDD_K_OVERRIDE` as escape hatch; selection degrades to the best available estimate rather than failing (Open Issue 3) |
| **Two batch payloads of scratch for `k < n`** | Medium, performance | Every intermediate member runs at half the batch payload, so with a small buffer only HD is sensible at large payloads | Batching-aware selection would select `k = n` there, but that is Open Issue 1 and not implemented; UT on buffer capacity, ST with a payload above capacity |

Every mitigation above that names UT or ST is a **commitment, not a control in place**: the ST does not exist and the UT lives in the prototype rather than the repository (see the Test Plan status table). Until they are delivered, the active controls are: build inclusion only with `--experimental`; the internal `hddKEnabled` compile-time gate and default-off runtime variable; the deterministic-mode check in `CalcCostCoeff`, which drops the candidate before priority when the effective mode is non-disabled at selector model-construction time; the in-code parameter and capacity checks; and `HCCL_HDD_K_OVERRIDE`.

**Accepted limitations, enforced rather than mitigated**, listed so they are not mistaken for open risks: power-of-two rank counts only (`topoCustomCheck`, repeated in `CalcCostCoeff`); a single physical topology level with no hierarchical schedule (enforced at topology matching); PCIe channels and PCIe-mixed topologies, rejected at the selector and again in the template (Open Issue 12); `algoTypes = {AlgoType::NHR}` misdescribing the algorithm in selector-facing metadata (Open Issue 7); and the AICPU single main thread, so no intra-rank overlap beyond what the fabric provides. ST must confirm the first two fail over cleanly rather than crash.

## Alternative Solutions

1. **Leave `k` fixed at `n`.** Collapses to HD, coefficients already correct, scratch stays at one batch payload. Rejected: `Ξ(n-1) = Ξ(n)` makes HD the wrong default below the crossover, and the intermediate members are unreachable any other way.
2. **Fix the selector coefficients now.** Rejected: they depend on calibrated `α`, `β`, `γ`, and the presets are unconfirmed Checker values; replacing a known-biased constant with an unvalidated formula makes behaviour harder to reason about.
3. **Make selection buffer-aware now.** The right eventual change, listed as future work. Rejected here because the scratch multiple differs at the endpoint, making the objective discontinuous there, and the validation data across buffer sizes does not yet exist.
4. **A closed-form ladder instead of all `n + 1` candidates.** Cheaper per call. Rejected: the candidate set is not uniform, and the Checker data already contains a skipped candidate at `N = 32` where the ladder gives the wrong answer. Retained as documentation and self-check.
5. **Re-select `k` per batch, including the tail.** Rejected in that form: the scratch multiple divides the CCL buffer before any batch runs, so switching between `k = n` and `k < n` would require re-partitioning mid-operation. The implementable version is Open Issue 1.
6. **Drop `HCCL_HDD_K_OVERRIDE` once selection is automatic.** Rejected: it is the only way to pin a schedule for debugging, reproduce a reported measurement and supply a known `k` for the detection signatures, and it is the fallback when presets are wrong on an uncharacterized platform. It is not a bitwise-reproducibility control.
7. **Add an `HDDK` token to `ParseAlgName`.** Technically the correct fix for the metadata, but rejected for this change because `ParseAlgName` is under `src/`, which the contribution guide gates behind an explicit impact statement and Committer review; the workaround keeps this RFC's code inside `experimental/`.

## Open Issues

1. **Batching-aware cost function.** Selection uses `param.inputSize` and ignores that `k < n` runs at half the batch payload, so the objective is wrong once the operation exceeds one batch. The fix evaluates each candidate against its own capacity `c(k) = B_ccl / m(k)` and the resulting batch count. The same gap reaches the bandwidth model, which queries the utilization table at a message length never actually transferred, and it requires deciding whether a candidate whose capacity rounds to zero is excluded or clamped.
2. **Unpinning `CalcCostCoeff`**, which requires hardware measurement to calibrate the coefficients.
3. **Calibration of the presets and the utilization table**, including where calibrated values come from and how they are versioned per platform.
4. **Per-platform default for `HCCL_HDD_K_POD_DIMENSIONS`.** The default `3` classifies dimensions 3, 4 and 5 as inter-pod for a 64-rank intra-pod communicator where they are in fact intra-pod, and the Checker data for that configuration is closer to link-uniform behaviour. A wrong boundary misprices every candidate at once, so whether the value should come from the platform descriptor is open.
5. **Cross-rank consistency of the environment settings and of the `--experimental` build product**, currently a documentation requirement. Whether it becomes a collective check at communicator initialization, and whether that belongs in the executor or the runtime gate, is undecided.
6. **Priority behaviour.** Once coefficients are aligned with the executed `k`, decide whether the priority override remains or the algorithm competes on coefficients alone. The current ordering is established: `FilterByTopoAndCalibrate` calls `CalcCostCoeff` before `opPriorityCheck`, including for candidates with positive `HCCL_ALGO` priority. An empty result drops the candidate before priority is applied; `opPriorityCheck` can prioritize only candidates admitted to the model. The deterministic-mode exclusion therefore works when the effective mode is set before selector model construction. What remains open is whether forced priority should be retained after Phase 3.
7. **`ParseAlgName` has no `HDDK` token**, so attributes set `algoTypes = {AlgoType::NHR}`. Adding one modifies `src/` and needs the justification and Committer review the contribution guide requires.
8. **Datatype and operator coverage.** `PROD`, `INT64`, `UINT64` and `FP64` are excluded by attributes; which can be supported, and at what cost in the local-reduction path, is unassessed.
9. **Empty-range convention for `q < N`**: whether an empty message is sent, whether a matching notify is required, and whether an empty reduction is permitted. A Phase 2 entry condition.
10. **Consumers of the reduce-scatter intermediate result.** The bit-reversal property is confirmed against the implementation: `RunHalving` selects the retained half with `(myRankIdx_ & distance) == 0` at `distance = 1 << step`, which for `N = 4`, `k = 2` gives positions 0, 1, 2, 3 owning chunks 0, 2, 1, 3. What remains open is whether a fused communication and computation consumer needs contiguous ownership instead, which would fix the dimension and chunk-bit orders and change the schedule.
11. **Whether the code ever leaves `experimental/`.** There are three distinct layers: `--experimental` controls whether the code is included in the build; `hddKEnabled` is the internal compile-time source gate; and `HCCL_EXPERIMENTAL_HDD_K` is the runtime gate. Phases 1 and 2 retain the same build-inclusion and runtime model, differing in entry conditions rather than in the user-facing switch; Compatibility Considerations states the gating normatively. Whether a later phase moves the code under `src/` is undecided; the answer determines whether the Open Issue 7 workaround can be dropped and whether the experimental-directory rollback requirement still applies.
12. **PCIe support.** PCIe channels and PCIe-mixed topologies are rejected today: `isSupportLevel0PcieMix` is `false`, `CalcCostCoeff` rejects any topology flagged `level0PcieMix`, and the template returns `HCCL_E_NOT_SUPPORT` if a selected channel uses PCIe. Support needs read exchanges and the buffer preparation they require, so it cannot be implemented or validated before physical NPU hardware is available.
13. **Direct access to peer user buffers through symmetric memory.** Staging is kept in the CCL buffer in every mode, so a rank never reads or writes a peer's user buffer. Doing so would remove the staging copies M2 charges and with them the whole staging term in M3's `Cost()`, which is the only term that moves the `k = 0` to `k = 1` boundary; `k` would then be chosen on rounds, transfer and explicit reduction alone, and the scratch multiple in M1 would fall to one for every `k < n`. Like Open Issue 12 this needs physical NPU hardware to implement and validate.

---

## Review Notes

See discussion on [cann/hccl#4373](https://gitcode.com/cann/hccl/pull/4373) and [cann/hccl#4738](https://gitcode.com/cann/hccl/pull/4738).
