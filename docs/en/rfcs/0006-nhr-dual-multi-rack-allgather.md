# RFC 0006 Multi-rack NHR_DUAL AllGather within a 950DT superpod

<!-- markdownlint-configure-file {"MD013": {"tables": false}} -->

- Start Date: 2026-12-08
- RFC PR Number: [#4626][rfc-pr]
- Related Issue: [Requirement #1137][requirement]

[简体中文](../../zh/rfcs/0006-nhr-dual-multi-rack-allgather.md) | English

---

## Summary

Add NHR_DUAL, an AICPU AllGather algorithm for multiple racks within an Ascend
950DT superpod, under `experimental/ops/all_gather/nhr_dual/`. Split data into X
and Y. In the first phase, run intra-rack NHR for X concurrently with inter-rack
NHR for Y. In the second phase, exchange the dimensions. Each direction
preserves native NHR's weighted dual-die channels: 6:2 port weights correspond
to a 3:1 data split. Full-domain communication then runs intra-node MeshConcur;
a communicator with one rank per node runs only NHR_DUAL.

The design supports 2–16 logical racks with eight nodes per rack, rack-ordered
ranks, and UB communication within one superpod. It uses the existing
experimental build entry and a runtime switch. Channel capability probing
preserves native candidates when the requirements are not met. The goal is to
improve large-message bandwidth while preserving AllGather semantics and useful
payload volume. Benefits depend on message size, memory mode, and contention on
shared links.

## Background and Motivation

Native MeshConcur+NHR and SoleNHR provide intra-node and cross-node AllGather.
In a multi-rack deployment, intra-rack cross-node traffic and inter-rack traffic
can share NPU ports and parts of the physical path while traversing different
switch egresses with different available bandwidth. More threads alone do not
ensure useful concurrent progress on these paths.

NHR_DUAL assigns opposite dimension orders to two portions of the data, so each
phase contains both intra-rack and inter-rack communication. Synchronization
preserves dependencies between phases. The intra-node rank dimension is
completed after both cross-node dimensions. The target is large-message
AllGather within an Ascend 950DT superpod; the two paths are not assumed to have
independent, additive bandwidth.

Cross-superpod communication, RoCE, automatic rack discovery, and recovery from
failures during execution are outside this proposal.

## Terminology

| Term or symbol | Meaning |
| --- | --- |
| rank | A communicator participant; each participating NPU has one rank in the hardware tests below |
| NHR | The reused native AllGather algorithm, gathering data through distance-based steps and slice sets |
| UB | Intra-superpod protocol family; this design uses `UB_CTP` and permits `UB_MEM` within a node |
| Die and channel | A die partitions device communication resources; a channel serves a peer, with data partitioned by die and port weights |
| Logical rack | Eight consecutive nodes in rank order; deployment must map each group to one physical rack |
| R, S, N | Rack count, nodes per rack, and node count; `S = 8`, `N = R × S` |
| q, P | Participating ranks per node and communicator size; `P = N × q` |
| M, O | Input and complete output bytes per rank; `O = P × M` |
| X, Y | Two portions of each channel's data range, split at an element boundary |
| C | Number of channels selected by native NHR for each required peer |
| Same-device communicator | One NPU with the same local index from each node, giving one rank per node |
| CCL buffer | HCCL's internal communication staging buffer |
| Default and symmetric-memory modes | Benchmark modes without and with `-m 1`, respectively |
| MiB, GiB, GB/s | 2^20 bytes, 2^30 bytes, and 10^9 bytes per second, respectively |

## Architecture and Interface Contract

### Overall Architecture

Reuse existing algorithm registration, topology matching, cost modeling,
resource management, and AICPU execution. The experimental implementation
follows `selector` and `algorithm/{executor,template}` and uses the
`ops_hccl_experimental` namespace.

```mermaid
flowchart TD
    API[Existing AllGather API] --> SELECT[Existing selection framework]
    SELECT --> PROBE[NHR_DUAL switch, topology, and resource-description probe]
    PROBE -->|Requirements not met| NATIVE[Continue selecting native candidates]
    PROBE -->|Requirements and message threshold met| EXEC[Experimental executor]
    EXEC -->|Multiple ranks per node| SEQ[Sequence]
    EXEC -->|One rank per node| SOLE[Sole]
    SEQ --> DUAL[Two NHR_DUAL phases]
    SOLE --> DUAL
    DUAL -->|Sequence| MESH[Intra-node MeshConcur]
    DUAL -->|Sole| DONE[Complete]
    MESH --> DONE
```

Sequence registers as `AicpuAllGatherSequenceMeshConcurNHRDual`, uses
`TopoMatchTwoLevel`, and runs NHR_DUAL before MeshConcur. Sole registers as
`AicpuAllGatherSoleNHRDual`, uses `TopoMatchOneLevel`, and runs only NHR_DUAL.
Both reuse the same experimental template.

### External Interfaces

Reuse the existing AllGather API and preserve input, output, and user-rank
ordering semantics. No public algorithm enum or `HCCL_ALGO` parser token is
added. Data types follow native AICPU AllGather support; the algorithm is not
restricted to FP32.

Prepare dependencies according to the [source build guide](../build/build.md),
then run from the repository root:

```bash
bash build.sh --full --experimental
```

Set identical configuration on every rank before communicator creation:

```bash
export HCCL_OP_EXPANSION_MODE=AICPU_TS
unset HCCL_ALGO
export HCCL_EXPERIMENTAL_NHR_DUAL=true
```

Only the exact string `true` enables the runtime switch. An unset variable or
any other value disables it. All ranks must use identical build artifacts and
configure the switch before communicator creation and cost-model initialization.
Changing the environment does not dynamically switch an existing communicator.

The message-size threshold for automatic selection is:

```text
O / N > 8MiB
equivalently, q × M > 8MiB
```

O is the complete output on one NPU, and N is the participating node count. With
eight ranks per node, the threshold means more than 1MiB of input per rank; with
one rank per node, more than 8MiB of input per rank. Equality does not give
NHR_DUAL priority. The threshold uses `opCustomCheck` and `opPriorityCheck`.
Generic tuning or executor-selection paths may relax soft selection conditions,
so the threshold is not a communication-correctness boundary.

### Dependency Interfaces

| Dependency | Purpose and boundary |
| --- | --- |
| `AlgAttrsRegistry`, executor registration, cost model | Register candidates, check applicability, and estimate cost |
| `TopoMatchTwoLevel`, `TopoMatchOneLevel` | Reuse existing topology hierarchies |
| `InsTempAllGatherNHR::CalcRes` | Delegate channel selection for required peers to native NHR |
| `HcclRankGraphGetEndpointInfo` | Query local endpoint die IDs and bandwidth weights through existing dynamic loading |
| `InsTempAllGatherMesh1D1DZAxisDetour` | Reuse intra-node MeshConcur |
| Existing transfer and notify wrappers | Perform local copies, remote transfers, and thread synchronization |

HCCL and HCOMM remain decoupled through existing dynamically loaded interfaces.
No private HCOMM header or cross-repository compile-time dependency is
introduced. Topology and endpoint queries run during resource preparation;
transfers use existing data-plane interfaces.

## Impact Analysis

- Performance: communication in both dimensions can progress concurrently;
  synchronization, shared-link contention, and local copies still affect the
  benefit.
- Thread resources: the NHR_DUAL template reserves 4C threads per participating
  NPU, including the main thread. There are 2C communication threads and 2C
  output-copy threads. With two channels, this is eight threads: one main thread
  and seven subthreads. These are template requests, not measured machine-wide
  or framework totals.
- Resource reuse: Sequence sizes its shared thread pool and notifies using the
  maximum of MeshConcur and NHR_DUAL requirements, rather than adding their
  requirements.
- Buffers: default mode uses CCL-sized batches; symmetric-memory mode reuses
  output for remote access and retains required input copies.
- Initialization: candidate resource descriptions are probed and cached with the
  cost model. The full capability probe is not repeated for every communication
  call.
- Build and release: implementation is included only in `--experimental` builds.
  No algorithm-specific build switch, public selection change, or native NHR
  implementation change is required.

## Compatibility Considerations

Without the experimental build or runtime switch, existing selection behavior is
preserved. When enabled, topology, protocol, dual-die capabilities, and
configuration must satisfy consistent applicability conditions across all ranks.
No new cross-rank capability negotiation protocol is introduced.

The native full-domain baseline uses the following configuration. For a
same-device communicator, replace the last line with `allgather:sole{nhr}`.

```bash
export HCCL_OP_EXPANSION_MODE=AICPU_TS
export HCCL_EXPERIMENTAL_NHR_DUAL=false
export HCCL_ALGO="allgather:sequence{meshconcur,nhr}"
```

Capability fallback occurs before selection; the framework continues selecting
native candidates. Actual resource-allocation failures, communication timeouts,
or link failures during execution follow existing error handling and do not
switch algorithms mid-operation. Validation has covered HCOMM 9.2.0 and 9.3.0;
no new HCOMM interface is required. Initial adoption should use communicators
satisfying the deployment requirements, evaluate benefits by message size and
memory mode, and then decide whether to expand use.

## Detailed Design

### Selector and Capability Probe

The selector declares device type, topology requirements, and the message
threshold. It uses `DEV_TYPE_950`, then checks a single superpod and dual-die
channels to constrain the target 950DT scenario. The device enum alone is not
evidence of dual-die capability.

The experimental executor's `CalcCostCoeff` first matches topology and probes
resource descriptions through `CalcRes`. The probe generates requirements
without allocating communication channels, threads, or device memory and without
sending communication data. On failure, it returns an empty cost-coefficient
set, removing NHR_DUAL before priority-based exclusion while retaining native
candidates.

Another operation may initialize the cost model, so the probe constructs
independent AllGather parameters. FP32 in these parameters serves
resource-description calculation only; execution uses the caller's data type.
After a successful probe, existing template cost interfaces are reused. The
two-direction overlap has not been separately calibrated in the cost model; the
experimental switch and message threshold control priority.

### Topology Grouping and Channel Selection

Each logical rack has eight nodes, and 2–16 racks are supported. Sequence
requires the same participating rank count on each node, greater than one,
subject to native MeshConcur capabilities. Sole requires one rank per node.
Ranks are consecutive in rack, node, and local-rank order. Each cross-node
subcommunicator has exactly one member per node. Its algorithm rank is `u = r ×
S + j`, where r is the rack coordinate and j is the node coordinate.

The single-superpod check uses existing RankGraph network-layer information and
requires one superpod partition covering every communicator rank. Rack grouping
still follows rank order and must match physical racks at deployment. Automatic
discovery can replace it when chassis topology information becomes available.

`RackStepInfo` records each step's send peer, receive peer, data half, and
source-slice index sets. For each required peer, a two-rank subcommunicator
delegates channel selection to native NHR's `CalcRes`, avoiding copied protocol
and topology branches. The returned descriptions receive only the required extra
checks:

1. Cross-node channels use `UB_CTP`; Sequence's MeshConcur channels may use
   `UB_CTP` or `UB_MEM`.
2. Local endpoint metadata covers two distinct dies, with nonzero bandwidth
   weights for each channel.
3. All required peers on a rank have consistent channel counts and
   channel-ordered die IDs and weights, ensuring consistent data partitions when
   forwarding.

Multiple channels may belong to one die. These checks run during resource
preparation; execution reuses the prepared channel metadata.

### Executors and Buffers

Sequence runs NHR_DUAL in the same-device subcommunicator, then MeshConcur for
intra-node propagation and final output placement. Sole runs NHR_DUAL directly.
`TemplateDataParams` carries buffers, slice sizes, and strides;
`TemplateResource` carries threads and channels. Both executors set
`repeatNum = 1` for the NHR_DUAL template. Sequence sets
`repeatNum = rankSizeLevel1_` for the
intra-node MeshConcur template, where `rankSizeLevel1_` is the number of members
in the same-device subcommunicator, equal to the number of participating servers.

Default mode determines batch size from CCL capacity, the scratch multiplier,
and element alignment. Each batch completes both NHR phases and any following
MeshConcur before advancing offsets. If CCL cannot hold one slice, execution
returns a parameter error with capacity, multiplier, and type size in the log.
Symmetric-memory mode stages communication in output, retaining input copies
when local input and destination placement differ.

### Template Execution and Synchronization

Native port-weight partitioning first determines each channel's range, then
splits it into X and Y at an element boundary. An odd extra element belongs to
Y, with the same rule for tail slices. With 6:2 weights, the two die channels
carry approximately three quarters and one quarter of the data; X and Y each
take approximately half within a channel.

Each channel has two communication threads, one per dimension. A local join at
the end of a phase precedes the next fork, making gathered data ready for
forwarding in the other dimension. Channels operate on disjoint ranges and may
progress independently. The template exit joins all communication and copy
threads before MeshConcur, subsequent operations, or CCL reuse. Phase joins use
a separate notify slot from the outer join.

### Final-Step Output and Concurrent Copies

When the template targets a separate user output buffer, remote direct access is
disabled, and the native NHR final-step read conditions hold, the last step of
each dimension in phase two reads remote data directly into final output. This
removes the corresponding CCL-to-output copy. At the same time, independent X
and Y copy threads transfer locally held slices. Local copies exclude final-step
receive slices, so their write ranges do not overlap with direct remote reads.

This optimization applies to eligible default Sole execution. Sequence keeps
NHR_DUAL output in CCL for MeshConcur and does not take this direct-output path;
symmetric-memory execution does not take it either. Thread reservation remains
uniform, with Sequence continuing to reuse its shared pool. Final reads retain
native transfer-completion notifications, and the template exit waits for remote
reads and local copies before buffer reuse.

## Algorithm Design

### Two Phases

Consider one batch in a same-device subcommunicator. Each rank contributes m
bytes; ignoring alignment, X and Y each contain m/2 bytes.

| Phase | Intra-rack NHR | Inter-rack NHR | Result |
| --- | --- | --- | --- |
| First | Gather X from S nodes in the rack | Gather Y at the same node coordinate across R racks | X covers its rack; Y covers that coordinate across racks |
| Second | Gather Y already collected across racks | Gather X already collected within each rack | Both X and Y cover N nodes |
| Intra-node | Sequence runs MeshConcur | No further cross-node phase | Complete the local-rank dimension; unnecessary for Sole |

Both cross-node phases use NHR. The first gathers concurrently along two
dimensions; the second exchanges dimensions and forwards data gathered in the
first. When final-step direct output is enabled, each half completes remote
reads alongside local copies, followed by the template-wide exit join.

### NHR Steps and Non-Power-of-Two Rack Counts

Within a rack, `S = 8` gives three steps at distances 4, 2, and 1. Across racks,
use `L = ceil(log2(R))` steps, with distance decreasing from `2^(L-1)` to 1.
Rack coordinate r sends to `(r+d) mod R` and receives from `(r-d) mod R`. At
distance d, the base slice count is `floor((R-1+d)/(2d))`, with native NHR
slice-index rules.

Inter-rack phase one carries one node coordinate; phase two expands each rack's
slices to all S node coordinates. Intra-rack phase two likewise expands to all R
racks. This supports rack counts such as 3 and 7 without padding virtual racks.

### Correctness

1. Channel ranges are disjoint and cover the source. X and Y split on element
   boundaries without losing tail data.
2. After phase one, X is complete along the node dimension and Y along the rack
   dimension.
3. Phase two propagates along the missing dimension, so both halves cover all `R
   × S` source ranks.
4. Phase synchronization makes forwarded data ready; final-step receives and
   local output copies cover disjoint, complete slice sets.
5. The exit join completes all output. Sequence then uses MeshConcur to complete
   the intra-node rank dimension.

AllGather transfers data without changing floating-point reduction order. Slice
indexing, strides, tails, empty partitions, and address coverage in both memory
modes still require validation.

### Communication Volume and Complexity

The table gives useful payload sent by one rank during NHR_DUAL; received
payload is equal. Assume equal source slices split evenly. Subsequent MeshConcur
traffic is considered separately.

| Phase | Intra-rack bytes sent | Inter-rack bytes sent |
| --- | ---: | ---: |
| First | (S-1)m/2 | (R-1)m/2 |
| Second | R(S-1)m/2 | S(R-1)m/2 |
| Both | (S-1)(R+1)m/2 | (R-1)(S+1)m/2 |

The sum is `(RS-1)m = (N-1)m`, equal to useful payload volume in native NHR
AllGather at the same scale. For actual X and Y sizes x and y, the two
directions carry `(S-1)(x+Ry)` and `(R-1)(y+Sx)`; the sum remains `(N-1)(x+y)`.
Protocol headers, notifies, and local copies are separate. Equal payload volume
does not imply equal traffic on every physical link.

Per channel, the intra-rack direction executes `2log2(S)` steps and the
inter-rack direction executes `2ceil(log2(R))` steps. Default-path staging grows
as `O(Nm)`, bounded per batch by CCL capacity; thread requirements grow as
`O(C)`. Symmetric-memory execution reuses user output. Ideal phase time is the
maximum of the two direction times, plus synchronization, unhidden local copies,
and subsequent MeshConcur costs.

## Test Plan

### Validation Matrix

| Area | Completed validation | Further acceptance scope |
| --- | --- | --- |
| Build and UT | Host and device builds; 51 related UT cases pass | Complete repository UT, ST, and CI |
| Steps and synchronization | UT covers 2, 3, and 16 racks, tails, two/four channels, final-copy overlap, and repeated-call reuse | More boundary messages and long runs |
| Current hardware implementation | 128-NPU full domain in both memory modes | Retest at more rack counts |
| Multiple racks | Existing hardware validation at 128, 192, 256, 512, and 768 NPUs | 16-rack hardware and full data-type matrix |
| Capability fallback | Consistent single-die or zero-weight injection on 768 ranks falls back and passes correctness checks | Protocol and channel-layout mismatch injection on hardware |
| Dependency compatibility | HCOMM 9.2.0 and 9.3.0 environments validated | Regression with subsequent versions |

Each case checks output data, actual selected algorithms, and loaded runtime
libraries. Scale coverage from different implementation stages does not replace
complete regression of the current design. Fallback injection changes
capability-query metadata while physical links remain usable; it does not
establish recovery from physical failures during execution.

### Current Performance Comparison

The configuration has two racks, eight nodes per rack, and eight NPUs per node;
FP32, 10 warmup iterations, 50 timed iterations, and CANN 9.2.2. The 128-NPU
full-domain baseline is native MeshConcur+NHR.
NHR_DUAL enables the experimental switch and clears `HCCL_ALGO`. Every
configuration passes data correctness and algorithm-selection checks across all
ranks.

Results below are from the timed phase on physical NPU0, logical device0, of the
first node in the first logical rack. Its full-domain rank is 0.
Bandwidth divides that NPU's complete output
bytes by elapsed time, using decimal GB/s. It is neither physical-link bandwidth
nor a cross-NPU average. Sizes are actual output sizes per NPU.

Full domain with 128 NPUs:

| Output per NPU | Default native | Default NHR_DUAL | Change | Symmetric native | Symmetric NHR_DUAL | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512MiB | 406.72 | 429.98 | +5.72% | 423.61 | 445.24 | +5.11% |
| 1GiB | 430.79 | 454.31 | +5.46% | 450.28 | 477.57 | +6.06% |
| 2GiB | 447.34 | 479.47 | +7.18% | 467.19 | 502.10 | +7.47% |
| 4GiB | 450.98 | 483.40 | +7.19% | 488.14 | 526.42 | +7.84% |
| 8GiB | 455.92 | 487.49 | +6.93% | 505.66 | 551.59 | +9.08% |

Percentages use unrounded bandwidth values. These results apply to this
configuration and do not establish improvement for every message or topology.
Further evaluation should cover rack counts, CCL capacities, data types, and
sustained performance stability.

### Threshold and Fallback Acceptance

Test messages below, equal to, and above `O / N = 8MiB`, with the switch off,
on, and with unsupported capabilities. In earlier 512-NPU symmetric-memory
testing, 512MiB complete output corresponded to `O / N = 8MiB` and showed
regressions, motivating the strict greater-than threshold. This empirical
threshold does not guarantee improvement for every larger message.

Inject single-die, zero-weight, or unsupported-protocol metadata consistently
across all ranks and verify that native candidates remain selectable and output
is correct. Also cover CCL capacity boundaries, non-power-of-two rack counts,
aligned tails, repeated calls, and all natively supported data types.

## Risk Assessment

| Risk | Handling and boundary |
| --- | --- |
| Logical and physical racks differ | Require rack-affinity rank ordering; adopt usable chassis topology interfaces later |
| Applicability differs across ranks | Require domain-wide consistency; no new capability negotiation |
| Small-message overhead or shared-link contention offsets gains | Retain threshold and switch; compare by scale and mode |
| Dual-die capability or layout is unsupported | Remove the candidate during resource-description probing |
| Final-output read and copy race | Disjoint slice sets, native completion notifications, and an all-thread exit join |
| Cost estimate omits overlap | Keep existing estimate without claiming globally optimal selection; calibrate with data |
| Native channel policy evolves | Delegate selection to native NHR and check only required capabilities locally |
| Allocation or communication fails during execution | Preserve framework error handling; no mid-operation switching |

## Alternative Solutions

| Alternative | Assessment |
| --- | --- |
| Keep native MeshConcur+NHR or SoleNHR | Lowest maintenance cost; default and fallback, without this dimension interleaving |
| Finish intra-rack AllGather, then inter-rack AllGather | Simple but serializes dimensions and cannot hide their durations |
| Adjust concurrency or data ratios only | Can be evaluated separately but does not express opposite dimension orders |
| Add a public capability-fallback interface | More general but expands public changes; existing cost probing suffices here |
| Automatically discover and group racks | More flexible but depends on an available topology interface |

## Open Issues

1. How to replace rank arithmetic and support different node counts per rack
   when usable HCOMM chassis information becomes available.
2. How to base algorithm selection on the cost model instead of a fixed
   message-size threshold.
3. Whether configurable X/Y ratios deliver stable gains,
   to be determined with more hardware scales.

[rfc-pr]: https://gitcode.com/cann/hccl/pull/4626
[requirement]: https://gitcode.com/cann/hccl/issues/1137
