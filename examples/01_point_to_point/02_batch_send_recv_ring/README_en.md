# Point-to-Point Communication - HcclBatchSendRecv (Ring)

## Sample Description

This sample demonstrates how to use the `HcclBatchSendRecv()` API to implement point-to-point communication in a ring topology. It covers the following functions:

- Call `aclrtGetDeviceCount()` to detect devices and query the number of available devices.
- Call `HcclGetRootInfo()` and use `rank 0` as the root rank to generate the rootinfo identifier.

  > The rootinfo identifier contains the device IP address and device ID. This information must be broadcast to all ranks in the cluster to initialize the communicator.

- In each thread, call `HcclCommInitRootInfo()` to initialize the communicator based on the rootinfo identifier.
- Call the `HcclBatchSendRecv()` API to send data to the next node while receiving data from the previous node, and display the result.

## Directory Structure

```text
├── main.cc                 # Sample source file
├── Makefile                # Compilation and build configuration file
└── batch_send_recv_ring    # Compiled executable file
```

## Environment Preparation

### Environment Requirements

This sample supports the following products in a single-server N-card configuration (N >= 2):

<!-- npu="960" id1 -->
- Ascend 960DT products
<!-- end id1 -->
- Ascend 950PR&950DT products
- Atlas A3 products
- Atlas A2 training products
- Atlas training products

### Setting Environment Variables

```bash
# Set CANN environment variables. The following uses the root user default installation path as an example.
source /usr/local/Ascend/cann/set_env.sh
```

## Compiling and Running the Sample

Run the following commands in the sample code directory:

```bash
make
make test
```

> Note: You can set the `HCCL_OP_EXPANSION_MODE` environment variable to configure the task orchestration expansion location of communication algorithms. For the supported ranges for different product models, see the usage instructions for this environment variable in the [Environment Variable List](https://hiascend.com/document/redirect/CannCommunityEnvRef).
>
> ```bash
> # Set the orchestration expansion location of communication algorithms to the AI CPU on the Device side. The Device side automatically selects the corresponding scheduler based on the hardware model.
> export HCCL_OP_EXPANSION_MODE=AI_CPU
> ```

## Sample Output

The `sendBuf` content on each node is initialized to the Device ID. Data is sent to the next node and received from the previous node. Therefore, each node receives the Device ID of the previous node.

```text
Found 8 NPU device(s) available
rankId: 0, output: [ 7 7 7 7 7 7 7 7 ]
rankId: 1, output: [ 0 0 0 0 0 0 0 0 ]
rankId: 2, output: [ 1 1 1 1 1 1 1 1 ]
rankId: 3, output: [ 2 2 2 2 2 2 2 2 ]
rankId: 4, output: [ 3 3 3 3 3 3 3 3 ]
rankId: 5, output: [ 4 4 4 4 4 4 4 4 ]
rankId: 6, output: [ 5 5 5 5 5 5 5 5 ]
rankId: 7, output: [ 6 6 6 6 6 6 6 6 ]
```

## Simulation Run on the Polaris Tool Platform

This sample can run on the Polaris platform (simulator) without real hardware. Prerequisites: the Polaris platform is installed (see the [User Guide](https://gitcode.com/cann/hcomm/blob/master/test/hccl_vm/README_en.md) for installation), and the sample has been compiled with `make`.

The installation paths follow the examples in the [User Guide](https://gitcode.com/cann/hcomm/blob/master/test/hccl_vm/README_en.md) (CANN: `/home/workspace/Ascend`; Polaris platform: `/home/workspace/hcomm/test/hccl_vm/hccl_vm_install`). Replace them if your installation paths differ.

```bash
# 1. Configure environment variables before starting the Polaris platform
cd /home/workspace/hcomm/test/hccl_vm/hccl_vm_install/bin          # Polaris platform installation directory
source /home/workspace/Ascend/cann/set_env.sh   # Set CANN environment variables
export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
# Or CCU_MS mode: export HCCL_OP_EXPANSION_MODE="CCU_MS"
# Or AI CPU communication engine mode: export HCCL_OP_EXPANSION_MODE="AI_CPU"
# Or AIV mode: export HCCL_OP_EXPANSION_MODE="AIV"
export HCCLVM_ENABLE_DUMP_DATA=1   # Optional: dump operator input/output data; must be set before start

# 2. Start the Polaris platform and enter the (hvm)$> terminal
./hccl-vm start ascend950_cluster_32_server_normal.yaml --level 1

# 3. Run the following commands in the (hvm)$> terminal
hccl-vm plugin install @runner     # Install the simulation runner plugin
hccl-vm mock-comm 118              # Configure an 8-device communication domain (8 ranks)
/home/workspace/hccl/examples/01_point_to_point/02_batch_send_recv_ring/batch_send_recv_ring   # Run the sample
hccl-vm plugin run @checker        # Task semantics check
exit
```

Success criteria:

- The sample output matches the "Sample Output" section above;
- The checker reports `All Success`;
- With dump enabled, `all_rank_input_output.txt` is generated in the installation root directory, containing the input/output data of each rank.

> Note: AICPU mode requires QEMU on x86_64 hosts. See the [User Guide](https://gitcode.com/cann/hcomm/blob/master/test/hccl_vm/README_en.md) for installation and configuration.
