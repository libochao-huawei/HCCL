# cann/hcomm: HCOMM Communication Foundation Library

English | [简体中文](../zh/cann-hcomm.md)

[Back to the overview](../../README_en.md)

This section lists documents from the docs directory of the cann/hcomm repository, grouped into ACL Graph Integration, Architecture, Build, Communication Operator Development Guide, Design Proposals (RFC), Error Codes, and API Reference.

On this page:

- [ACL Graph Integration](#acl-graph-integration)
- [Architecture](#architecture)
- [Build](#build)
- [Communication Operator Development Guide](#communication-operator-development-guide)
- [Design Proposals (RFC)](#design-proposals-rfc)
- [Error Codes](#error-codes)
- [API Reference](#api-reference)

## ACL Graph Integration

- [ACL Graph Integration](https://gitcode.com/cann/hcomm/blob/master/docs/en/aclgraph/aclgraph_introduction.md): PyTorch runs in eager mode by default, dispatching and executing one operator at a time. This document describes how communication operators are captured into an ACL Graph, and the constraints that apply.

## Architecture

- [HCCL Architecture](https://gitcode.com/cann/hcomm/blob/master/docs/en/architecture/README.md): The document index for the HCCL software architecture, together with its three architecture principles: modular design, platform abstraction, and extensibility.
- [HCCL and HCOMM Software Architecture](https://gitcode.com/cann/hcomm/blob/master/docs/en/architecture/architecture-brief.md): Large-model training and inference amount to multi-device collaboration, and communication is the scaling bottleneck. This document describes the layered architecture of HCCL and HCOMM, the responsibilities of each core module, and the dependencies between modules.
- [System Overview](https://gitcode.com/cann/hcomm/blob/master/docs/en/architecture/overview.md): The layered architecture of HCOMM, the responsibilities of each core module, and the dependencies between modules, presented as diagrams and tables.
- [Base Communication Module](https://gitcode.com/cann/hcomm/blob/master/docs/en/architecture/base_comm/README.md): A business-agnostic lower layer that encapsulates the underlying hardware and protocols and exposes a uniform communication capability to upper layers.
- [Collective Communication Domain Management](https://gitcode.com/cann/hcomm/blob/master/docs/en/architecture/coll_comm/README.md): Creating and managing collective communication domains and coordinating communicators, including the scheduling and execution of collective operations.

## Build

- [Building from Source](https://gitcode.com/cann/hcomm/blob/master/docs/en/build/build.md): Building, installing, and testing HCOMM from source. The environment must be prepared and the source downloaded first, with the NPU driver, firmware, and CANN software package installed.
- [pre-commit Guide](https://gitcode.com/cann/hcomm/blob/master/docs/en/build/pre-commit-guide.md): pre-commit is a Git Hooks framework that runs code checks and formatting tools automatically on each git commit.

## Communication Operator Development Guide

- [Communication Operator Development Guide](https://gitcode.com/cann/hcomm/blob/master/docs/en/comm_op_dev_guide/README.md): The full workflow for developing a custom communication operator on the HCOMM foundation library: introduction, environment setup, quick start, programming models and concepts, development steps for the AI CPU, AIV, and CCU engines, and testing on an NPU environment.
- [AI CPU Engine Operator Development](https://gitcode.com/cann/hcomm/blob/master/docs/en/comm_op_dev_guide/aicpu_comm_op_dev/README.md): Developing a communication operator on the AI CPU engine: overall workflow, defining the operator interface, querying topology, algorithm selection, resource creation, task orchestration, operator dispatch, and build and deployment.
- [AIV Engine Operator Development](https://gitcode.com/cann/hcomm/blob/master/docs/en/comm_op_dev_guide/aiv_comm_op_dev/README.md): Developing a communication operator on the AIV engine: overall workflow, defining the operator interface, querying topology, algorithm selection, resource creation, task orchestration, and operator dispatch.
- [CCU Engine Operator Development](https://gitcode.com/cann/hcomm/blob/master/docs/en/comm_op_dev_guide/ccu_comm_op_dev/README.md): Developing a communication operator on the CCU engine: overall workflow, defining the operator interface, querying topology, algorithm selection, resource creation, operator dispatch, algorithm execution, and build and deployment.
- [Programming Models and Concepts](https://gitcode.com/cann/hcomm/blob/master/docs/en/comm_op_dev_guide/prog_models_concepts/_dump_node.md): The core programming models and key concepts behind operator development: communication engines, communication models, concurrency models, topology models, and the CCU programming model.

## Design Proposals (RFC)

- [RFC Directory](https://gitcode.com/cann/hcomm/blob/master/docs/en/rfcs/README.md): The directory holding the technical design documents of the HCOMM repository, used to align on a design and record the decisions before implementation.
- [RFC Number Registry](https://gitcode.com/cann/hcomm/blob/master/docs/en/rfcs/INDEX.md): The registry of all allocated RFC numbers. A new RFC must first claim the smallest unused number from this table.
- [RFC Template](https://gitcode.com/cann/hcomm/blob/master/docs/en/rfcs/0000-template.md): The RFC template, structured around what is being done and why.
- [RFC: Topology-based Fast Sub-health Monitoring of Cluster Communication](https://gitcode.com/cann/hcomm/blob/master/docs/en/rfcs/0001-topology-based-ccl-monitor.md): Proposes layered, domain-partitioned minimum-cost network probing with link-level fault localization for lossless RoCE clusters, to detect sub-health states in cluster communication quickly.
- [RFC: Host NIC Plugin Mechanism](https://gitcode.com/cann/hcomm/blob/master/docs/en/rfcs/0002-host-nic-plugin.md): Adds a host network interface card (NIC) plugin mechanism to HCOMM, letting developers replace a built-in protocol implementation or add a new communication protocol as a standalone .so file.

## Error Codes

- [EI-Series Error Codes](https://gitcode.com/cann/hcomm/blob/master/docs/en/error_codes/README.md): The EI-series error codes that HCCL reports, listed by number, each with the scenario that triggers it, the log keyword to look for, and the recommended handling.

## API Reference

- [HCOMM Header Files and Library Files](https://gitcode.com/cann/hcomm/blob/master/docs/en/api_ref/hcomm_header_and_lib.md): The list of header and library files that the Huawei Communication (HCOMM) foundation library exposes, for use in communication library and operator development.
- [Communicator Management Interfaces (C)](https://gitcode.com/cann/hcomm/blob/master/docs/en/api_ref/comm_mgr_c/README.md): The C interfaces for creating and managing communicators, used to adapt a framework and provide distributed capability in single-operator mode.
- [Communicator Management Interfaces (Python)](https://gitcode.com/cann/hcomm/blob/master/docs/en/api_ref/comm_mgr_python/README.md): The Python interfaces for creating and managing communicators, used to adapt a framework in graph mode. They currently serve only TensorFlow networks running distributed optimization on an NPU.
- [Communication Operator Development Interfaces](https://gitcode.com/cann/hcomm/blob/master/docs/en/api_ref/comm_opdev/README.md): Interfaces for developing custom communication operators, split into control-plane interfaces (topology query, communicator resource management, basic resource management, CCU resource management, and CCU kernel lifecycle and memory token management) and data-plane interfaces (CPU-CPU_TS-AICPU_TS and CCU).
