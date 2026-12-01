# cann/cann-learning-hub: HCCL Tutorial Series

English | [简体中文](../zh/cann-learning-hub.md)

[Back to the overview](../../README_en.md)

This section lists the HCCL tutorial series in the cann/cann-learning-hub repository: three Jupyter Notebook chapters plus the matching slide decks.

On this page:

- [HCCL and Collective Communication Basics](#hccl-and-collective-communication-basics)
- [Basic Operators and Algorithms](#basic-operators-and-algorithms)
- [HCCL-VM Tool Installation and Usage](#hccl-vm-tool-installation-and-usage)
- [Slides (PDF)](#slides-pdf)

## HCCL and Collective Communication Basics

- [Chapter Introduction: HCCL and Collective Communication Basics](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/01_hccl_intro_collective_comm/01.01_chapter_intro.ipynb): Chapter guide and learning objectives (Jupyter Notebook, Chinese only).
- [Introduction to Cluster Communication](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/01_hccl_intro_collective_comm/01.02_cluster_comm_intro.ipynb): Starts from the limits of single-card training and explains why multiple cards require communication (Jupyter Notebook, Chinese only).
- [Introduction to HCCL](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/01_hccl_intro_collective_comm/01.03_hccl_intro.ipynb): The positioning and boundaries of HCCL and its place in the CANN software stack (Jupyter Notebook, Chinese only).

## Basic Operators and Algorithms

- [Chapter Introduction: Basic Operators and Algorithms](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/02_hccl_operators_algorithms/02.01_chapter_intro.ipynb): Chapter guide (Jupyter Notebook, Chinese only).
- [Introduction to HCCL Operators](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/02_hccl_operators_algorithms/02.02_operators.ipynb): Semantics and usage scenarios of common collective communication operators (Jupyter Notebook, Chinese only).
- [Introduction to HCCL Algorithms](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/02_hccl_operators_algorithms/02.03_algorithms.ipynb): Differences between the Ring, Mesh, and Halving-Doubling algorithms and where each applies (Jupyter Notebook, Chinese only).

## HCCL-VM Tool Installation and Usage

- [Chapter Introduction: HCCL-VM Tool](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/03_hccl_vm_guide/03.01_chapter_intro.ipynb): Chapter guide (Jupyter Notebook, Chinese only).
- [Platform Background and Principles](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/03_hccl_vm_guide/03.02_hccl_vm_platform_overview.ipynb): How the HCCL-VM virtual communication platform works; it runs without NPUs (Jupyter Notebook, Chinese only).
- [Download and Extract the HCCL-VM Portable Package](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/03_hccl_vm_guide/03.03_cloud_pack_setup.ipynb): Complete steps to obtain and extract the portable package (Jupyter Notebook, Chinese only).
- [Test Cases: Using hccl_test and Reading Results](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/03_hccl_vm_guide/03.04_test_cases.ipynb): How to use the hccl_test tool and interpret its results (Jupyter Notebook, Chinese only).
- [Run Your First Communication Test](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/03_hccl_vm_guide/03.05_first_comm_test.ipynb): Run a communication test end to end for the first time and read the output (Jupyter Notebook, Chinese only).
- [Configure Your Own Communication Test](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/03_hccl_vm_guide/03.06_configure_tests.ipynb): How to configure the cluster, the communicator, and the rank mapping (Jupyter Notebook, Chinese only).
- [Communication Case Walkthrough](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/03_hccl_vm_guide/03.07_communication_cases.ipynb): Four cases that together cover a complete test run (Jupyter Notebook, Chinese only).
- [Troubleshooting: Step-by-Step Diagnosis and Log Reading](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/03_hccl_vm_guide/03.08_debug_and_verify.ipynb): Closes the loop from diagnosis to fix and verification (Jupyter Notebook, Chinese only).
- [Local WSL Environment and Building Your Own Package](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/03_hccl_vm_guide/03.09_appendix_local_env.ipynb): Optional: setting up a local WSL environment (Jupyter Notebook, Chinese only).

## Slides (PDF)

- [Introduction to Collective Communication](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/slides/01_hccl_intro_collective_comm.pdf): Slides for chapter 1 (PDF, Chinese only).
- [Basic Operators and Algorithms](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/slides/02_hccl_basic_operators_algorithms.pdf): Slides for chapter 2 (PDF, Chinese only).
- [Polaris Tool HCCL-VM](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/slides/03_hccl_polaris_tool.pdf): Slides for chapter 3 (PDF, Chinese only).
- [HCCL Software Architecture and Programming Model](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/slides/04_hccl_software_architecture.pdf): Slides for chapter 4; the chapter notebook is not yet published (PDF, Chinese only).
- [AICPU_TS Engine](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/slides/05_hccl_aicpu_ts_engine.pdf): Slides for chapter 5; the chapter notebook is not yet published (PDF, Chinese only).
- [CCU Engine](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/slides/06_hccl_ccu_engine.pdf): Slides for chapter 6; the chapter notebook is not yet published (PDF, Chinese only).
- [AIV Engine](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/slides/07_hccl_aiv_engine.pdf): Slides for chapter 7; the chapter notebook is not yet published (PDF, Chinese only).
- [HCCL Troubleshooting for AI Clusters](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/slides/08_troubleshooting_hccl_for_ai_clusters.pdf): Special-topic slides (PDF, Chinese only).
