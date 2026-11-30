# Contribution Guide

Thank you for your interest in HCCL. We welcome developers to experience and contribute to this project. Before participating in community contributions, see the [cann-community](https://gitcode.com/cann/community) to understand the code of conduct, sign the CLA agreement, and learn about the source repository contribution process. The community repository describes the prerequisites for contributing to CANN open-source projects, including but not limited to:

1. How to submit a PR
2. The GitCode workflow
3. Pipeline trigger commands
4. Code review
5. Other notes

## Expected Contributions

- Bug fixes: Fix bugs you discover or bugs listed in the Issue list, such as logic errors, memory leaks, or crashes.
- Community tasks: Claim tasks published by the HCCL community.
- Performance optimization: Improve performance for specific operators or architectures.
- New feature support: Add framework features, new operators, or support for new business scenarios.
- Documentation improvements: Improve documentation, comments, or usage examples.
- Helping resolve Issues from others: Comment and share your solutions to problems raised by other community members, and work together to improve usability. To track such an Issue, enter `/assign` or `/assign @yourself` in the Issue comment box to claim it.

## Prerequisites

### Coding Standards

Follow the [CANN Community Coding Standards](https://gitcode.com/cann/community/tree/master/contributor/coding-standards), including but not limited to code formatting, comment specifications, naming conventions for variables, functions, classes, and interfaces, and code flow specifications. You can also refer to Google's [open-source style guides](https://google.github.io/styleguide/).

### PR Standards

1. When submitting a PR, fill in the business background, purpose, solution, and other information carefully according to the PR template.
2. **All PRs must be associated with an Issue**. Reference the corresponding Issue number in the PR description.
3. Before committing code with Git, refer to the [pre-commit tool guide](./docs/en/build/pre-commit-guide.md) to maintain consistent code style and compliance.
4. If your modification involves new features, operators, algorithms, interfaces, configuration parameters, or code flow changes (rather than simple issue fixes), discuss the solution through an Issue first to avoid rejection. If you are unsure whether your modification qualifies as a simple issue fix, submit an Issue for discussion.
5. If your branch contains multiple invalid commits, squash them via rebase before submitting the PR to keep the commit history clean. For details, see [git rebase](https://git-scm.com/docs/git-rebase). The commit message must follow the `<type>: <short description>` format with the following types:

   | Type | Description | Example |
   | -------- | ---------- | ---------------------------- |
   | feat | New feature | feat: add user registration |
   | fix | Bug fix | fix: fix session expiry |
   | docs | Documentation update | docs: update API usage |
   | style | Code format adjustment (no logic change) | style: adjust indentation |
   | refactor | Refactoring (not a feature or fix) | refactor: optimize user service class |
   | perf | Performance optimization | perf: reduce database queries |
   | test | Test-related | test: add login unit tests |
   | chore | Build/toolchain change | chore: update build config |
   | ci | CI configuration | ci: add automated testing |

### Contribution Directory

Community contributions such as new operators, algorithms, or extended features must be submitted to the `experimental/` directory, following these policies:

- In principle, **avoid modifying** any files under `src/` as much as possible to prevent polluting stable code.
- If modifications to `src/` are necessary, explicitly state the reason and impact scope in the PR description and obtain Committer review.
- Code changes in a PR should focus on the `experimental/` directory.
- Provide a runtime switch for quick rollback. For details, see [experimental/README_en.md](./experimental/README_en.md).

## Pre-Submission Self-Check Checklist

Before submitting a PR, confirm the following items. Passing the self-check locally prevents most CI failures.

### Code Format

- Install and run pre-commit (newer systems require a virtual environment due to PEP 668):
  ```bash
  python3 -m venv ~/.venv
  source ~/.venv/bin/activate
  pip3 install pre-commit
  pre-commit run
  ```
  For details, see the [pre-commit tool guide](./docs/en/build/pre-commit-guide.md).
- All new files must contain the complete CANN OSL copyright header. For the year and format, see [OAT.xml](./OAT.xml) in the repository root and existing source files. The copyright header must contain the complete license statement, not just the Copyright line:
  - `.cc`/`.cpp`/`.h` (`.cc` and `.cpp` use the same header):

    ```cpp
    /**
     * Copyright (c) <year> Huawei Technologies Co., Ltd.
     * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
     * CANN Open Software License Agreement Version 2.0 (the "License").
     * Please refer to the License for details. You may not use this file except in compliance with the License.
     * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
     * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
     * See LICENSE in the root of the software repository for the full text of the License.
     */
    ```

  - `.sh`:

    ```bash
    #!/bin/bash
    # -----------------------------------------------------------------------------------------------------------
    # Copyright (c) <year> Huawei Technologies Co., Ltd.
    # This program is free software, you can redistribute it and/or modify it under the terms and conditions of
    # CANN Open Software License Agreement Version 2.0 (the "License").
    # Please refer to the License for details. You may not use this file except in compliance with the License.
    # THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
    # INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
    # See LICENSE in the root of the software repository for the full text of the License.
    # -----------------------------------------------------------------------------------------------------------
    ```

  - `.py`:

    ```python
    #!/usr/bin/env python3
    # -*- coding: UTF-8 -*-
    # -----------------------------------------------------------------------------------------------------------
    # Copyright (c) <year> Huawei Technologies Co., Ltd.
    # This program is free software, you can redistribute it and/or modify it under the terms and conditions of
    # CANN Open Software License Agreement Version 2.0 (the "License").
    # Please refer to the License for details. You may not use this file except in compliance with the License.
    # THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
    # INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
    # See LICENSE in the root of the software repository for the full text of the License.
    # -----------------------------------------------------------------------------------------------------------
    ```

- Shell scripts should use `set -e` as required by error handling; if a command is allowed to fail or have no matches and continue, handle the return value explicitly and explain the exception in the script.
- Check the return value of `cd` commands: `cd path || { echo "error"; exit 1; }`.

### Commit Standards

- Rebase onto the latest master branch: `git fetch upstream master && git rebase upstream/master`.
- For squashing invalid commits and the commit message format, see item 5 in "PR Standards"; they are not repeated here.

### CI Gate Description

After a PR is submitted, send `/compile` (or `compile`) in the PR comment area to trigger the CI pipeline. If the pipeline needs to be re-executed after the PR is updated, send the comment again. The main pipeline checks and local verification methods are as follows:

| CI Check | Purpose | Local Verification / Failure Locating |
| --- | --- | --- |
| Compile (X86/ARM) | Full compilation | `bash build.sh --pkg` |
| codecheck | Static code check (codestyle rules) | Open the check details link in the cann-robot comment and fix issues by rule and line number |
| staticcheck | Static documentation check (markdownlint, etc.) | Fix issues as prompted by the file and rule information in the task log |
| UT / ST | Unit tests / system tests | `bash build.sh -u` / `bash build.sh -s` |
| API_Check | External API compatibility check | Keep the external headers in `include/` backward compatible |
| precommit | pre-commit hooks (clang-format, OAT open-source compliance) | `pre-commit run` |
| PreSmoke | Smoke verification | Runs with CI; locally, run `bash build.sh --pkg` to walk through the full build chain |

## Contribution Process

Contributions fall into two categories:

- Simple issue fixes: Bug fixes, simple code changes, documentation changes, and so on.
- New features or capabilities: Adding new features, operators, algorithms, interfaces, or supporting new business scenarios.

**Overall Process**

```mermaid
flowchart TD
    A1[Start Contribution] --> A2{Type?}
    A2 -->|Simple Issue| A3[Query Issue List]
    A2 -->|New Feature| A4[Submit Requirement Issue]

    A3 --> A5{Existing Issue?}
    A5 -->|Yes| A6[Claim the Issue]
    A5 -->|No| A7[Create and Claim Issue]
    A7 --> A6
    A6 --> A19

    A4 --> A10{SIG Group Decision}
    A10 -->|Rejected| A11[Close Issue]
    A10 -->|Accepted| A12[Add accepted Label]
    A12 --> A13[Design System Solution]
    A13 --> A14[Write or Modify RFC]
    A14 --> A15[Submit RFC Document PR]
    A15 --> A16{Maintainer Review}
    A16 -->|Feedback| A14
    A16 -->|Approved| A17[Merge RFC]
    A17 --> A19[Modify or Implement Code and Submit PR]

    A19 --> A20{Committer Review}
    A20 -->|Feedback| A21[Modify]
    A21 --> A20
    A20 -->|Approved| A24[Merge PR]
```

### Simple Issue Fixes

1. Query and claim an Issue

   - Search the Issue list to find whether a corresponding Issue exists.
   - **If a corresponding Issue exists**: Claim the Issue directly.
   - **If no corresponding Issue exists**: Create a new Issue and claim it.

2. Modify code and submit a PR

   - Meet the coding standards and PR standards.
   - Include regression tests that trigger the bug.

3. Code review and merge

   - The Committer responsible for the corresponding module or component reviews the code and provides feedback. Modify the code based on the feedback. After all issues are resolved, a Committer adds the `/lgtm` and `/approve` labels and merge.

### Adding New Features or Capabilities

1. Submit a Requirement Issue

   - Submit a Requirement-type Issue in the repository.
   - Provide a detailed description including the usage scenario, business value, and technical approach.
   - Start a discussion in the community. The SIG group decides whether to accept the requirement. If accepted, add the `accepted` label.

2. Submit a number-claiming PR

   - After the requirement is accepted, add a placeholder row in the [RFC Number Registry](./docs/en/rfcs/INDEX.md) following the smallest unused number rule, with the status set to `reserved`.
   - Submit a **number-claiming PR** (containing only one line update in INDEX.md). After the number-claiming PR is merged, the number is available for use.

3. System solution design

   - Create a markdown RFC document in the `docs/en/rfcs` directory (the filename must start with the registered number) and write the system solution following the [RFC template](./docs/en/rfcs/0000-template.md).
   - Submit an **RFC document PR**.

4. System solution review

   - Review the detailed design solution through the RFC document PR.
   - Modify the solution based on review feedback.

5. RFC merge

   - After all Maintainers have no objections, a Committer adds the `/lgtm` and `/approve` labels to merge.
   - The merged RFC solution serves as the contract for subsequent code implementation. Code implementation must follow the RFC solution.
   - After the RFC document PR is merged, update the corresponding row status in the [RFC Number Registry](./docs/en/rfcs/INDEX.md) from `reserved` to `accepted`.

6. Software implementation

   - Implement the code according to the RFC solution and submit a PR.
   - Include corresponding test code (including unit tests and system tests).

7. Code review and merge

   - The Committer responsible for the corresponding module or component reviews the code and provides feedback. Modify the code based on the feedback. After all issues are resolved, a Committer adds the `/lgtm` and `/approve` labels and merge.

---

## Merge Labels

- Both `/lgtm` (Looks Good To Me) and `/approve` are added by Committers: `/lgtm` indicates that the code review is passed, and `/approve` indicates that the merge is approved.

For the complete list of robot commands, see the [Community Comment Command Guide](https://gitcode.com/cann/infrastructure/blob/main/docs/robot/robot%E4%BD%BF%E7%94%A8%E6%8C%87%E5%8D%97.md).

## Dispute Resolution

Disputed Issues, PRs, or RFCs can be submitted as agenda items at the [SIG Working Meeting](https://etherpad-cann.meeting.osinfra.cn/p/sig-hccl) for the SIG group to decide.

*This document is maintained by the community. For change suggestions, submit an Issue.*
