/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 将生产 InsV2AllReduceSequenceExecutorClos 及 fake 模板组合显式实例化，供执行器级 UT 使用。

#include "alg_attrs_registry.h"
#include "coll_alg_v2_exec_registry.h"

#undef REGISTER_EXECUTOR_BY_FOUR_TEMPS
#define REGISTER_EXECUTOR_BY_FOUR_TEMPS(...)

#undef REGISTER_ALG_ATTRS
#define REGISTER_ALG_ATTRS(algoName, ...)

#include "ins_v2_all_reduce_sequence_executor_clos.cc"
#include "all_reduce_clos_test_templates.h"

template class ops_hccl::InsV2AllReduceSequenceExecutorClos<
    all_reduce_clos_ut::FakeTopoMatch, all_reduce_clos_ut::FakeTemplate<0>, all_reduce_clos_ut::FakeTemplate<1>,
    all_reduce_clos_ut::FakeTemplate<2>, all_reduce_clos_ut::FakeTemplate<3>>;
