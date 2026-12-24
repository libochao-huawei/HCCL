/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIV_ALL_TO_ALL_V_OP_H
#define AIV_ALL_TO_ALL_V_OP_H

#include "aiv_communication_base_v2.h"
#include "aiv_all_to_all_v_mesh_1D.h"
// 960(A6/dav-920r1)暂不注册URMA kernel，其编译环境的include路径不含version/目录
#if !defined(__DAV_920R1__)
#include "version/hcomm_version.h"
#include "version/asc_devkit_version.h"
#if (ASC_DEVKIT_VERSION_NUM >= 90200000) && (HCOMM_VERSION_NUM >= 90200000)
#include "aiv_urma_all_to_all_v_mesh_1d.h"
#endif
#endif
using namespace AscendC;

#define AIV_ALL_TO_ALL_V_KERNEL_BATCH_DEF(type)                                           \
    extern "C" __global__ __aicore__ void aiv_alltoallv_##type(EXTERN_KERNEL_ARGS_DEF_V2) \
    {                                                                                     \
        AIV_INFO_HINT;                                                                    \
        AivAlltoAllVV2Mesh1D<type, ExtraArgs>(EXTERN_KERNEL_ARGS_CALL);                   \
    }                                                                                     \
    EXPORT_AIV_META_INFO(aiv_alltoallv_##type)

#define AIV_ALL_TO_ALL_V_LARGE_KERNEL_BATCH_DEF(type)                                                 \
    extern "C" __global__ __aicore__ void aiv_alltoallv_large_##type(EXTERN_KERNEL_ARGS_DEF_V2_LARGE) \
    {                                                                                                 \
        AIV_INFO_HINT;                                                                                \
        AivAlltoAllVV2Mesh1D<type, ExtraArgsLarge>(EXTERN_KERNEL_ARGS_CALL);                          \
    }                                                                                                 \
    EXPORT_AIV_META_INFO(aiv_alltoallv_large_##type)

// 混合传参（rankSize 超过阈值时启用）入口：公共标量按值 + 表单指针。表布局为 devBuf 槽内 4 段连续
// [sendCounts(rankSize×8)][sendDispls][recvCounts][recvDispls]（host/kernel 两侧约定，无编译期保障），
// 宏体内按 tablesBase+rankSize×段序 算四段基址构造 ExtraArgsPtr 后复用共享模板（下标访问即 GM 直读）
#define AIV_ALL_TO_ALL_V_LARGE_BY_PTR_KERNEL_BATCH_DEF(type)                                                     \
    extern "C" __global__ __aicore__ void aiv_alltoallv_large_by_ptr_##type(KERNEL_ARGS_DEF, GM_ADDR tablesAddr) \
    {                                                                                                            \
        AIV_INFO_HINT;                                                                                           \
        __gm__ uint64_t* tablesBase = reinterpret_cast<__gm__ uint64_t*>(tablesAddr);                            \
        ExtraArgsPtr tablePtrs                                                                                   \
            = {tablesBase, tablesBase + rankSize, tablesBase + rankSize * 2, tablesBase + rankSize * 3};         \
        AivAlltoAllVV2Mesh1D<type, ExtraArgsPtr>(KERNEL_ARGS_CALL, tablePtrs);                                   \
    }                                                                                                            \
    EXPORT_AIV_META_INFO(aiv_alltoallv_large_by_ptr_##type)

// 定义各算子各数据类型Kernel入口
AIV_COPY_DATA_TYPE_DEF(AIV_ALL_TO_ALL_V_KERNEL_BATCH_DEF);
AIV_COPY_DATA_TYPE_DEF(AIV_ALL_TO_ALL_V_LARGE_KERNEL_BATCH_DEF);
AIV_COPY_DATA_TYPE_DEF(AIV_ALL_TO_ALL_V_LARGE_BY_PTR_KERNEL_BATCH_DEF);

// URMA AllToAllV kernel入口（编入同一个.o文件）
// 960(A6/dav-920r1)只保留空kernel入口，不包含URMA实现（其编译环境无version/和hcomm相关头文件）
#if defined(__DAV_920R1__) || ((ASC_DEVKIT_VERSION_NUM >= 90200000) && (HCOMM_VERSION_NUM >= 90200000))
#if defined(__DAV_920R1__)
#define AIV_URMA_ALL_TO_ALL_V_KERNEL_BATCH_DEF(type)                                                              \
    extern "C" __global__ __aicore__ void aiv_urma_alltoallv_##type(EXTERN_KERNEL_ARGS_DEF_V2) { AIV_INFO_HINT; } \
    EXPORT_AIV_META_INFO(aiv_urma_alltoallv_##type)
#else
#define AIV_URMA_ALL_TO_ALL_V_KERNEL_BATCH_DEF(type)                                           \
    extern "C" __global__ __aicore__ void aiv_urma_alltoallv_##type(EXTERN_KERNEL_ARGS_DEF_V2) \
    {                                                                                          \
        AIV_INFO_HINT;                                                                         \
        AivUrmaAllToAllVV2Mesh1D<type>(EXTERN_KERNEL_ARGS_CALL);                               \
    }                                                                                          \
    EXPORT_AIV_META_INFO(aiv_urma_alltoallv_##type)
#endif

AIV_COPY_DATA_TYPE_DEF(AIV_URMA_ALL_TO_ALL_V_KERNEL_BATCH_DEF);

// URMA AllToAllV 混合传参入口(>128 rank)：标量按值+表单指针，四段基址算术与常规by-ptr入口一致
#if defined(__DAV_920R1__)
#define AIV_URMA_ALL_TO_ALL_V_LARGE_BY_PTR_KERNEL_BATCH_DEF(type)                                                     \
    extern "C" __global__ __aicore__ void aiv_urma_alltoallv_large_by_ptr_##type(KERNEL_ARGS_DEF, GM_ADDR tablesAddr) \
    {                                                                                                                 \
        AIV_INFO_HINT;                                                                                                \
    }                                                                                                                 \
    EXPORT_AIV_META_INFO(aiv_urma_alltoallv_large_by_ptr_##type)
#else
#define AIV_URMA_ALL_TO_ALL_V_LARGE_BY_PTR_KERNEL_BATCH_DEF(type)                                                     \
    extern "C" __global__ __aicore__ void aiv_urma_alltoallv_large_by_ptr_##type(KERNEL_ARGS_DEF, GM_ADDR tablesAddr) \
    {                                                                                                                 \
        AIV_INFO_HINT;                                                                                                \
        __gm__ uint64_t* tablesBase = reinterpret_cast<__gm__ uint64_t*>(tablesAddr);                                 \
        ExtraArgsPtr tablePtrs                                                                                        \
            = {tablesBase, tablesBase + rankSize, tablesBase + rankSize * 2, tablesBase + rankSize * 3};              \
        AivUrmaAllToAllVV2Mesh1D<type, ExtraArgsPtr>(KERNEL_ARGS_CALL, tablePtrs);                                    \
    }                                                                                                                 \
    EXPORT_AIV_META_INFO(aiv_urma_alltoallv_large_by_ptr_##type)
#endif

AIV_COPY_DATA_TYPE_DEF(AIV_URMA_ALL_TO_ALL_V_LARGE_BY_PTR_KERNEL_BATCH_DEF);
#endif // defined(__DAV_920R1__) || ((ASC_DEVKIT_VERSION_NUM >= 90200000) && (HCOMM_VERSION_NUM >= 90200000))
#endif // AIV_ALL_TO_ALL_V_OP_H
