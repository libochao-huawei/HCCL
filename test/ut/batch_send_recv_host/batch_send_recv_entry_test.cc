/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "alg_env_config.h"
#include "batch_send_recv.h"
#include "dev_type.h"
#include "hcomm_dlsym.h"
#include "op_common.h"
#include "param_check.h"

namespace {

// 下游桩统一返回 HCCL_E_INTERNAL，这里用不同的错误码才能唯一标识"止步于 rankSize 查询"
constexpr HcclResult AFTER_BUF_CHECK = HCCL_E_TIMEOUT;

struct EntryStubState {
    int32_t hcommVersion = CANN_VERSION(9, 0, 0);
    HcclDevType deviceType = HcclDevType::DEV_TYPE_950; // IsOutPlaceDevice() 为 true，即新流程
    u32 rankSizeQueries = 0;
};

EntryStubState g_entryStub;

HcclSendRecvItem MakeItem(void* buf, uint64_t count, uint32_t remoteRank)
{
    HcclSendRecvItem item;
    item.buf = buf;
    item.count = count;
    item.dataType = HCCL_DATA_TYPE_FP32;
    item.remoteRank = remoteRank;
    item.sendRecvType = HcclSendRecvType::HCCL_SEND;
    return item;
}

HcclResult RunEntry(HcclSendRecvItem* items, uint32_t itemNum)
{
    static int dummyHandle = 0;
    HcclComm comm = static_cast<HcclComm>(&dummyHandle);
    aclrtStream stream = static_cast<aclrtStream>(&dummyHandle);
    return HcclBatchSendRecv(items, itemNum, comm, stream);
}

} // namespace

extern "C" HcclResult GetHcommVersion(int32_t* version)
{
    *version = g_entryStub.hcommVersion;
    return HCCL_SUCCESS;
}

extern "C" HcclResult HcclBatchSendRecvInner(HcclSendRecvItem*, uint32_t, HcclComm, aclrtStream)
{
    return HCCL_E_NOT_SUPPORT; // 新流程用例不该落到老流程
}

HcclResult HcclGetDeviceType(HcclDevType& devType)
{
    devType = g_entryStub.deviceType;
    return HCCL_SUCCESS;
}

HcclResult HcclGetRankSize(HcclComm, uint32_t*)
{
    ++g_entryStub.rankSizeQueries;
    return AFTER_BUF_CHECK;
}

namespace ops_hccl {

HcclResult InitEnvConfig() { return HCCL_SUCCESS; }

HcclResult CheckCount(const u64) { return HCCL_SUCCESS; }

HcclResult CheckDataType(const HcclDataType, bool, bool) { return HCCL_SUCCESS; }

HcclResult HcclCheckTag(const char*) { return HCCL_SUCCESS; }

HcclResult HcomCheckUserRank(const u32, const u32) { return HCCL_SUCCESS; }

HcclResult LogHcclExit(const std::string&, const char*, HcclUs, bool) { return HCCL_SUCCESS; }

const bool& GetExternalInputHcclEnableEntryLog()
{
    static const bool enable = false;
    return enable;
}

HcclResult HcclGetOpExpansionMode(HcclComm, OpParam&) { return HCCL_E_INTERNAL; }

HcclResult Selector(HcclComm, OpParam&, std::unique_ptr<TopoInfoWithNetLayerDetails>&, std::string&)
{
    return HCCL_E_INTERNAL;
}

HcclResult
HcclExecOp(HcclComm, OpParam&, std::unique_ptr<TopoInfoWithNetLayerDetails>&, std::string&, const ResPackGraphMode&)
{
    return HCCL_E_INTERNAL;
}

} // namespace ops_hccl

namespace {

class BsrEntryTest : public ::testing::Test {
protected:
    void SetUp() override { g_entryStub.rankSizeQueries = 0; }
};

TEST_F(BsrEntryTest, PositiveCountWithNullBufIsRejectedBeforeAnyQuery)
{
    HcclSendRecvItem items[1] = {MakeItem(nullptr, 4, 1)};

    EXPECT_EQ(RunEntry(items, 1), HCCL_E_PTR);
    EXPECT_EQ(g_entryStub.rankSizeQueries, 0U);
}

TEST_F(BsrEntryTest, ZeroCountWithNullBufIsAllowed)
{
    HcclSendRecvItem items[1] = {MakeItem(nullptr, 0, 1)};

    EXPECT_EQ(RunEntry(items, 1), AFTER_BUF_CHECK);
    EXPECT_EQ(g_entryStub.rankSizeQueries, 1U);
}

TEST_F(BsrEntryTest, NonNullBufIsAllowed)
{
    int buf = 0;
    HcclSendRecvItem items[1] = {MakeItem(&buf, 4, 1)};

    EXPECT_EQ(RunEntry(items, 1), AFTER_BUF_CHECK);
    EXPECT_EQ(g_entryStub.rankSizeQueries, 1U);
}

TEST_F(BsrEntryTest, OnlyOffendingItemIsRejected)
{
    int buf = 0;
    HcclSendRecvItem items[3] = {MakeItem(nullptr, 0, 1), MakeItem(&buf, 4, 2), MakeItem(nullptr, 8, 3)};

    EXPECT_EQ(RunEntry(items, 3), HCCL_E_PTR);
    EXPECT_EQ(g_entryStub.rankSizeQueries, 0U);
}

} // namespace
