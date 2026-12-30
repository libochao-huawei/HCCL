/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <string>
#include <thread>
#include "gtest/gtest.h"
#include "sim_world.h"
#include "sim_communicator.h"
#include "hccl.h"
#include "hccl/hccl_types.h"
#include "hccl/hccl_sym_win.h"
#include "hccl_sym_win_dl.h"
#include "alg_param.h"
#include "version/cann_version.h"
#include "testcase_common.h"
#include "acl/acl_rt.h"
#include "hccl_verifier.h"
#include "check_utils.h"
#include "alg_env_config.h"
#include "selected_algo_log_stub.h"

using namespace HcclSim;
using namespace ops_hccl;

// ============================================================================
// AicpuAllReduceSequenceMeshChunkConcurNHR 定向用例: RS 段(L0)机内 MeshChunk 轮转 +
// WriteReduce(消串行本地规约), 框间沿用 NHR, AG 段为 ZAxisDetour, 四步串行编排不变。
// 准入: 每卡数据量大于 4GB 才参与默认选路; 数据量不满足物理前提(每对端最小切片小于 9)时被硬检查
// 过滤, 强制 HCCL_ALGO 亦回退自动选路。数据量非 rankSize 整数倍时末位分片带尾块, 模板按分片所属 rank
// 取块支持。显式钉住的用例校验选中算法与数据正确性; 默认选路用例校验新算法未被选中且数据正确。
// 拓扑要求两级: level0 机内 mesh+CLOS 并发(需 ≥2 Server 供 CLOS 绕路上行),
// level1 NHR 跨 Server。
// ============================================================================

class ST_ALL_REDUCE_MESHCHUNK_CONCUR_TEST : public ::testing::Test {
protected:
    void SetUp() override
    {
        ResetAlgEnvConfigInitState();
        ResetSelectedAlgoLog();
    }
    void TearDown() override
    {
        unsetenv("HCCL_OP_EXPANSION_MODE");
        unsetenv("HCCL_INDEPENDENT_OP");
        unsetenv("HCCL_ENABLE_OPEN_AICPU");
        unsetenv("HCCL_ALGO");
    }
    // 进程级抬高桩版本至 9.3.0: GetHcommVersion 首查即缓存, 若首个用例以默认 9.0.0.9
    // 探测, 后续对称内存用例的版本门禁(hcomm >= 9.1.0)将永远过不去
    static void SetUpTestCase() { setenv("ST_HCOMM_VERSION", std::to_string(CANN_VERSION_NUM).c_str(), 1); }
    static void TearDownTestCase() {}
};

namespace {
constexpr const char* MESHCHUNK_CONCUR_NHR_HCCL_ALGO = "allreduce:sequence{level0=meshchunkconcur,level1=nhr}";
constexpr u32 MAX_SYM_OBSERVE_RANKS = 16;
// launch 观测: 记录每 rank 的 supportSymmetricMemory——对称内存若被门禁静默关闭,
// 用例仍会走普通路径通过, 无该观测则存在假阳性
std::array<bool, MAX_SYM_OBSERVE_RANKS> g_symUsed{};
} // namespace

extern "C" unsigned int HcclLaunchAicpuKernel(ops_hccl::OpParam* param)
{
    using Launch = unsigned int (*)(ops_hccl::OpParam*);
    static auto launch = reinterpret_cast<Launch>(dlsym(RTLD_NEXT, "HcclLaunchAicpuKernel"));
    if (launch == nullptr || param == nullptr) {
        return 1;
    }
    if (param->hcclComm != nullptr) {
        const u32 rank = static_cast<HcclSim::SimCommunicator*>(param->hcclComm)->GetRankId();
        if (rank < MAX_SYM_OBSERVE_RANKS) {
            g_symUsed[rank] = param->supportSymmetricMemory;
        }
    }
    return launch(param);
}

// ============================================================================
// 对称内存本地桩(对齐 all_reduce_symmetric_memory_testcase 的做法):
// 公共 API(HcclCommSymWinRegister/Deregister/Get)与取址接口(HcclSymWinGetRemoteAddr/
// GetPeerDevicePointer)在 ST 环境无 hcomm 真实现, 由用例提供; HcclDlsym 路由把
// dl 层的能力探测指到本地实现, 使 host 侧支持标记置位。
// ============================================================================
struct SymWindowStub {
    bool registered = false;
    ::BufferType bufferType = ::BufferType::INPUT;
    uintptr_t base = 0;
    uint64_t size = 0;
};

std::array<std::array<SymWindowStub, 2>, MAX_SYM_OBSERVE_RANKS> g_symWindows;

HcclResult ResolveSymPeer(SymWindowStub* window, size_t offset, uint32_t peerRank, void** ptr)
{
    if (window == nullptr || ptr == nullptr || !window->registered || offset >= window->size
        || peerRank >= MAX_SYM_OBSERVE_RANKS) {
        return HCCL_E_PARA;
    }
    const SymWindowStub& peerWindow = g_symWindows[peerRank][window->bufferType == ::BufferType::INPUT ? 0 : 1];
    if (!peerWindow.registered || peerWindow.size != window->size) {
        return HCCL_E_PARA;
    }
    *ptr = reinterpret_cast<void*>(peerWindow.base + offset);
    return HCCL_SUCCESS;
}

extern "C" HcclResult
HcclCommSymWinRegister(HcclComm comm, void* addr, uint64_t size, HcclCommSymWindow* handle, uint32_t flag)
{
    if (comm == nullptr || addr == nullptr || size == 0 || handle == nullptr || flag != 1) {
        return HCCL_E_PARA;
    }
    const u32 rank = static_cast<HcclSim::SimCommunicator*>(comm)->GetRankId();
    if (rank >= MAX_SYM_OBSERVE_RANKS) {
        return HCCL_E_PARA;
    }
    for (u32 side = 0; side < 2; ++side) {
        const auto type = side == 0 ? ::BufferType::INPUT : ::BufferType::OUTPUT;
        auto block = HcclSim::SimWorld::Global()->GetSimNpuByRankId(rank).GetMemBlock(type);
        if (reinterpret_cast<uintptr_t>(addr) == block.startAddr && size <= block.size) {
            g_symWindows[rank][side] = {true, type, reinterpret_cast<uintptr_t>(addr), size};
            *handle = &g_symWindows[rank][side];
            return HCCL_SUCCESS;
        }
    }
    return HCCL_E_PARA;
}

extern "C" HcclResult HcclCommSymWinDeregister(HcclCommSymWindow handle)
{
    if (handle == nullptr) {
        return HCCL_E_PARA;
    }
    static_cast<SymWindowStub*>(handle)->registered = false;
    return HCCL_SUCCESS;
}

extern "C" HcclResult
HcclCommSymWinGet(HcclComm comm, void* ptr, size_t size, HcclCommSymWindow* handle, size_t* offset)
{
    if (comm == nullptr || ptr == nullptr || handle == nullptr || offset == nullptr) {
        return HCCL_E_PARA;
    }
    *handle = nullptr;
    *offset = 0;
    const u32 rank = static_cast<HcclSim::SimCommunicator*>(comm)->GetRankId();
    if (rank >= MAX_SYM_OBSERVE_RANKS) {
        return HCCL_E_PARA;
    }
    const auto address = reinterpret_cast<uintptr_t>(ptr);
    for (auto& window : g_symWindows[rank]) {
        if (window.registered && address >= window.base && address - window.base < window.size
            && size <= window.size - (address - window.base)) {
            *handle = &window;
            *offset = address - window.base;
            return HCCL_SUCCESS;
        }
    }
    return HCCL_E_NOT_FOUND;
}

extern "C" HcclResult HcclSymWinGetRemoteAddr(HcclCommSymWindow handle, size_t offset, uint32_t peerRank, void** ptr)
{
    return ResolveSymPeer(static_cast<SymWindowStub*>(handle), offset, peerRank, ptr);
}

extern "C" HcclResult
HcclSymWinGetPeerDevicePointer(HcclCommSymWindow handle, size_t offset, uint32_t peerMemberId, void** ptr)
{
    return ResolveSymPeer(static_cast<SymWindowStub*>(handle), offset, peerMemberId, ptr);
}

extern "C" void* HcclDlsym(void* handle, const char* name)
{
    if (name == nullptr) {
        return nullptr;
    }
    if (std::strcmp(name, "HcclSymWinGetRemoteAddr") == 0) {
        return reinterpret_cast<void*>(&HcclSymWinGetRemoteAddr);
    }
    if (std::strcmp(name, "HcclSymWinGetPeerDevicePointer") == 0) {
        return reinterpret_cast<void*>(&HcclSymWinGetPeerDevicePointer);
    }
    return dlsym(handle, name);
}

void RunAllReduceMeshChunkConcurCase(
    const TopoMeta& topoMeta, const u64 dataCount, const HcclDataType dataType, const HcclReduceOp reduceOp,
    const char* algoConfig = nullptr)
{
    const u32 dataTypeSize = ::DATATYPE_SIZE_TABLE[dataType];
    // 仿真模型初始化: 950 形态
    SimWorld::Global()->Init(topoMeta, HcclDevType::DEV_TYPE_950);

    setenv("HCCL_OP_EXPANSION_MODE", "AI_CPU", 1);
    setenv("HCCL_INDEPENDENT_OP", "1", 1);
    if (algoConfig != nullptr) {
        setenv("HCCL_ALGO", algoConfig, 1);
    }

    u32 rankSize = 0;
    for (const auto& superPod : topoMeta) {
        for (const auto& server : superPod) {
            rankSize += server.size();
        }
    }

    // 多线程运行 AllReduce 算子: 逐项检查返回值, 任一步失败即记录并停止该 rank 后续步骤;
    // 已分配的设备内存与流在退出前成对释放
    std::vector<std::thread> threads;
    std::vector<HcclResult> rankResults(rankSize, HCCL_SUCCESS);
    for (auto rankId = 0; rankId < rankSize; ++rankId) {
        threads.emplace_back([=, &rankResults]() {
            HcclResult& result = rankResults[rankId];
            aclrtStream stream = nullptr;
            HcclComm comm = nullptr;
            void* sendBuf = nullptr;
            void* recvBuf = nullptr;
            do {
                if (aclrtSetDevice(rankId) != ACL_SUCCESS || aclrtCreateStream(&stream) != ACL_SUCCESS) {
                    result = HCCL_E_INTERNAL;
                    break;
                }
                result = HcclCommInitClusterInfo("./ranktable.json", rankId, &comm);
                if (result != HCCL_SUCCESS) {
                    break;
                }
                // 打桩实现，仿真运行需标记内存是INPUT和OUTPUT
                if (aclrtMalloc(
                        &sendBuf, dataCount * dataTypeSize, static_cast<aclrtMemMallocPolicy>(BUFFER_INPUT_MARK))
                        != ACL_SUCCESS
                    || aclrtMalloc(
                           &recvBuf, dataCount * dataTypeSize, static_cast<aclrtMemMallocPolicy>(BUFFER_OUTPUT_MARK))
                           != ACL_SUCCESS) {
                    result = HCCL_E_INTERNAL;
                    break;
                }
                result = HcclAllReduce(sendBuf, recvBuf, dataCount, dataType, reduceOp, comm, stream);
            } while (false);

            if (comm != nullptr && result == HCCL_SUCCESS) {
                result = HcclCommDestroy(comm);
            }
            if (sendBuf != nullptr) {
                EXPECT_EQ(aclrtFree(sendBuf), ACL_SUCCESS);
            }
            if (recvBuf != nullptr) {
                EXPECT_EQ(aclrtFree(recvBuf), ACL_SUCCESS);
            }
            if (stream != nullptr) {
                EXPECT_EQ(aclrtDestroyStream(stream), ACL_SUCCESS);
            }
        });
    }

    for (auto& thread : threads) {
        thread.join();
    }

    for (auto rankId = 0; rankId < rankSize; ++rankId) {
        EXPECT_EQ(rankResults[rankId], HCCL_SUCCESS) << "rank[" << rankId << "] failed";
    }

    // 结果成图校验
    auto taskQueues = SimTaskQueue::Global()->GetAllRankTaskQueues();
    HcclResult res = CheckAllReduce(taskQueues, rankSize, dataType, dataCount, reduceOp);
    EXPECT_TRUE(res == HCCL_SUCCESS);

    SimWorld::Global()->Deinit();
}

// 双机 2×8(fp32 SUM, 对齐真机 8p×2 形态): HCCL_ALGO 钉住新算法,
// level0 机内 MeshChunk 轮转 + mesh/CLOS 双链路带宽加权分流, level1 NHR 跨机
TEST_F(ST_ALL_REDUCE_MESHCHUNK_CONCUR_TEST, st_all_reduce_a5_aicpu_meshchunkconcur_2s8r_fp32_sum_test)
{
    RunAllReduceMeshChunkConcurCase(
        TopoMeta{{{0, 1, 2, 3, 4, 5, 6, 7}, {8, 9, 10, 11, 12, 13, 14, 15}}}, 1024 * 1024,
        HcclDataType::HCCL_DATA_TYPE_FP32, HcclReduceOp::HCCL_REDUCE_SUM, MESHCHUNK_CONCUR_NHR_HCCL_ALGO);
    ExpectAlgoHitExact("AicpuAllReduceSequenceMeshChunkConcurNHR");
}

// 双机 2×8(int8 MIN): dtype 与规约算子泛化
TEST_F(ST_ALL_REDUCE_MESHCHUNK_CONCUR_TEST, st_all_reduce_a5_aicpu_meshchunkconcur_2s8r_int8_min_test)
{
    RunAllReduceMeshChunkConcurCase(
        TopoMeta{{{0, 1, 2, 3, 4, 5, 6, 7}, {8, 9, 10, 11, 12, 13, 14, 15}}}, 512 * 1024,
        HcclDataType::HCCL_DATA_TYPE_INT8, HcclReduceOp::HCCL_REDUCE_MIN, MESHCHUNK_CONCUR_NHR_HCCL_ALGO);
    ExpectAlgoHitExact("AicpuAllReduceSequenceMeshChunkConcurNHR");
}

// 默认选路(不设 HCCL_ALGO): 数据量低于 4GB 准入门槛, 新算法被准入过滤, 由其他算法完成;
// 断言数据正确, 且新算法未被选中(验证准入门槛生效)
TEST_F(ST_ALL_REDUCE_MESHCHUNK_CONCUR_TEST, st_all_reduce_a5_aicpu_meshchunkconcur_default_2s8r_fp32_sum_test)
{
    RunAllReduceMeshChunkConcurCase(
        TopoMeta{{{0, 1, 2, 3, 4, 5, 6, 7}, {8, 9, 10, 11, 12, 13, 14, 15}}}, 1024 * 1024,
        HcclDataType::HCCL_DATA_TYPE_FP32, HcclReduceOp::HCCL_REDUCE_SUM);
    EXPECT_TRUE(strstr(GetSelectedAlgoLog(), "AicpuAllReduceSequenceMeshChunkConcurNHR") == nullptr)
        << "algorithm selected below the 4GB admission threshold, actual recorded algName(s): [" << GetSelectedAlgoLog()
        << "]";
}

// 默认选路 + 数据量非 rankSize 整数倍: 数据量低于 4GB 准入门槛, 新算法被准入过滤, 由其他算法完成并断言数据正确
TEST_F(ST_ALL_REDUCE_MESHCHUNK_CONCUR_TEST, st_all_reduce_a5_aicpu_meshchunkconcur_default_2s8r_fp32_tail_test)
{
    RunAllReduceMeshChunkConcurCase(
        TopoMeta{{{0, 1, 2, 3, 4, 5, 6, 7}, {8, 9, 10, 11, 12, 13, 14, 15}}}, 1024 * 1024 + 3,
        HcclDataType::HCCL_DATA_TYPE_FP32, HcclReduceOp::HCCL_REDUCE_SUM);
    EXPECT_TRUE(strstr(GetSelectedAlgoLog(), "AicpuAllReduceSequenceMeshChunkConcurNHR") == nullptr)
        << "algorithm selected below the 4GB admission threshold, actual recorded algName(s): [" << GetSelectedAlgoLog()
        << "]";
}

// 强制 HCCL_ALGO + 数据量非 rankSize 整数倍: 末位分片带尾块, RS 段按分片所属 rank 取块做 chunk 轮转,
// 断言新算法被选中且数据正确
TEST_F(ST_ALL_REDUCE_MESHCHUNK_CONCUR_TEST, st_all_reduce_a5_aicpu_meshchunkconcur_forced_2s8r_fp32_tail_test)
{
    RunAllReduceMeshChunkConcurCase(
        TopoMeta{{{0, 1, 2, 3, 4, 5, 6, 7}, {8, 9, 10, 11, 12, 13, 14, 15}}}, 1024 * 1024 + 3,
        HcclDataType::HCCL_DATA_TYPE_FP32, HcclReduceOp::HCCL_REDUCE_SUM, MESHCHUNK_CONCUR_NHR_HCCL_ALGO);
    ExpectAlgoHitExact("AicpuAllReduceSequenceMeshChunkConcurNHR");
}

// 对称内存: 注册输入/输出对称窗口后, 白名单(sym_mem_gate)放行新算法, 走 RS 段对称写方向
// (PreCopy 免拷贝 + loopTimes=1 单轮), 断言对称开关真实开启 + 数据正确
static void RunAllReduceMeshChunkConcurSymWinCase(u64 dataCount)
{
    // 版本已在 SetUpTestCase 进程级抬高; 这里初始化对称取址 dl 层
    std::unique_ptr<void, decltype(&dlclose)> symSymbols(dlopen(nullptr, RTLD_NOW), dlclose);
    ASSERT_NE(symSymbols.get(), nullptr);
    HcclSymWinDlInit(symSymbols.get());

    TopoMeta topoMeta = TopoMeta{{{0, 1, 2, 3, 4, 5, 6, 7}, {8, 9, 10, 11, 12, 13, 14, 15}}};
    SimWorld::Global()->Init(topoMeta, HcclDevType::DEV_TYPE_950);
    setenv("HCCL_OP_EXPANSION_MODE", "AI_CPU", 1);
    setenv("HCCL_INDEPENDENT_OP", "1", 1);
    setenv("HCCL_ALGO", MESHCHUNK_CONCUR_NHR_HCCL_ALGO, 1);

    const u32 dataTypeSize = ::DATATYPE_SIZE_TABLE[HcclDataType::HCCL_DATA_TYPE_FP32];
    g_symUsed = {};
    g_symWindows = {};

    // 顺序建窗: 所有 rank 的对称窗口登记完成后再跑算子, 避免对端取址与注册竞态
    struct RankCtx {
        aclrtStream stream = nullptr;
        HcclComm comm = nullptr;
        void* sendBuf = nullptr;
        void* recvBuf = nullptr;
        HcclCommSymWindow windows[2] = {nullptr, nullptr};
    };
    std::vector<RankCtx> ctxs(16);
    for (auto rankId = 0; rankId < 16; ++rankId) {
        ASSERT_EQ(aclrtSetDevice(rankId), ACL_SUCCESS);
        ASSERT_EQ(aclrtCreateStream(&ctxs[rankId].stream), ACL_SUCCESS);
        ASSERT_EQ(HcclCommInitClusterInfo("./ranktable.json", rankId, &ctxs[rankId].comm), HCCL_SUCCESS);
        ASSERT_EQ(
            aclrtMalloc(
                &ctxs[rankId].sendBuf, dataCount * dataTypeSize, static_cast<aclrtMemMallocPolicy>(BUFFER_INPUT_MARK)),
            ACL_SUCCESS);
        ASSERT_EQ(
            aclrtMalloc(
                &ctxs[rankId].recvBuf, dataCount * dataTypeSize, static_cast<aclrtMemMallocPolicy>(BUFFER_OUTPUT_MARK)),
            ACL_SUCCESS);
        ASSERT_EQ(
            HcclCommSymWinRegister(
                ctxs[rankId].comm, ctxs[rankId].sendBuf, dataCount * dataTypeSize, &ctxs[rankId].windows[0], 1),
            HCCL_SUCCESS);
        ASSERT_EQ(
            HcclCommSymWinRegister(
                ctxs[rankId].comm, ctxs[rankId].recvBuf, dataCount * dataTypeSize, &ctxs[rankId].windows[1], 1),
            HCCL_SUCCESS);
    }

    std::vector<std::thread> threads;
    for (auto rankId = 0; rankId < 16; ++rankId) {
        threads.emplace_back([=, &ctxs]() {
            aclrtSetDevice(rankId);
            return HcclAllReduce(
                ctxs[rankId].sendBuf, ctxs[rankId].recvBuf, dataCount, HcclDataType::HCCL_DATA_TYPE_FP32,
                HcclReduceOp::HCCL_REDUCE_SUM, ctxs[rankId].comm, ctxs[rankId].stream);
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }

    for (auto rankId = 0; rankId < 16; ++rankId) {
        ASSERT_EQ(HcclCommSymWinDeregister(ctxs[rankId].windows[0]), HCCL_SUCCESS);
        ASSERT_EQ(HcclCommSymWinDeregister(ctxs[rankId].windows[1]), HCCL_SUCCESS);
        ASSERT_EQ(HcclCommDestroy(ctxs[rankId].comm), HCCL_SUCCESS);
        ASSERT_EQ(aclrtFree(ctxs[rankId].sendBuf), ACL_SUCCESS);
        ASSERT_EQ(aclrtFree(ctxs[rankId].recvBuf), ACL_SUCCESS);
        ASSERT_EQ(aclrtDestroyStream(ctxs[rankId].stream), ACL_SUCCESS);
    }

    auto taskQueues = SimTaskQueue::Global()->GetAllRankTaskQueues();
    HcclResult res
        = CheckAllReduce(taskQueues, 16, HcclDataType::HCCL_DATA_TYPE_FP32, dataCount, HcclReduceOp::HCCL_REDUCE_SUM);
    EXPECT_TRUE(res == HCCL_SUCCESS);

    ExpectAlgoHitExact("AicpuAllReduceSequenceMeshChunkConcurNHR");
    for (u32 rank = 0; rank < 16; ++rank) {
        EXPECT_TRUE(g_symUsed[rank]) << "rank[" << rank << "] symmetric memory not enabled";
    }

    SimWorld::Global()->Deinit();
}

TEST_F(ST_ALL_REDUCE_MESHCHUNK_CONCUR_TEST, st_all_reduce_a5_aicpu_meshchunkconcur_symwin_2s8r_fp32_sum_test)
{
    RunAllReduceMeshChunkConcurSymWinCase(1024 * 1024);
}

// 对称内存 + 数据量非 rankSize 整数倍: 对称写方向下末位分片带尾块, 断言选中算法、对称开关开启且数据正确
TEST_F(ST_ALL_REDUCE_MESHCHUNK_CONCUR_TEST, st_all_reduce_a5_aicpu_meshchunkconcur_symwin_2s8r_fp32_tail_test)
{
    RunAllReduceMeshChunkConcurSymWinCase(1024 * 1024 + 3);
}
