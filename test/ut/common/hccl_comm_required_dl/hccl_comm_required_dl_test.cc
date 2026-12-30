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
#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>
#include <dlfcn.h>
#include "hccl/hccl_comm.h"
#include "hccl_dl.h"
#include "hcomm_dlsym.h"
#include "dlog_def.h"

namespace {
enum class Failure { NONE, OPEN, SYMBOL, NO_ERROR };
Failure g_failure = Failure::NONE;
std::atomic<uint32_t> g_openCount{0}, g_lookupCount{0}, g_callCount{0}, g_initCount{0};
std::mutex g_logMutex;
std::string g_logs;
constexpr uint32_t CAPABILITY = 0x12345678;
constexpr char NAME[] = "forwarded_comm";
constexpr char ERROR_TEXT[] = "forwarded_error";

size_t CountLogMessages(const char* message)
{
    size_t count = 0;
    size_t position = 0;
    while ((position = g_logs.find(message, position)) != std::string::npos) {
        ++count;
        position += std::strlen(message);
    }
    return count;
}

HcclResult GetName(HcclComm comm, char* name)
{
    if (comm == nullptr || name == nullptr) {
        return HCCL_E_PARA;
    }
    EXPECT_EQ(comm, reinterpret_cast<HcclComm>(uintptr_t{0x1230}));
    std::copy_n(NAME, sizeof(NAME), name);
    ++g_callCount;
    return HCCL_SUCCESS;
}
HcclResult Destroy(HcclComm comm)
{
    if (comm == nullptr) {
        return HCCL_E_PARA;
    }
    EXPECT_EQ(comm, reinterpret_cast<HcclComm>(uintptr_t{0x1230}));
    return HCCL_SUCCESS;
}
HcclResult Resume(HcclComm comm)
{
    EXPECT_EQ(comm, reinterpret_cast<HcclComm>(uintptr_t{0x1230}));
    return HCCL_E_NOT_SUPPORT;
}
const char* ErrorString(HcclResult code)
{
    EXPECT_EQ(code, HCCL_E_PARA);
    return ERROR_TEXT;
}
uint32_t Capability() { return CAPABILITY; }

// Distinct scalar values and real object addresses catch same-type argument swaps.
struct ForwardArgs {
    HcclComm comm{reinterpret_cast<HcclComm>(uintptr_t{0x1230})};
    HcclComm output{nullptr};
    HcclComm child{nullptr};
    int32_t devices[3]{2, 5, 7};
    uint32_t ranks[3]{11, 13, 17};
    bool backup[3]{true, false, true};
    HcclRootInfo root{};
    HcclCommConfig config{};
    HcclConfigValue value{};
    uint32_t rank{0};
    HcclResult error{HCCL_SUCCESS};
    char memory[64]{};
    char cluster[8]{"cluster"};
    aclrtDrvMemHandle memoryHandle{};
};
ForwardArgs g_args;
constexpr uint32_t RANK_COUNT = 3, RANK = 19, CHILD_RANK = 23;
constexpr uint64_t CHILD_ID = 0x123456789ULL, FLAGS = 0x3456789abULL;
constexpr size_t SIZE = 8192, ALIGNMENT = 4096, OFFSET = 256;
constexpr HcclResult FORWARDED_RESULT = HCCL_E_AGAIN;

HcclResult InitAll(uint32_t n, int32_t* devices, HcclComm* comms)
{
    EXPECT_EQ(n, RANK_COUNT);
    EXPECT_EQ(devices, g_args.devices);
    EXPECT_EQ(comms, &g_args.output);
    *comms = g_args.comm;
    return FORWARDED_RESULT;
}
HcclResult InitCluster(const char* cluster, uint32_t rank, HcclComm* comm)
{
    EXPECT_EQ(cluster, g_args.cluster);
    EXPECT_EQ(rank, RANK);
    EXPECT_EQ(comm, &g_args.output);
    return FORWARDED_RESULT;
}
HcclResult InitClusterConfig(const char* cluster, uint32_t rank, HcclCommConfig* config, HcclComm* comm)
{
    EXPECT_EQ(cluster, g_args.cluster);
    EXPECT_EQ(rank, RANK);
    EXPECT_EQ(config, &g_args.config);
    EXPECT_EQ(comm, &g_args.output);
    return FORWARDED_RESULT;
}
HcclResult SubComm(
    HcclComm* comm, uint32_t n, uint32_t* ranks, uint64_t id, uint32_t rank, HcclCommConfig* config, HcclComm* child)
{
    EXPECT_EQ(comm, &g_args.comm);
    EXPECT_EQ(n, RANK_COUNT);
    EXPECT_EQ(ranks, g_args.ranks);
    EXPECT_EQ(id, CHILD_ID);
    EXPECT_EQ(rank, CHILD_RANK);
    EXPECT_EQ(config, &g_args.config);
    EXPECT_EQ(child, &g_args.child);
    *child = g_args.comm;
    return FORWARDED_RESULT;
}
HcclResult RootInfo(HcclRootInfo* root)
{
    EXPECT_EQ(root, &g_args.root);
    root->internal[0] = 'r';
    return FORWARDED_RESULT;
}
HcclResult InitRoot(uint32_t n, const HcclRootInfo* root, uint32_t rank, HcclComm* comm)
{
    EXPECT_EQ(n, RANK_COUNT);
    EXPECT_EQ(root, &g_args.root);
    EXPECT_EQ(rank, RANK);
    EXPECT_EQ(comm, &g_args.output);
    return FORWARDED_RESULT;
}
HcclResult
InitRootConfig(uint32_t n, const HcclRootInfo* root, uint32_t rank, const HcclCommConfig* config, HcclComm* comm)
{
    EXPECT_EQ(n, RANK_COUNT);
    EXPECT_EQ(root, &g_args.root);
    EXPECT_EQ(rank, RANK);
    EXPECT_EQ(config, &g_args.config);
    EXPECT_EQ(comm, &g_args.output);
    return FORWARDED_RESULT;
}
HcclResult SetConfig(HcclConfig config, HcclConfigValue value)
{
    EXPECT_EQ(config, HCCL_DETERMINISTIC);
    EXPECT_EQ(value.value, 37);
    return FORWARDED_RESULT;
}
HcclResult GetConfig(HcclConfig config, HcclConfigValue* value)
{
    EXPECT_EQ(config, HCCL_DETERMINISTIC);
    EXPECT_EQ(value, &g_args.value);
    value->value = 41;
    return FORWARDED_RESULT;
}
HcclResult RankSize(HcclComm comm, uint32_t* rank)
{
    EXPECT_EQ(comm, g_args.comm);
    EXPECT_EQ(rank, &g_args.rank);
    *rank = 43;
    return FORWARDED_RESULT;
}
HcclResult RankId(HcclComm comm, uint32_t* rank)
{
    EXPECT_EQ(comm, g_args.comm);
    EXPECT_EQ(rank, &g_args.rank);
    *rank = 47;
    return FORWARDED_RESULT;
}
HcclResult AsyncError(HcclComm comm, HcclResult* error)
{
    EXPECT_EQ(comm, g_args.comm);
    EXPECT_EQ(error, &g_args.error);
    *error = HCCL_E_PARA;
    return FORWARDED_RESULT;
}
HcclResult Suspend(HcclComm comm)
{
    EXPECT_EQ(comm, g_args.comm);
    return FORWARDED_RESULT;
}
HcclResult SetMemory(HcclComm comm, void* ptr, size_t size, size_t alignment, uint64_t flags)
{
    EXPECT_EQ(comm, g_args.comm);
    EXPECT_EQ(ptr, g_args.memory);
    EXPECT_EQ(size, SIZE);
    EXPECT_EQ(alignment, ALIGNMENT);
    EXPECT_EQ(flags, FLAGS);
    return FORWARDED_RESULT;
}
HcclResult UnsetMemory(HcclComm comm, void* ptr)
{
    EXPECT_EQ(comm, g_args.comm);
    EXPECT_EQ(ptr, g_args.memory);
    return FORWARDED_RESULT;
}
HcclResult
ActivateMemory(HcclComm comm, void* ptr, size_t size, size_t offset, aclrtDrvMemHandle handle, uint64_t flags)
{
    EXPECT_EQ(comm, g_args.comm);
    EXPECT_EQ(ptr, g_args.memory);
    EXPECT_EQ(size, SIZE);
    EXPECT_EQ(offset, OFFSET);
    EXPECT_EQ(handle, g_args.memoryHandle);
    EXPECT_EQ(flags, FLAGS);
    return FORWARDED_RESULT;
}
HcclResult DeactivateMemory(HcclComm comm, void* ptr)
{
    EXPECT_EQ(comm, g_args.comm);
    EXPECT_EQ(ptr, g_args.memory);
    return FORWARDED_RESULT;
}
HcclResult WorkingNic(HcclComm comm, uint32_t* ranks, bool* backup, uint32_t n)
{
    EXPECT_EQ(comm, g_args.comm);
    EXPECT_EQ(ranks, g_args.ranks);
    EXPECT_EQ(backup, g_args.backup);
    EXPECT_EQ(n, RANK_COUNT);
    return FORWARDED_RESULT;
}
void AllEntrypoints()
{
    char name[sizeof(NAME)]{};
    g_args.memoryHandle = reinterpret_cast<aclrtDrvMemHandle>(&g_args.memory[1]);
    EXPECT_EQ(HcclCommInitAll(RANK_COUNT, g_args.devices, &g_args.output), FORWARDED_RESULT);
    EXPECT_EQ(g_args.output, g_args.comm);
    EXPECT_EQ(HcclCommDestroy(g_args.comm), HCCL_SUCCESS);
    EXPECT_EQ(HcclGetCommName(g_args.comm, name), HCCL_SUCCESS);
    EXPECT_STREQ(name, NAME);
    EXPECT_EQ(HcclCommInitClusterInfo(g_args.cluster, RANK, &g_args.output), FORWARDED_RESULT);
    EXPECT_EQ(HcclCommInitClusterInfoConfig(g_args.cluster, RANK, &g_args.config, &g_args.output), FORWARDED_RESULT);
    EXPECT_EQ(
        HcclCreateSubCommConfig(
            &g_args.comm, RANK_COUNT, g_args.ranks, CHILD_ID, CHILD_RANK, &g_args.config, &g_args.child),
        FORWARDED_RESULT);
    EXPECT_EQ(g_args.child, g_args.comm);
    EXPECT_EQ(HcclGetRootInfo(&g_args.root), FORWARDED_RESULT);
    EXPECT_EQ(g_args.root.internal[0], 'r');
    EXPECT_EQ(HcclCommInitRootInfo(RANK_COUNT, &g_args.root, RANK, &g_args.output), FORWARDED_RESULT);
    EXPECT_EQ(
        HcclCommInitRootInfoConfig(RANK_COUNT, &g_args.root, RANK, &g_args.config, &g_args.output), FORWARDED_RESULT);
    g_args.value.value = 37;
    EXPECT_EQ(HcclSetConfig(HCCL_DETERMINISTIC, g_args.value), FORWARDED_RESULT);
    EXPECT_EQ(HcclGetConfig(HCCL_DETERMINISTIC, &g_args.value), FORWARDED_RESULT);
    EXPECT_EQ(g_args.value.value, 41);
    EXPECT_EQ(HcclGetRankSize(g_args.comm, &g_args.rank), FORWARDED_RESULT);
    EXPECT_EQ(g_args.rank, 43U);
    EXPECT_EQ(HcclGetRankId(g_args.comm, &g_args.rank), FORWARDED_RESULT);
    EXPECT_EQ(g_args.rank, 47U);
    EXPECT_EQ(HcclGetCommAsyncError(g_args.comm, &g_args.error), FORWARDED_RESULT);
    EXPECT_EQ(g_args.error, HCCL_E_PARA);
    EXPECT_STREQ(HcclGetErrorString(HCCL_E_PARA), ERROR_TEXT);
    EXPECT_EQ(HcclGetCommConfigCapability(), CAPABILITY);
    EXPECT_EQ(HcclCommSuspend(g_args.comm), FORWARDED_RESULT);
    EXPECT_EQ(HcclCommResume(g_args.comm), HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(HcclCommSetMemoryRange(g_args.comm, g_args.memory, SIZE, ALIGNMENT, FLAGS), FORWARDED_RESULT);
    EXPECT_EQ(HcclCommUnsetMemoryRange(g_args.comm, g_args.memory), FORWARDED_RESULT);
    EXPECT_EQ(
        HcclCommActivateCommMemory(g_args.comm, g_args.memory, SIZE, OFFSET, g_args.memoryHandle, FLAGS),
        FORWARDED_RESULT);
    EXPECT_EQ(HcclCommDeactivateCommMemory(g_args.comm, g_args.memory), FORWARDED_RESULT);
    EXPECT_EQ(HcclCommWorkingDevNicSet(g_args.comm, g_args.ranks, g_args.backup, RANK_COUNT), FORWARDED_RESULT);
    EXPECT_EQ(g_openCount, 1U);
    EXPECT_EQ(g_lookupCount, 23U);
    EXPECT_EQ(g_initCount, 1U);
}

void ForwardAndCache()
{
    const auto openedBefore = g_openCount.load();
    const bool alreadyLoaded = HcommGetLibHandle() != nullptr;
    char name[sizeof(NAME)] = {};
    auto comm = reinterpret_cast<HcclComm>(uintptr_t{0x1230});
    for (int i = 0; i < 10; ++i) {
        EXPECT_EQ(HcclGetCommName(comm, name), HCCL_SUCCESS);
        EXPECT_STREQ(name, NAME);
        EXPECT_EQ(HcclCommDestroy(nullptr), HCCL_E_PARA);
        EXPECT_EQ(HcclCommResume(comm), HCCL_E_NOT_SUPPORT);
        EXPECT_STREQ(HcclGetErrorString(HCCL_E_PARA), ERROR_TEXT);
        EXPECT_EQ(HcclGetCommConfigCapability(), CAPABILITY);
    }
    EXPECT_EQ(g_openCount, openedBefore + (alreadyLoaded ? 0U : 1U));
    EXPECT_EQ(g_lookupCount, 5U);
    EXPECT_EQ(g_callCount, 10U);
}
void ConcurrentFirstCall()
{
    const auto openedBefore = g_openCount.load();
    constexpr uint32_t THREADS = 16, CALLS = 100;
    std::atomic<bool> ready{false};
    std::atomic<uint32_t> failures{0};
    std::vector<std::thread> threads;
    for (uint32_t i = 0; i < THREADS; ++i) {
        threads.emplace_back([&]() {
            while (!ready.load()) {
                std::this_thread::yield();
            }
            char name[sizeof(NAME)] = {};
            for (uint32_t j = 0; j < CALLS; ++j) {
                if (HcclGetCommName(reinterpret_cast<HcclComm>(uintptr_t{0x1230}), name) != HCCL_SUCCESS
                    || std::strcmp(name, NAME) != 0) {
                    ++failures;
                }
            }
        });
    }
    ready = true;
    for (auto& thread : threads) {
        thread.join();
    }
    EXPECT_EQ(failures, 0U);
    EXPECT_EQ(g_openCount, openedBefore + 1U);
    EXPECT_EQ(g_lookupCount, 1U);
    EXPECT_EQ(g_callCount, THREADS * CALLS);
}
void ExpectFailureReturns()
{
    EXPECT_EQ(HcclGetCommName(nullptr, nullptr), HCCL_E_INTERNAL);
    EXPECT_EQ(HcclCommDestroy(nullptr), HCCL_E_INTERNAL);
    // Keep the pre-existing optional Resume compatibility return contract.
    EXPECT_EQ(static_cast<int>(HcclCommResume(nullptr)), -1);
    EXPECT_STREQ(HcclGetErrorString(HCCL_E_PARA), "unknown error");
    EXPECT_EQ(HcclGetCommConfigCapability(), 0U);
}
void OpenFailure()
{
    g_failure = Failure::OPEN;
    ExpectFailureReturns();
    EXPECT_EQ(CountLogMessages("[HcclWrapper] failed to open libhcomm.so:"), 1U);
    EXPECT_EQ(CountLogMessages("[HcclWrapper] libhcomm handle is not ready for"), 1U);
    const auto firstFailureLogs = g_logs;
    ExpectFailureReturns();
    EXPECT_EQ(g_logs, firstFailureLogs);
    EXPECT_EQ(g_openCount, 10U);
    EXPECT_EQ(g_lookupCount, 0U);
    EXPECT_EQ(g_initCount, 0U);
    EXPECT_EQ(HcommGetLibHandle(), nullptr);
    EXPECT_NE(g_logs.find("libhccl_comm_required_missing_test.so"), std::string::npos);
    EXPECT_EQ(g_logs.find("(null)"), std::string::npos);

    // Same entry points recover after a transient load failure; no null result was cached.
    g_failure = Failure::NONE;
    const auto attempts = g_openCount.load();
    ForwardAndCache();
    EXPECT_EQ(g_openCount, attempts + 1U);
    EXPECT_EQ(g_initCount, 1U);
}
void ConcurrentOpenFailure()
{
    g_failure = Failure::OPEN;
    constexpr uint32_t THREADS = 8, CALLS = 20;
    std::atomic<bool> ready{false};
    std::atomic<uint32_t> failures{0};
    std::vector<std::thread> threads;
    for (uint32_t i = 0; i < THREADS; ++i) {
        threads.emplace_back([&]() {
            while (!ready.load()) {
                std::this_thread::yield();
            }
            for (uint32_t j = 0; j < CALLS; ++j) {
                if (HcclGetCommName(nullptr, nullptr) != HCCL_E_INTERNAL
                    || HcclCommDestroy(nullptr) != HCCL_E_INTERNAL) {
                    ++failures;
                }
            }
        });
    }
    ready = true;
    for (auto& thread : threads) {
        thread.join();
    }
    EXPECT_EQ(failures, 0U);
    EXPECT_EQ(g_openCount, THREADS * CALLS * 2U);
    EXPECT_EQ(g_lookupCount, 0U);
    EXPECT_EQ(CountLogMessages("[HcclWrapper] failed to open libhcomm.so:"), 1U);
    EXPECT_EQ(CountLogMessages("[HcclWrapper] libhcomm handle is not ready for"), 1U);
    g_failure = Failure::NONE;
    ForwardAndCache();
    EXPECT_EQ(g_openCount, THREADS * CALLS * 2U + 1U);
}
void ConcurrentRecovery()
{
    g_failure = Failure::OPEN;
    EXPECT_EQ(HcclGetCommName(nullptr, nullptr), HCCL_E_INTERNAL);
    EXPECT_EQ(g_openCount, 1U);
    g_failure = Failure::NONE;
    ConcurrentFirstCall();
    EXPECT_EQ(g_openCount, 2U);
    EXPECT_EQ(g_initCount, 1U);
}
void ReuseSharedHandle()
{
    HcommDlInit();
    EXPECT_NE(HcommGetLibHandle(), nullptr);
    EXPECT_EQ(g_openCount, 1U);
    ForwardAndCache();
    EXPECT_EQ(g_openCount, 1U);
    EXPECT_EQ(g_initCount, 1U);
}
void SymbolFailure()
{
    g_failure = Failure::SYMBOL;
    ExpectFailureReturns();
    const auto logs = g_logs;
    // Failed resolutions are cached for the process lifetime as well.
    g_failure = Failure::NONE;
    ExpectFailureReturns();
    EXPECT_EQ(g_openCount, 1U);
    EXPECT_EQ(g_lookupCount, 5U);
    EXPECT_EQ(g_logs, logs);
    EXPECT_NE(logs.find("hccl_comm_required_missing_test_symbol"), std::string::npos);
    EXPECT_NE(logs.find("HcclCommResume"), std::string::npos);
}
void MissingLoaderError()
{
    g_failure = Failure::NO_ERROR;
    ExpectFailureReturns();
    EXPECT_NE(g_logs.find("HcclDlsym returned null without a loader error"), std::string::npos);
    EXPECT_EQ(g_logs.find("(null)"), std::string::npos);
}
void ClearStaleError()
{
    (void)::dlopen("libhccl_comm_required_stale_error.so", RTLD_NOW);
    ForwardAndCache();
    EXPECT_TRUE(g_logs.empty());
    EXPECT_EQ(::dlerror(), nullptr);
}
// Fork each scenario so cached function pointers start uninitialized.
void RunIsolated(void (*scenario)())
{
    ASSERT_EXIT(
        {
            scenario();
            std::exit(::testing::Test::HasFailure() ? EXIT_FAILURE : EXIT_SUCCESS);
        },
        ::testing::ExitedWithCode(EXIT_SUCCESS), "");
}
} // namespace

extern "C" void* HcclDlopen(const char* name, int mode)
{
    ++g_openCount;
    EXPECT_STREQ(name, "libhcomm.so");
    EXPECT_EQ(mode, RTLD_NOW);
    if (g_failure == Failure::OPEN) {
        return ::dlopen("libhccl_comm_required_missing_test.so", RTLD_NOW);
    }
    return reinterpret_cast<void*>(uintptr_t{0x1230});
}
extern "C" void* HcclDlsym(void* handle, const char* name)
{
    ++g_lookupCount;
    EXPECT_EQ(handle, reinterpret_cast<void*>(uintptr_t{0x1230}));
    if (g_failure == Failure::SYMBOL) {
        return ::dlsym(RTLD_DEFAULT, "hccl_comm_required_missing_test_symbol");
    }
    if (g_failure == Failure::NO_ERROR) {
        return nullptr;
    }
    struct Symbol {
        const char* name;
        void* address;
    };
#define MOCK_SYMBOL(api, stub) {#api, reinterpret_cast<void*>(static_cast<decltype(&api)>(&stub))}
    const Symbol symbols[] = {
        MOCK_SYMBOL(HcclCommInitAll, InitAll),
        MOCK_SYMBOL(HcclCommDestroy, Destroy),
        MOCK_SYMBOL(HcclGetCommName, GetName),
        MOCK_SYMBOL(HcclCommInitClusterInfo, InitCluster),
        MOCK_SYMBOL(HcclCommInitClusterInfoConfig, InitClusterConfig),
        MOCK_SYMBOL(HcclCreateSubCommConfig, SubComm),
        MOCK_SYMBOL(HcclGetRootInfo, RootInfo),
        MOCK_SYMBOL(HcclCommInitRootInfo, InitRoot),
        MOCK_SYMBOL(HcclCommInitRootInfoConfig, InitRootConfig),
        MOCK_SYMBOL(HcclSetConfig, SetConfig),
        MOCK_SYMBOL(HcclGetConfig, GetConfig),
        MOCK_SYMBOL(HcclGetRankSize, RankSize),
        MOCK_SYMBOL(HcclGetRankId, RankId),
        MOCK_SYMBOL(HcclGetCommAsyncError, AsyncError),
        MOCK_SYMBOL(HcclGetErrorString, ErrorString),
        MOCK_SYMBOL(HcclGetCommConfigCapability, Capability),
        MOCK_SYMBOL(HcclCommSuspend, Suspend),
        MOCK_SYMBOL(HcclCommResume, Resume),
        MOCK_SYMBOL(HcclCommSetMemoryRange, SetMemory),
        MOCK_SYMBOL(HcclCommUnsetMemoryRange, UnsetMemory),
        MOCK_SYMBOL(HcclCommActivateCommMemory, ActivateMemory),
        MOCK_SYMBOL(HcclCommDeactivateCommMemory, DeactivateMemory),
        MOCK_SYMBOL(HcclCommWorkingDevNicSet, WorkingNic),
    };
#undef MOCK_SYMBOL
    for (const auto& symbol : symbols) {
        if (std::strcmp(name, symbol.name) == 0) {
            return symbol.address;
        }
    }
    ADD_FAILURE() << "Unexpected lookup: " << name;
    return nullptr;
}
extern "C" void DlogRecord(int32_t, int32_t, const char* format, ...)
{
    char buffer[2048] = {};
    va_list args;
    va_start(args, format);
    (void)vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    std::lock_guard<std::mutex> lock(g_logMutex);
    g_logs.append(buffer).push_back('\n');
}
TEST(HcclCommRequiredDlDeathTest, ForwardAndCache) { RunIsolated(ForwardAndCache); }
TEST(HcclCommRequiredDlDeathTest, ConcurrentFirstCall) { RunIsolated(ConcurrentFirstCall); }
TEST(HcclCommRequiredDlDeathTest, OpenFailureRetriesAndRecovers) { RunIsolated(OpenFailure); }
TEST(HcclCommRequiredDlDeathTest, ConcurrentOpenFailureLogsOnce) { RunIsolated(ConcurrentOpenFailure); }
TEST(HcclCommRequiredDlDeathTest, SymbolFailureIsCached) { RunIsolated(SymbolFailure); }
TEST(HcclCommRequiredDlDeathTest, MissingLoaderErrorHasDiagnostic) { RunIsolated(MissingLoaderError); }
TEST(HcclCommRequiredDlDeathTest, StaleErrorDoesNotPoisonSuccess) { RunIsolated(ClearStaleError); }

TEST(HcclCommRequiredDlDeathTest, All23EntrypointsPreserveArguments) { RunIsolated(AllEntrypoints); }
TEST(HcclCommRequiredDlDeathTest, ConcurrentRecoveryAfterOpenFailure) { RunIsolated(ConcurrentRecovery); }
TEST(HcclCommRequiredDlDeathTest, ReusesAlreadyInitializedHandle) { RunIsolated(ReuseSharedHandle); }

// Keep the actual hcomm_dlsym.cc initialization and synchronization; only its
// capability probes are stubs so loader-attempt and publication behavior stay real.
extern "C" aclError aclsysGetVersionNum(char*, int32_t*) { return ACL_ERROR_FAILURE; }
extern "C" aclError aclsysGetVersionStr(char*, char*) { return ACL_ERROR_FAILURE; }
extern "C" bool HcommIsSupportHcclThreadExportToCommEngine(void) { return false; }
extern "C" void HcclResDlInit(void*) { ++g_initCount; }
extern "C" void HcclRankGraphDlInit(void*) {}
extern "C" void HcommPrimitivesDlInit(void*) {}
extern "C" void HcclInnerDlInit(void*) {}
extern "C" void HcommProfilingDlInit(void*) {}
extern "C" void HcclCommDlInit(void*) {}
extern "C" void HcclResExptDlInit(void*) {}
extern "C" void CcuResDlInit(void*) {}
extern "C" void HcclCcuResDlInit(void*) {}
extern "C" void CcuLaunchDlInit(void*) {}
extern "C" void CcuPrimitivesImplDlInit(void*) {}
extern "C" void HcclSymWinHostDlInit(void*) {}
