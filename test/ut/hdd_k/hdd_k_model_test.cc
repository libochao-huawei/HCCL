/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include "hdd_k_cost_model.h"
#include "ins_temp_all_reduce_hdd_k.h"
#ifdef HDD_K_USE_GTEST
#include "gtest/gtest.h"
#endif

namespace hdd_k_test {
namespace {
    using namespace ops_hccl;
    using ops_hccl_experimental::InsTempAllReduceHDDK;
    using ops_hccl_experimental::detail::HddKCostModel;

    void Check(bool condition, const std::string& message)
    {
        if (!condition)
            throw std::runtime_error("HDD(k) model: " + message);
    }

    void SetEnv(const char* name, const std::string& value)
    {
        Check(setenv(name, value.c_str(), 1) == 0, "setenv failed");
    }

    void UnsetEnv(const char* name) { Check(unsetenv(name) == 0, "unsetenv failed"); }

    // Independent double-precision oracle. Table bins are powers of two starting at 32B.
    double ReferenceUtilization(u64 bytes)
    {
        constexpr std::array<double, 23> values{0.000012, 0.000033, 0.000066, 0.000135, 0.000253, 0.000514,
                                                0.001042, 0.001956, 0.003646, 0.007646, 0.015285, 0.027553,
                                                0.053574, 0.103884, 0.185537, 0.300269, 0.428831, 0.530186,
                                                0.568011, 0.654881, 0.718393, 0.740778, 0.764377};
        size_t index = 0;
        for (u64 units = bytes / 32; units > 1; units /= 2)
            ++index;
        return values.at(std::min(index, values.size() - 1));
    }

    double ReferenceCost(u32 n, u32 k, u64 bytes, u32 podDimension)
    {
        constexpr double serverBandwidth = 394250.0, podBandwidth = 48000.0, memoryBandwidth = 2800000.0;
        const auto serverHalvingSteps = std::min(k, podDimension);
        double transfer = 0;
        for (u32 step = 0; step < serverHalvingSteps; ++step) {
            const auto message = std::ldexp(static_cast<double>(bytes), -static_cast<int>(step + 1));
            transfer += 2 * message / (serverBandwidth * ReferenceUtilization(bytes >> (step + 1)));
        }
        // The remaining halving/gather traffic is a geometric series on the POD links.
        const auto rangeBytes = std::ldexp(static_cast<double>(bytes), -static_cast<int>(k));
        transfer += 2 * (std::ldexp(static_cast<double>(bytes), -static_cast<int>(serverHalvingSteps)) - rangeBytes)
                    / podBandwidth;
        const auto serverDoublingSteps = std::min(n, podDimension) > k ? std::min(n, podDimension) - k : 0;
        transfer += rangeBytes
                    * (serverDoublingSteps / (serverBandwidth * ReferenceUtilization(bytes >> k))
                       + (n - k - serverDoublingSteps) / podBandwidth);
        const auto copyTraffic = n == 0 || k > 0 ? 2.0 : 4.0;
        return 2.0 * (n + k) + transfer + (n - k) * rangeBytes * 3.0 / memoryBandwidth
               + copyTraffic * bytes / memoryBandwidth;
    }

    double Tolerance(double value) { return std::max(1e-5, std::fabs(value) * 2e-6); }

    u32 SelectedK(u32 n, u64 bytes)
    {
        OpParam param;
        param.inputSize = bytes;
        std::vector<u32> ranks(1U << n);
        std::iota(ranks.begin(), ranks.end(), 0);
        const InsTempAllReduceHDDK algorithm(param, 0, {ranks});
        const auto description = algorithm.Describe();
        const auto offset = description.find(", k ");
        Check(offset != std::string::npos, "missing selected factor");
        return static_cast<u32>(std::stoul(description.substr(offset + 4)));
    }

    void CheckSelection(u32 n, u64 bytes, u32 podDimension)
    {
        const HddKCostModel model(n, bytes, podDimension);
        const auto selected = SelectedK(n, bytes);
        Check(selected <= n, "factor outside [0, n]");
        double minimum = std::numeric_limits<double>::infinity();
        float bestProductionCost = std::numeric_limits<float>::infinity();
        u32 bestProductionK = 0;
        const auto context
            = " n=" + std::to_string(n) + " bytes=" + std::to_string(bytes) + " pod=" + std::to_string(podDimension);
        for (u32 k = 0; k <= n; ++k) {
            const auto expected = ReferenceCost(n, k, bytes, podDimension);
            const auto actual = model.Estimate(k);
            Check(
                std::isfinite(actual) && std::fabs(actual - expected) <= Tolerance(expected),
                "cost disagrees with reference" + context + " k=" + std::to_string(k));
            minimum = std::min(minimum, expected);
            if (actual < bestProductionCost) {
                bestProductionCost = actual;
                bestProductionK = k;
            }
        }
        Check(selected == bestProductionK, "selection/tie rule disagrees with candidate costs" + context);
        Check(
            ReferenceCost(n, selected, bytes, podDimension) <= minimum + Tolerance(minimum),
            "selected factor is worse than reference minimum" + context);
    }

    void TestModelReference()
    {
        UnsetEnv("HCCL_HDD_K_OVERRIDE");
        std::set<u64> payloads{0, 1, 17, 259};
        for (u32 power = 0; power <= 32; ++power)
            payloads.insert(1ULL << power);
        // Include both sides of utilization transitions, including shifted queries at each step.
        for (u32 power = 5; power <= 32; ++power) {
            payloads.insert((1ULL << power) - 1);
            payloads.insert((1ULL << power) + 1);
        }
        u32 cases = 0;
        for (u32 n = 1; n <= 6; ++n) {
            for (u32 pod : {0U, 1U, 3U, n, n + 2}) {
                SetEnv("HCCL_HDD_K_POD_DIMENSIONS", std::to_string(pod));
                for (auto bytes : payloads) {
                    CheckSelection(n, bytes, pod);
                    ++cases;
                }
            }
        }
        std::cout << "Passed " << cases << " model/reference selection cases\n";
    }

    void TestModelEndpoints()
    {
        constexpr double alpha = 2.0, bandwidth = 48000.0, memoryBandwidth = 2800000.0;
        for (u32 n = 0; n <= 6; ++n) {
            for (u64 bytes : {0ULL, 1ULL, 259ULL, 1120000ULL, 1ULL << 32}) {
                const HddKCostModel model(n, bytes, 0);
                const auto doubling = n * alpha + n * static_cast<double>(bytes) / bandwidth
                                      + n * static_cast<double>(bytes) * 3 / memoryBandwidth
                                      + (n == 0 ? 2.0 : 4.0) * bytes / memoryBandwidth;
                const auto hd = 2 * n * alpha + 2 * bytes * (1 - std::ldexp(1.0, -static_cast<int>(n))) / bandwidth
                                + 2.0 * bytes / memoryBandwidth;
                Check(std::fabs(model.Estimate(0) - doubling) <= Tolerance(doubling), "Doubling endpoint mismatch");
                Check(std::fabs(model.Estimate(n) - hd) <= Tolerance(hd), "HD endpoint mismatch");
            }
        }
    }

    void TestModelTies()
    {
        UnsetEnv("HCCL_HDD_K_OVERRIDE");
        SetEnv("HCCL_HDD_K_POD_DIMENSIONS", "0");
        // For four ranks and POD links, k=1 and k=2 cross at 4 * B_HBM / 3 bytes.
        // Check actual equal float costs around it, rather than assuming an exact decimal crossing.
        u32 ties = 0;
        for (u64 bytes = 3733000; bytes <= 3733666; ++bytes) {
            const HddKCostModel model(2, bytes, 0);
            if (model.Estimate(1) == model.Estimate(2) && model.Estimate(1) < model.Estimate(0)) {
                Check(SelectedK(2, bytes) == 1, "equal costs did not retain the smaller factor");
                ++ties;
            }
        }
        Check(ties != 0, "tie fixture did not exercise equal candidate costs");
    }

    void TestModelEnvironment()
    {
        UnsetEnv("HCCL_HDD_K_OVERRIDE");
        UnsetEnv("HCCL_HDD_K_POD_DIMENSIONS");
        for (u32 n = 1; n <= 6; ++n)
            CheckSelection(n, 2097152, 3);

        const std::vector<std::pair<std::string, u32>> podSettings{
            {"0", 0},  {"1", 1},   {"6", 6},           {"64", 64},        {"2147483647", 2147483647U},
            {"", 3},   {"-1", 3},  {"-2147483648", 3}, {"2147483648", 3}, {" 0", 3},
            {"0 ", 3}, {"\t0", 3}, {"0x", 3},          {"+0", 3},         {"invalid", 3}};
        for (const auto& setting : podSettings) {
            SetEnv("HCCL_HDD_K_POD_DIMENSIONS", setting.first);
            for (u32 n : {2U, 3U, 6U}) {
                for (u64 bytes : {32ULL, 131072ULL, 2097152ULL, 67108864ULL})
                    CheckSelection(n, bytes, setting.second);
            }
        }

        SetEnv("HCCL_HDD_K_POD_DIMENSIONS", "3");
        for (u32 n = 1; n <= 6; ++n) {
            for (const auto* setting : {"", "invalid", "-1", "2147483648", " 1", "1 ", "1x", "+1", "\t1"}) {
                SetEnv("HCCL_HDD_K_OVERRIDE", setting);
                Check(SelectedK(n, 0) == 0, "malformed/out-of-range override was accepted");
            }
            SetEnv("HCCL_HDD_K_OVERRIDE", std::to_string(n + 1));
            Check(SelectedK(n, 0) == 0, "override above n was accepted");
            for (u32 k = 0; k <= n; ++k) {
                SetEnv("HCCL_HDD_K_OVERRIDE", std::to_string(k));
                for (const auto* pod : {"0", "64", "-1", "invalid", " 3", "2147483648"}) {
                    SetEnv("HCCL_HDD_K_POD_DIMENSIONS", pod);
                    Check(SelectedK(n, 2097152) == k, "valid override did not take precedence over POD settings");
                }
            }
        }
        UnsetEnv("HCCL_HDD_K_OVERRIDE");
        SetEnv("HCCL_HDD_K_POD_DIMENSIONS", "3");
    }
} // namespace

ops_hccl::u32 ReferenceFactor(ops_hccl::u32 n, ops_hccl::u64 bytes, ops_hccl::u32 podDimension)
{
    ops_hccl::u32 best = 0;
    for (ops_hccl::u32 k = 1; k <= n; ++k) {
        if (ReferenceCost(n, k, bytes, podDimension) < ReferenceCost(n, best, bytes, podDimension))
            best = k;
    }
    return best;
}

void RunModelTests()
{
    TestModelReference();
    TestModelEndpoints();
    TestModelTies();
    TestModelEnvironment();
}

#ifdef HDD_K_USE_GTEST
TEST(HddK, ModelReference) { TestModelReference(); }
TEST(HddK, ModelEndpoints) { TestModelEndpoints(); }
TEST(HddK, ModelTies) { TestModelTies(); }
TEST(HddK, ModelEnvironment) { TestModelEnvironment(); }
#endif
} // namespace hdd_k_test
