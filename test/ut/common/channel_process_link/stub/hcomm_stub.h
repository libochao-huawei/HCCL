/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ProcessLinksForChannel依赖的HCOMM rank graph接口打桩：可执行文件内同名强符号优先于动态库解析，
// 桩按预设的拓扑表返回可控数据，不访问真实rank graph。

#ifndef CHANNEL_PROCESS_LINK_HCOMM_STUB_H
#define CHANNEL_PROCESS_LINK_HCOMM_STUB_H

#include <map>
#include <tuple>
#include <utility>
#include <vector>

#include <hccl/hccl_types.h>
#include <hccl/hccl_rank_graph.h>

// 桩状态：描述一个可配置的"本rank视角"拓扑
struct MockRankGraph {
    // 返回给HcclRankGraphGetLayers的netLayer列表，如{0}或{0,1}
    std::vector<uint32_t> netLayers = {0};
    // 返回给HcclRankGraphGetTopoInstsByLayer的topoInst列表；GetTopoTypeByLink可直接配置多inst跳过行为
    std::vector<uint32_t> topoInsts = {0};
    // key为(netLayer, dstRank)，值为该层上myRank到dstRank的link列表；无条目即无link
    std::map<std::pair<uint32_t, uint32_t>, std::vector<CommLink>> links;
    // key为(netLayer, srcRank, dstRank)，值为该对端对的link列表；配置后优先于links，
    // 供需要按源rank区分链路数的用例使用（如全域最小链路数扫描）
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::vector<CommLink>> pairLinks;
    // 两个查询接口的返回值，默认成功；置为失败值可模拟rank graph查询异常
    HcclResult getLayersRet = HCCL_SUCCESS;
    HcclResult getLinksRet = HCCL_SUCCESS;
    // 端点die号查询的返回值，默认成功；置为失败值可模拟die号不可查(扫描路径退化为不按源die去重)
    HcclResult getEndpointInfoRet = HCCL_SUCCESS;
    // 为true时端点die号取端点的devPhyId(由用例写入)，用来构造"同一源die上多条链路"的用例；
    // 默认取该端点所在link在数组中的下标，同一对端的多条link落在不同die上
    bool endpointDieByDevPhyId = false;
    // key为topoInstId；未配置时GetEndpointNum返回1，保持既有正常路径默认行为
    std::map<uint32_t, uint32_t> endpointNums;
    // key为topoInstId；未配置时GetEndpointDesc回写值等于请求值
    std::map<uint32_t, uint32_t> endpointActualNums;
    // GetTopoTypeByLink链路上的topoType返回值
    CommTopo topoType = CommTopo::COMM_TOPO_1DMESH;
    uint32_t getLinksCalls = 0;
};

extern thread_local MockRankGraph g_rankGraph;

#endif // CHANNEL_PROCESS_LINK_HCOMM_STUB_H
