# HCCL文档总览

简体中文 | [English](./README_en.md)

> [!NOTE]说明
> 以下产品文档目录中的文档以中文版本为准。英文版本由专业团队翻译和审校后发布，受翻译与发布周期影响，可能滞后于中文版本。如中英文版本存在差异，请以中文版本为准。
>
> - [`./zh/api_ref`](./zh/api_ref/)
> - [`./zh/user_guide`](./zh/user_guide/)
> - [`./en/api_ref`（译自`./zh/api_ref`）](./en/api_ref/)
> - [`./en/user_guide`（译自`./zh/user_guide`）](./en/user_guide/)

## 产品文档

- [CANN产品文档首页](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/index/index.html)：CANN产品文档总入口，可按工作流程、功能领域、API参考等维度查阅CANN相关文档。
- [HCCL集合通信库](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/commlib/hcclug/docs/zh/user_guide/hccl_intro.md)：HCCL集合通信库用户指南以及API参考。
- [通信算子开发指南](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/commlib/commopdev/docs/zh/comm_op_dev_guide/intro.md)：如何基于HCOMM通信基础库提供的相关接口进行通信算子的开发。

## 社区文档

- [集合通信库用户指南](./zh/user_guide/README.md)：介绍HCCL基本概念、如何使用HCCL API进行集合通信功能的开发，如何开发通信算子，以及故障处理与常见配置。
- [通信算子开发指南](https://gitcode.com/cann/hcomm/blob/master/docs/zh/comm_op_dev_guide/README.md)：介绍如何基于HCOMM通信基础库提供的相关接口进行通信算子的开发。

## 资料总览

本页汇总HCCL与HCOMM的可用资料，按来源分为6个分区，各分区的文档清单见独立子页，总览只保留分区入口与内容概要。仓内文档使用相对路径，其他代码仓与站外资料使用完整地址。

- [cann/hccl：HCCL集合通信库](./index/zh/cann-hccl.md)：HCCL产品文档本体，主要包含API参考、架构说明、编译构建、设计提案与用户指南。
- [cann/hcomm：HCOMM通信基础库](./index/zh/cann-hcomm.md)：HCOMM产品文档，主要包含ACL Graph集成、API参考、架构说明、编译构建、通信算子开发指南、错误码与设计提案。
- [cann/cann-learning-hub：HCCL系列教程](./index/zh/cann-learning-hub.md)：HCCL入门教程，含三章Jupyter Notebook与配套课件PDF。
- [视频与直播](./index/zh/videos.md)：HCCL相关课程、专题分享与会议回放的视频索引。
- [昇腾官网](./index/zh/ascend.md)：昇腾官网发布的技术文章，覆盖训练并行、算法原理、性能优化与故障排查。
- [其他社区资源](./index/zh/community.md)：cann组织下与HCCL相关的评测仓、知识库与社区直播归档。
