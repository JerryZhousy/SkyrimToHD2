# `docs/` 目录归属

本目录按面向人类使用者的文档与 Agent 维护文档分层存放：

- 面向人类使用者的独立教程或说明放在 `docs/` 根目录。
- Agent 维护的**活跃文档**放在 `docs/agent/`：
  - 活文档：`status-and-handover.md`、`constraints-and-protocols.md`（→ `constraints/*.md`）；
  - 按需流程专文：`interactive-outfit-workflow.md`。
- 历史快照、旧变更日志与早期规划统一隔离在 `docs/agent/archive/`（归档后不删改原文，日常任务无需读取）。
- `docs/agent/external/` 预留给只读引用的上游或社区数据表。
- 用户本人在 `docs/` 下放置的临时参考目录、备份或压缩包保持原样，不要移动或清理。

工作区规则正本在仓库根目录 `AGENTS.md`；调整文档同步约定或交付门时先改根 `AGENTS.md`，再同步 `docs/agent/README.md`。
