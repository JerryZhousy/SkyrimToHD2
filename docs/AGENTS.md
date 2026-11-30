# `docs/` 目录归属

本目录按面向人类使用者的文档与 Agent 维护文档分层存放。面向人类使用者的独立教程或说明放在 `docs/` 根目录，Agent 在会话中维护的动态状态、底层协议、排查记录与阶段性复盘统一放在 `docs/agent/`。

`docs/agent/` 内分为两类文件：一类是随每次代码或基线变动同步改写的活文档（`status-and-handover.md` 与 `constraints-and-protocols.md`），另一类是按 `<主题>-<YYYYMMDD>.md` 命名、归档后不删改原文的历史快照。`docs/agent/external/` 预留给只读引用的上游或社区数据表。若用户本人在 `docs/` 下放置了临时参考目录、备份或压缩包，保持原样，不要移动或清理。

工作区规则的正本在仓库根目录 `AGENTS.md`；调整文档同步约定或交付门时先改根 `AGENTS.md`，再同步本目录索引。
