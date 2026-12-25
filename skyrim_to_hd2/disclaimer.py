"""Shared permission, attribution, and liability disclaimer for CLI and GUI."""

from __future__ import annotations

DISCLAIMER_TITLE = "免责声明与原作者授权确认 / Disclaimer & Permission Notice"
DISCLAIMER_REPO_URL = "https://github.com/JerryZhousy/SkyrimToHD2"

DISCLAIMER_BODY = (
    "【为什么需要确认本声明 / Why This Confirmation Is Required】\n"
    "由于 SkyrimToHD2 本身不包含任何模型或贴图，高度依赖其他作者制作的 Mod 与资产\n"
    "（如天际服装 Mod、HD2 角色素体 Mod、VRChat 模型/服装等）才能完成转换；\n"
    "为尊重原作者权益、避免版权与授权纠纷，工具要求每次产出 Mod 前手动确认本声明。\n"
    "Because this tool ships no assets of its own and relies heavily on third-party\n"
    "mods and assets (Skyrim outfits, HD2 character bases, VRChat avatars/outfits),\n"
    "manual confirmation is required before every build to prevent permission disputes.\n"
    "\n"
    "1. 【必须征得原作者同意 / Original Authors' Permission Required】\n"
    "   本工具仅提供本地格式转换与骨骼/材质适配技术能力，不授予任何第三方资源的\n"
    "   转换或再分发许可。若您使用他人制作的 Skyrim SE 服装 Mod、HD2 角色 Mod、\n"
    "   VRChat 模型/服装、贴图或预设制作 Mod（尤其是公开发布、分享或二改上传时），\n"
    "   必须事先查阅原协议并征得原作者明确同意，且按要求署名。\n"
    "   This tool grants no rights to convert or redistribute third-party mods or assets.\n"
    "   Obtain explicit permission from the original author(s) before converting or sharing.\n"
    "\n"
    "2. 【成品发布必须署名 / Attribution Required】\n"
    "   使用本工具生成的任何公开成品 Mod（*_ias2.zip、*_patch.zip、*.hd2irpack.zip、\n"
    "   *_native.zip 及衍生包）必须明确标明使用 SkyrimToHD2 生成并附带仓库链接：\n"
    f"   {DISCLAIMER_REPO_URL}\n"
    "\n"
    "3. 【风险与责任自负 / Liability & Anti-Cheat Disclaimer】\n"
    "   严禁对未获授权的付费、私密或禁止移植资源进行转制与公开发布。任何因未授权使用、\n"
    "   侵权、违反原协议或平台规则产生的纠纷、下架、封号或法律责任，以及 Helldivers 2\n"
    "   反作弊与游戏运行风险，均由使用者本人自行承担，与本工具作者及贡献者无关。\n"
    "   All legal, copyright, platform, and anti-cheat risks rest solely with the user.\n"
    "\n"
    "4. 【AI 生成声明 / AI Disclosure】\n"
    "   本工具主体代码与文档主要由 AI 编程代理生成，经作者审阅与测试；不含 AI 生成的模型/贴图资产。"
)

DISCLAIMER_CHECKBOX_LABEL = (
    "我已阅读、理解并同意上述全部声明，确认拥有合法授权 / I have read and agree to all terms above"
)


def format_cli_disclaimer(action: str = "build") -> str:
    """Format the concise bilingual disclaimer block shown before CLI build actions."""
    return (
        "\n============================================================\n"
        f"[免责声明 / Disclaimer] 即将产出 Mod 文件 ({action})\n"
        "说明：本工具强依赖其他作者的 Mod 与资产（天际服装/HD2 角色/VRChat 模型等），\n"
        "      为避免版权与授权纠纷，产出前需手动确认以下声明。\n"
        "Note: Because this tool heavily relies on third-party mods and assets,\n"
        "      confirmation is required before building to help prevent disputes.\n"
        "1. 使用他人制作的 Skyrim / HD2 / VRChat Mod 或模型素材制作\n"
        "   （尤其是分享或公开发布）前，必须事先征得原作者明确同意并遵守原协议。\n"
        "   Obtain explicit permission from original authors before converting\n"
        "   or redistributing third-party mods/assets.\n"
        "2. 公开发布由本工具生成的成品时，必须署名 SkyrimToHD2 并附带仓库链接：\n"
        f"   {DISCLAIMER_REPO_URL}\n"
        "3. 未授权使用、版权纠纷、平台下架及反作弊处罚风险均由使用者自行承担。\n"
        "   All legal, platform, and anti-cheat risks rest solely with the user.\n"
        "4. 本工具主体代码与文档主要由 AI 编程代理生成，不含 AI 生成的模型/贴图资产。\n"
        "============================================================"
    )


def is_disclaimer_accepted_answer(answer: str) -> bool:
    """Return True only for an explicit YES (case-insensitive) or 同意 confirmation."""
    norm = (answer or "").strip()
    return norm.lower() == "yes" or norm == "同意"
