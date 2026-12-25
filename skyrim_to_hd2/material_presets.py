"""Curated HD2 material preset library and Skyrim NIF material auto-classifier.

Expands SkyrimToHD2 beyond matte VertexLitGeneric and single-look latex by providing:
  1. Translucent / Sheer native DXBC presets (`0x26f45179d9fce2b7`, evolved from the
     translucent latex workshop shader): `latex`, `black_latex`, `stocking`, `silk_sheer`,
     `lace_sheer`, `iridescent_pvc`, `crystal_glass`, `hologram`.
  2. Zero-prereq opaque PBR & micro-detail presets (`advanced.material`):
     `patent_leather`, `leather`, `velvet`, `satin`, `chrome_metal`, `brushed_metal`,
     `porcelain`, `cyber_glitch`.
  3. Zero-prereq opaque GPU-animated emissive presets (`0x8798da02f15ceb89`):
     `neon_pulse`, `neon_wave`, `neon_rainbow`, `neon_flicker`.

This module stays pure Python (no numpy/PIL dependency at import time) so CLI discovery,
config validation, interactive wizard, and lightweight unit tests work everywhere.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


# Skyrim BSLightingShaderProperty flag bits (reference: nif_reader.py / NifSkope)
SLSF1_SPECULAR = 0x00000001
SLSF1_ENVIRONMENT_MAPPING = 0x00000080
SLSF2_DOUBLE_SIDED = 0x00000010
SLSF2_SOFT_LIGHTING = 0x02000000
SLSF2_RIM_LIGHTING = 0x04000000
SLSF2_BACK_LIGHTING = 0x08000000


@dataclass(frozen=True)
class MaterialPreset:
    """Declarative specification of one HD2 material surface finish."""

    name: str
    category: str  # "translucent" | "pbr" | "emissive"
    kind: str  # "native_latex" | "advanced_pbr" | "native_anim_emissive"
    label_zh: str
    description_zh: str
    requires_prereq: bool = False
    aliases: tuple[str, ...] = ()
    shader_defaults: dict[str, Any] = field(default_factory=dict)


def _build_presets() -> dict[str, MaterialPreset]:
    items = [
        # ── Category 1: Translucent / Sheer (Native DXBC 0x26f45179d9fce2b7) ──
        MaterialPreset(
            name="latex",
            category="translucent",
            kind="native_latex",
            label_zh="半透亮面乳胶 / PVC",
            description_zh="高光清漆 + 边缘菲涅尔加厚，保留原贴图色彩与透明度的湿润半透 PVC/乳胶质感",
            requires_prereq=True,
            aliases=("pvc", "translucent_latex", "sheer_latex"),
            shader_defaults={
                "base_alpha_scale": 1.0,
                "edge_alpha": 0.94,
                "fresnel_power": 2.6,
                "fresnel_strength": 1.0,
                "specular_boost": 0.92,
                "specular_preserve": 0.85,
                "clearcoat_roughness": 0.10,
                "rim_boost": 0.03,
                "rim_power": 3.2,
                "double_sided": True,
                "rmo_roughness_u8": 26,
                "rmo_metallic_u8": 0,
                "alpha_default_u8": 170,
            },
        ),
        MaterialPreset(
            name="black_latex",
            category="translucent",
            kind="native_latex",
            label_zh="纯黑湿润半透乳胶",
            description_zh="炭黑超亮半透乳胶基准预设（极低粗糙度、边缘近不透、强湿润清漆高光）",
            requires_prereq=True,
            aliases=("dark_latex", "obsidian_latex"),
            shader_defaults={
                "use_black_latex_sample": True,
                "base_alpha_scale": 1.0,
                "edge_alpha": 0.94,
                "fresnel_power": 2.6,
                "fresnel_strength": 1.0,
                "specular_boost": 0.90,
                "specular_preserve": 0.85,
                "clearcoat_roughness": 0.10,
                "rim_boost": 0.03,
                "rim_power": 3.2,
                "double_sided": True,
                "rmo_roughness_u8": 26,
                "rmo_metallic_u8": 0,
                "alpha_default_u8": 217,
            },
        ),
        MaterialPreset(
            name="stocking",
            category="translucent",
            kind="native_latex",
            label_zh="黑丝 / 肉丝微纤维丝袜",
            description_zh="正视轻透显肤色、掠射轮廓按菲涅尔自然加厚，带柔和尼龙微纤维绒面反光而非塑料油光",
            requires_prereq=True,
            aliases=("black_stocking", "pantyhose", "tights", "nylon", "sheer_stocking"),
            shader_defaults={
                "base_alpha_scale": 0.68,
                "edge_alpha": 0.92,
                "fresnel_power": 1.85,
                "fresnel_strength": 1.0,
                "specular_boost": 0.16,
                "specular_preserve": 0.35,
                "clearcoat_roughness": 0.44,
                "rim_boost": 0.07,
                "rim_power": 2.2,
                "velvet_scatter": 0.22,
                "sheen_color": (0.86, 0.88, 0.94),
                "alpha_min": 0.20,
                "alpha_max": 0.95,
                "double_sided": True,
                "rmo_roughness_u8": 128,
                "rmo_metallic_u8": 0,
                "alpha_default_u8": 135,
            },
        ),
        MaterialPreset(
            name="silk_sheer",
            category="translucent",
            kind="native_latex",
            label_zh="真丝薄纱 / 雪纺",
            description_zh="轻盈通透的真丝雪纺薄纱，柔和缎面边缘光与温润散射，适合披纱、裙摆与轻薄内搭",
            requires_prereq=True,
            aliases=("chiffon", "gauze", "organza", "sheer_silk", "veil"),
            shader_defaults={
                "base_alpha_scale": 0.62,
                "edge_alpha": 0.82,
                "fresnel_power": 2.2,
                "fresnel_strength": 0.92,
                "specular_boost": 0.34,
                "specular_preserve": 0.55,
                "clearcoat_roughness": 0.26,
                "rim_boost": 0.10,
                "rim_power": 2.5,
                "velvet_scatter": 0.18,
                "sheen_color": (1.0, 0.96, 0.94),
                "alpha_min": 0.16,
                "alpha_max": 0.88,
                "double_sided": True,
                "rmo_roughness_u8": 76,
                "rmo_metallic_u8": 0,
                "alpha_default_u8": 120,
            },
        ),
        MaterialPreset(
            name="lace_sheer",
            category="translucent",
            kind="native_latex",
            label_zh="蕾丝薄纱 / 镂空网纱",
            description_zh="完整保留原贴图蕾丝/渔网透明纹样，叠加细腻织物边缘光泽，无 Bayer 噪点",
            requires_prereq=True,
            aliases=("lace", "fishnet", "mesh_sheer"),
            shader_defaults={
                "base_alpha_scale": 0.92,
                "edge_alpha": 0.88,
                "fresnel_power": 2.4,
                "fresnel_strength": 0.78,
                "specular_boost": 0.24,
                "specular_preserve": 0.45,
                "clearcoat_roughness": 0.36,
                "rim_boost": 0.08,
                "rim_power": 2.6,
                "velvet_scatter": 0.15,
                "sheen_color": (0.95, 0.95, 0.98),
                "double_sided": True,
                "rmo_roughness_u8": 112,
                "rmo_metallic_u8": 0,
                "alpha_default_u8": 150,
            },
        ),
        MaterialPreset(
            name="iridescent_pvc",
            category="translucent",
            kind="native_latex",
            label_zh="镭射 / 极光炫彩半透 PVC",
            description_zh="在半透高光乳胶基础上叠加视角薄膜干涉彩虹色散，随镜头转动呈现赛博镭射/极光炫彩",
            requires_prereq=True,
            aliases=("laser_pvc", "aurora_pvc", "iridescent", "prism_pvc", "holographic_pvc"),
            shader_defaults={
                "base_alpha_scale": 0.86,
                "edge_alpha": 0.95,
                "fresnel_power": 2.3,
                "fresnel_strength": 1.0,
                "specular_boost": 1.05,
                "specular_preserve": 0.92,
                "clearcoat_roughness": 0.08,
                "rim_boost": 0.08,
                "rim_power": 2.6,
                "iridescence_strength": 0.62,
                "iridescence_thickness": 1.85,
                "iridescence_shift": 0.12,
                "double_sided": True,
                "rmo_roughness_u8": 22,
                "rmo_metallic_u8": 45,
                "alpha_default_u8": 165,
            },
        ),
        MaterialPreset(
            name="crystal_glass",
            category="translucent",
            kind="native_latex",
            label_zh="水晶 / 琉璃 / 果冻半透",
            description_zh="高通透低雾度 + 锐利镜面清漆反射（rough=0.05）+ 强菲涅尔边缘折射与微弱棱镜色散",
            requires_prereq=True,
            aliases=("crystal", "glass", "jelly", "gem", "visor_glass"),
            shader_defaults={
                "base_alpha_scale": 0.48,
                "edge_alpha": 0.90,
                "fresnel_power": 3.0,
                "fresnel_strength": 1.0,
                "specular_boost": 1.35,
                "specular_preserve": 0.98,
                "clearcoat_roughness": 0.05,
                "rim_boost": 0.14,
                "rim_power": 3.6,
                "iridescence_strength": 0.26,
                "iridescence_thickness": 2.4,
                "iridescence_shift": 0.35,
                "sheen_color": (0.88, 0.96, 1.0),
                "alpha_min": 0.12,
                "alpha_max": 0.92,
                "double_sided": True,
                "rmo_roughness_u8": 14,
                "rmo_metallic_u8": 16,
                "alpha_default_u8": 110,
            },
        ),
        MaterialPreset(
            name="hologram",
            category="translucent",
            kind="native_latex",
            label_zh="全息投影 / 能量护盾半透",
            description_zh="透明能量体 + 强青蓝边缘辉光 + GPU 实时滚动扫描线与呼吸流光，适合科幻护盾/投影饰件",
            requires_prereq=True,
            aliases=("holo", "energy_shield", "holo_sheer"),
            shader_defaults={
                "base_alpha_scale": 0.42,
                "edge_alpha": 0.88,
                "fresnel_power": 2.1,
                "fresnel_strength": 1.0,
                "specular_boost": 0.35,
                "specular_preserve": 0.90,
                "clearcoat_roughness": 0.16,
                "rim_boost": 0.42,
                "rim_power": 2.0,
                "sheen_color": (0.25, 0.92, 1.0),
                "transmission_tint": (0.45, 0.95, 1.0),
                "scanline_density": 48.0,
                "scanline_speed": 0.85,
                "scanline_contrast": 0.52,
                "alpha_min": 0.10,
                "alpha_max": 0.90,
                "double_sided": True,
                "rmo_roughness_u8": 48,
                "rmo_metallic_u8": 0,
                "alpha_default_u8": 130,
                "emissive_anim_defaults": {
                    "mode": "pulse_wave",
                    "pulse_speed": 2.6,
                    "pulse_min": 0.40,
                    "wave_speed": 0.90,
                    "wave_freq": 5.0,
                    "wave_strength": 0.70,
                    "emissive_intensity": 1.35,
                    "fallback_emissive_rgb": (0.22, 0.88, 1.0),
                },
            },
        ),
        # ── Category 2: Opaque PBR & Micro-Detail (Zero-prereq HD2 advanced.material) ──
        MaterialPreset(
            name="patent_leather",
            category="pbr",
            kind="advanced_pbr",
            label_zh="亮面漆皮 / 不透明湿乳胶",
            description_zh="保留原贴图花纹与法线细节，低粗糙度 + 双瓣强清漆（零前置包，原生 advanced PBR）",
            requires_prereq=False,
            aliases=("glossy_latex", "vinyl", "glossy_pvc", "wet_leather"),
            shader_defaults={
                "roughness": 0.14,
                "metallic": 0.02,
                "roughness_from_mask": True,
                "metallic_from_mask": False,
                "clearcoat_intensity": 0.90,
                "clearcoat_roughness": 0.08,
                "clearcoat_normal_mix": 0.25,
                "subsurface_intensity": 0.0,
                "micro_ao_intensity": 0.12,
            },
        ),
        MaterialPreset(
            name="leather",
            category="pbr",
            kind="advanced_pbr",
            label_zh="战术皮革 / 细腻皮具",
            description_zh="半哑光皮革粗糙度 + 温和清漆 + 激活 HD2 原生皮革微粒法线贴图（零前置包）",
            requires_prereq=False,
            aliases=("tactical_leather", "matte_leather"),
            shader_defaults={
                "roughness": 0.38,
                "metallic": 0.03,
                "roughness_from_mask": True,
                "metallic_from_mask": False,
                "clearcoat_intensity": 0.24,
                "clearcoat_roughness": 0.28,
                "clearcoat_normal_mix": 0.35,
                "subsurface_intensity": 0.0,
                "detail_leather_intensity": 0.48,
                "detail_leather_tiler": 18.0,
                "detail_leather_curv": 0.22,
                "micro_ao_intensity": 0.32,
            },
        ),
        MaterialPreset(
            name="velvet",
            category="pbr",
            kind="advanced_pbr",
            label_zh="丝绒 / 天鹅绒",
            description_zh="高漫反射柔和粗糙度 + HD2 次表面包裹光（SubsurfaceWrap）还原绒毛柔光质感（零前置包）",
            requires_prereq=False,
            aliases=("suede", "plush", "velour"),
            shader_defaults={
                "roughness": 0.64,
                "metallic": 0.0,
                "roughness_from_mask": True,
                "metallic_from_mask": False,
                "clearcoat_intensity": 0.04,
                "clearcoat_roughness": 0.55,
                "subsurface_intensity": 0.58,
                "subsurface_wrap": 0.65,
                "subsurface_diffusion": 0.82,
                "subsurface_thickness": 0.35,
                "micro_ao_intensity": 0.28,
            },
        ),
        MaterialPreset(
            name="satin",
            category="pbr",
            kind="advanced_pbr",
            label_zh="缎面 / 丝绸",
            description_zh="细腻柔滑缎面高光 + 轻度清漆与柔和次表面过渡，适合礼服、缎带与丝绸织物（零前置包）",
            requires_prereq=False,
            aliases=("silk", "ribbon"),
            shader_defaults={
                "roughness": 0.26,
                "metallic": 0.06,
                "roughness_from_mask": True,
                "metallic_from_mask": False,
                "clearcoat_intensity": 0.38,
                "clearcoat_roughness": 0.22,
                "clearcoat_normal_mix": 0.20,
                "subsurface_intensity": 0.25,
                "subsurface_wrap": 0.32,
                "subsurface_diffusion": 0.65,
                "micro_ao_intensity": 0.15,
            },
        ),
        MaterialPreset(
            name="chrome_metal",
            category="pbr",
            kind="advanced_pbr",
            label_zh="镜面镀铬 / 抛光金属",
            description_zh="高金属度 + 极低粗糙度 + 结合天际 _m/_s 遮罩驱动金属反射区域（零前置包）",
            requires_prereq=False,
            aliases=("chrome", "polished_metal", "gold_metal", "silver_metal"),
            shader_defaults={
                "roughness": 0.12,
                "metallic": 0.94,
                "roughness_from_mask": True,
                "metallic_from_mask": True,
                "clearcoat_intensity": 0.28,
                "clearcoat_roughness": 0.08,
                "subsurface_intensity": 0.0,
                "micro_ao_intensity": 0.25,
            },
        ),
        MaterialPreset(
            name="brushed_metal",
            category="pbr",
            kind="advanced_pbr",
            label_zh="拉丝合金 / 战术金属",
            description_zh="高金属度配合中等粗糙度与微 AO，适合护甲金属板、扣件、链条与武器配饰（零前置包）",
            requires_prereq=False,
            aliases=("metal", "steel", "alloy", "titanium"),
            shader_defaults={
                "roughness": 0.28,
                "metallic": 0.84,
                "roughness_from_mask": True,
                "metallic_from_mask": True,
                "clearcoat_intensity": 0.10,
                "clearcoat_roughness": 0.24,
                "subsurface_intensity": 0.0,
                "micro_ao_intensity": 0.40,
            },
        ),
        MaterialPreset(
            name="porcelain",
            category="pbr",
            kind="advanced_pbr",
            label_zh="瓷釉 / 硬质烤漆护甲",
            description_zh="强陶瓷清漆 + 激活 HD2 原生瓷面微细节法线，适合硬壳机甲/烤漆面具/珐琅饰件（零前置包）",
            requires_prereq=False,
            aliases=("ceramic", "enamel", "lacquer", "gloss_armor"),
            shader_defaults={
                "roughness": 0.16,
                "metallic": 0.04,
                "roughness_from_mask": True,
                "metallic_from_mask": False,
                "clearcoat_intensity": 0.86,
                "clearcoat_roughness": 0.09,
                "clearcoat_normal_mix": 0.18,
                "subsurface_intensity": 0.08,
                "detail_porcelain_intensity": 0.32,
                "detail_porcelain_tiler": 14.0,
                "detail_porcelain_curv": 0.20,
                "micro_ao_intensity": 0.20,
            },
        ),
        MaterialPreset(
            name="cyber_glitch",
            category="emissive",
            kind="advanced_pbr",
            label_zh="赛博故障 / 数码干扰流光",
            description_zh="启用 HD2 advanced.material 原生 Glitch 像素故障干扰与波浪自发光动画（零前置包）",
            requires_prereq=False,
            aliases=("glitch", "cyberpunk", "digital_glitch"),
            shader_defaults={
                "roughness": 0.22,
                "metallic": 0.30,
                "roughness_from_mask": True,
                "metallic_from_mask": True,
                "clearcoat_intensity": 0.45,
                "clearcoat_roughness": 0.16,
                "subsurface_intensity": 0.0,
                "micro_ao_intensity": 0.18,
                "glitch_amount": 0.42,
                "glitch_speed": 2.2,
                "glitch_gridsize": 24.0,
                "glitch_color": (0.20, 0.92, 1.0),
                "emissive_animation": 1.0,
                "emissive_wave_speed": 1.8,
                "emissive_wave_size": 1.2,
                "emissive_wave_gradient": 0.45,
                "emissive_color": (0.20, 0.92, 1.0),
                "emissive_intensity": 1.6,
            },
        ),
        # ── Category 3: Opaque GPU-Animated Emissive (Zero-prereq Native DXBC 0x8798da02f15ceb89) ──
        MaterialPreset(
            name="neon_pulse",
            category="emissive",
            kind="native_anim_emissive",
            label_zh="呼吸霓虹自发光",
            description_zh="不透明 PBR + GPU 实时呼吸脉冲 HDR 自发光，支持泛光 Bloom（零前置包）",
            requires_prereq=False,
            aliases=("emissive_pulse", "glow_pulse"),
            shader_defaults={
                "anim_mode": "pulse",
                "pulse_speed": 2.4,
                "pulse_min": 0.25,
                "emissive_intensity": 2.2,
                "roughness_u8": 58,
                "metallic_u8": 20,
            },
        ),
        MaterialPreset(
            name="neon_wave",
            category="emissive",
            kind="native_anim_emissive",
            label_zh="流光扫描自发光",
            description_zh="不透明 PBR + GPU 沿 UV 方向流动的扫光条纹 HDR 自发光（零前置包）",
            requires_prereq=False,
            aliases=("emissive_wave", "energy_flow"),
            shader_defaults={
                "anim_mode": "wave",
                "wave_speed": 0.85,
                "wave_freq": 5.0,
                "wave_dir": (0.25, 1.0),
                "pulse_min": 0.25,
                "emissive_intensity": 2.4,
                "roughness_u8": 52,
                "metallic_u8": 24,
            },
        ),
        MaterialPreset(
            name="neon_rainbow",
            category="emissive",
            kind="native_anim_emissive",
            label_zh="幻彩霓虹流光",
            description_zh="不透明 PBR + GPU 三通道 RGB 相位循环流动的赛博幻彩霓虹发光（零前置包）",
            requires_prereq=False,
            aliases=("rainbow_neon", "rgb_glow", "aurora_glow"),
            shader_defaults={
                "anim_mode": "rainbow",
                "wave_speed": 0.65,
                "wave_freq": 3.5,
                "wave_dir": (0.35, 1.0),
                "pulse_min": 0.28,
                "emissive_intensity": 2.4,
                "roughness_u8": 46,
                "metallic_u8": 28,
            },
        ),
        MaterialPreset(
            name="neon_flicker",
            category="emissive",
            kind="native_anim_emissive",
            label_zh="赛博闪烁霓虹",
            description_zh="不透明 PBR + GPU 多谐波电流不稳定闪烁霓虹效果（零前置包）",
            requires_prereq=False,
            aliases=("flicker_neon", "electric_glow"),
            shader_defaults={
                "anim_mode": "flicker",
                "pulse_speed": 2.8,
                "pulse_min": 0.22,
                "wave_speed": 1.1,
                "wave_freq": 4.0,
                "emissive_intensity": 2.3,
                "roughness_u8": 52,
                "metallic_u8": 28,
            },
        ),
        # ── Category 4: Anime lilToon Toon / NPR (Native DXBC 0x26f45179d9fce2b7, adapted from hd2-material-workshop, AGPL-3.0) ──
        MaterialPreset(
            name="liltoon_skin",
            category="pbr",
            kind="native_latex",
            label_zh="lilToon 动漫皮肤",
            description_zh="卡通阶梯柔影 + AsUnlit 提亮 + 暖色边缘阴影与背光，避免写实高光油面（需共享渲染队列前置包）",
            requires_prereq=True,
            aliases=("vrc_skin", "anime_skin"),
            shader_defaults={
                "opaque_mode": True,
                "double_sided": False,
                "base_alpha_scale": 1.0,
                "edge_alpha": 1.0,
                "fresnel_strength": 0.0,
                "specular_boost": 0.04,
                "specular_preserve": 0.15,
                "clearcoat_roughness": 0.55,
                "rim_boost": 0.0,
                "rmo_roughness_u8": 195,
                "rmo_metallic_u8": 0,
                "alpha_default_u8": 255,
                "toon_strength": 0.85,
                "toon_shadow_border": 0.50,
                "toon_shadow_blur": 0.14,
                "toon_shadow_color": (0.94, 0.80, 0.78),
                "toon_shadow2_strength": 0.35,
                "toon_shadow2_border": 0.24,
                "toon_shadow2_blur": 0.22,
                "toon_shadow2_color": (0.86, 0.68, 0.68),
                "toon_as_unlit": 0.12,
                "toon_rim_shade_strength": 0.35,
                "toon_rim_shade_border": 0.50,
                "toon_rim_shade_blur": 0.32,
                "toon_rim_shade_color": (0.96, 0.84, 0.82),
                "toon_backlight_strength": 0.25,
                "toon_backlight_border": 0.40,
                "toon_backlight_color": (1.0, 0.92, 0.88),
            },
        ),
        MaterialPreset(
            name="liltoon_face",
            category="pbr",
            kind="native_latex",
            label_zh="lilToon 动漫面部 / 瞳孔",
            description_zh="高 AsUnlit 无死黑二次元脸部柔影 + 温和暖肤阴影，还原 VRChat 动漫脸部通透感（需前置包）",
            requires_prereq=True,
            aliases=("vrc_face", "anime_face"),
            shader_defaults={
                "opaque_mode": True,
                "double_sided": False,
                "base_alpha_scale": 1.0,
                "edge_alpha": 1.0,
                "fresnel_strength": 0.0,
                "specular_boost": 0.02,
                "specular_preserve": 0.12,
                "clearcoat_roughness": 0.60,
                "rim_boost": 0.0,
                "rmo_roughness_u8": 210,
                "rmo_metallic_u8": 0,
                "alpha_default_u8": 255,
                "toon_strength": 0.88,
                "toon_shadow_border": 0.52,
                "toon_shadow_blur": 0.18,
                "toon_shadow_color": (0.95, 0.83, 0.82),
                "toon_shadow2_strength": 0.22,
                "toon_shadow2_border": 0.22,
                "toon_shadow2_blur": 0.25,
                "toon_shadow2_color": (0.89, 0.72, 0.72),
                "toon_as_unlit": 0.26,
                "toon_rim_shade_strength": 0.22,
                "toon_rim_shade_border": 0.52,
                "toon_rim_shade_blur": 0.35,
                "toon_rim_shade_color": (0.96, 0.86, 0.85),
            },
        ),
        MaterialPreset(
            name="liltoon_hair",
            category="pbr",
            kind="native_latex",
            label_zh="lilToon 动漫发丝 / 光环",
            description_zh="双层卡通阴影 + MatCap 模拟发丝高光带与边缘轮廓光，适合 VRC 头发与毛耳尾巴（需前置包）",
            requires_prereq=True,
            aliases=("vrc_hair", "anime_hair"),
            shader_defaults={
                "opaque_mode": True,
                "double_sided": True,
                "base_alpha_scale": 1.0,
                "edge_alpha": 1.0,
                "fresnel_strength": 0.0,
                "specular_boost": 0.18,
                "specular_preserve": 0.45,
                "clearcoat_roughness": 0.30,
                "rim_boost": 0.0,
                "rmo_roughness_u8": 135,
                "rmo_metallic_u8": 0,
                "alpha_default_u8": 255,
                "toon_strength": 0.90,
                "toon_shadow_border": 0.50,
                "toon_shadow_blur": 0.10,
                "toon_shadow_color": (0.80, 0.77, 0.84),
                "toon_shadow2_strength": 0.42,
                "toon_shadow2_border": 0.24,
                "toon_shadow2_blur": 0.18,
                "toon_shadow2_color": (0.68, 0.64, 0.74),
                "toon_as_unlit": 0.10,
                "toon_rim_strength": 0.32,
                "toon_rim_color": (1.0, 0.98, 0.96),
                "toon_rim_border": 0.76,
                "toon_rim_blur": 0.22,
                "toon_rim_fresnel_power": 3.0,
                "toon_rim_dir_strength": 0.55,
                "toon_matcap_strength": 0.24,
                "toon_matcap_color": (1.0, 0.98, 0.96),
                "toon_matcap_blend_mode": 1,
                "toon_matcap_power": 4.0,
            },
        ),
        MaterialPreset(
            name="liltoon_cloth",
            category="pbr",
            kind="native_latex",
            label_zh="lilToon 动漫织物 / 服装",
            description_zh="标准双段卡通明暗交界线 + RimShade 与柔和布料质感，还原日系二次元服饰立体感（需前置包）",
            requires_prereq=True,
            aliases=("vrc_cloth", "anime_cloth"),
            shader_defaults={
                "opaque_mode": True,
                "double_sided": True,
                "base_alpha_scale": 1.0,
                "edge_alpha": 1.0,
                "fresnel_strength": 0.0,
                "specular_boost": 0.08,
                "specular_preserve": 0.35,
                "clearcoat_roughness": 0.45,
                "rim_boost": 0.0,
                "rmo_roughness_u8": 175,
                "rmo_metallic_u8": 0,
                "alpha_default_u8": 255,
                "toon_strength": 0.88,
                "toon_shadow_border": 0.50,
                "toon_shadow_blur": 0.08,
                "toon_shadow_color": (0.76, 0.75, 0.82),
                "toon_shadow2_strength": 0.45,
                "toon_shadow2_border": 0.25,
                "toon_shadow2_blur": 0.14,
                "toon_shadow2_color": (0.62, 0.60, 0.70),
                "toon_as_unlit": 0.08,
                "toon_rim_shade_strength": 0.30,
                "toon_rim_shade_border": 0.52,
                "toon_rim_shade_blur": 0.28,
                "toon_rim_shade_color": (0.85, 0.85, 0.92),
            },
        ),
        MaterialPreset(
            name="liltoon_metal",
            category="pbr",
            kind="native_latex",
            label_zh="lilToon 动漫金属 / 漆饰",
            description_zh="高金属度 + MatCap 加色高光斑与锐利边缘光，适合 VRC 卡扣、饰品与机能金属件（需前置包）",
            requires_prereq=True,
            aliases=("vrc_metal", "anime_metal"),
            shader_defaults={
                "opaque_mode": True,
                "double_sided": True,
                "base_alpha_scale": 1.0,
                "edge_alpha": 1.0,
                "fresnel_strength": 0.0,
                "specular_boost": 0.65,
                "specular_preserve": 0.85,
                "clearcoat_roughness": 0.14,
                "rim_boost": 0.04,
                "rmo_roughness_u8": 55,
                "rmo_metallic_u8": 210,
                "alpha_default_u8": 255,
                "toon_strength": 0.75,
                "toon_shadow_border": 0.48,
                "toon_shadow_blur": 0.10,
                "toon_shadow_color": (0.72, 0.74, 0.80),
                "toon_rim_strength": 0.42,
                "toon_rim_color": (1.0, 0.98, 0.92),
                "toon_rim_border": 0.68,
                "toon_rim_blur": 0.18,
                "toon_rim_fresnel_power": 3.5,
                "toon_matcap_strength": 0.45,
                "toon_matcap_color": (1.0, 0.98, 0.94),
                "toon_matcap_blend_mode": 1,
                "toon_matcap_power": 5.5,
            },
        ),
        MaterialPreset(
            name="liltoon_sheer",
            category="translucent",
            kind="native_latex",
            label_zh="lilToon 动漫半透蕾丝 / 丝袜",
            description_zh="lilToon 双段卡通着墨结合连续半透/菲涅尔边缘，适合 VRChat 半透丝袜、轻纱与透明装饰（需前置包）",
            requires_prereq=True,
            aliases=("vrc_sheer", "anime_sheer"),
            shader_defaults={
                "opaque_mode": False,
                "double_sided": True,
                "base_alpha_scale": 0.72,
                "edge_alpha": 0.90,
                "fresnel_power": 2.0,
                "fresnel_strength": 0.95,
                "specular_boost": 0.18,
                "specular_preserve": 0.40,
                "clearcoat_roughness": 0.36,
                "rim_boost": 0.06,
                "rim_power": 2.4,
                "velvet_scatter": 0.18,
                "alpha_min": 0.18,
                "alpha_max": 0.95,
                "rmo_roughness_u8": 115,
                "rmo_metallic_u8": 0,
                "alpha_default_u8": 145,
                "toon_strength": 0.82,
                "toon_shadow_border": 0.50,
                "toon_shadow_blur": 0.12,
                "toon_shadow_color": (0.78, 0.78, 0.85),
                "toon_shadow2_strength": 0.30,
                "toon_shadow2_border": 0.25,
                "toon_shadow2_blur": 0.18,
                "toon_shadow2_color": (0.66, 0.65, 0.74),
                "toon_as_unlit": 0.10,
            },
        ),
    ]
    return {p.name: p for p in items}


MATERIAL_PRESETS: dict[str, MaterialPreset] = _build_presets()

_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _p in MATERIAL_PRESETS.values():
    _ALIAS_TO_CANONICAL[_p.name.lower()] = _p.name
    for _al in _p.aliases:
        _ALIAS_TO_CANONICAL[_al.lower()] = _p.name


def resolve_preset_name(name: str) -> str | None:
    """Resolve a preset name or alias (case-insensitive) to its canonical key."""
    key = str(name or "").strip().lower().replace("-", "_").replace(" ", "_")
    return _ALIAS_TO_CANONICAL.get(key)


def get_material_preset(name: str) -> MaterialPreset | None:
    """Return the `MaterialPreset` for a canonical name or alias, or None."""
    canon = resolve_preset_name(name)
    return MATERIAL_PRESETS.get(canon) if canon is not None else None


def list_material_presets(category: str | None = None) -> list[MaterialPreset]:
    """Return all registered material presets, optionally filtered by category."""
    cat = (category or "").strip().lower()
    out = list(MATERIAL_PRESETS.values())
    if cat:
        out = [p for p in out if p.category == cat]
    return out


def match_material_preset_override(
    overrides: dict[str, str] | None,
    *,
    shape_name: str = "",
    material_name: str = "",
    diffuse_path: str = "",
    source_nif: str = "",
) -> MaterialPreset | None:
    """Match an explicit `cfg.materials.material_presets` mapping entry against a shape.

    Specific substring matches win over `"*"` wildcard; longer substring keys win over shorter ones.
    """
    if not overrides:
        return None
    haystack = " ".join(
        s.lower() for s in (shape_name, material_name, diffuse_path, source_nif) if s
    )
    wildcard_preset: MaterialPreset | None = None
    best_len = -1
    best_preset: MaterialPreset | None = None
    for raw_key, raw_val in overrides.items():
        k = str(raw_key or "").strip().lower()
        v = str(raw_val or "").strip()
        if not k or not v:
            continue
        preset = get_material_preset(v)
        if preset is None:
            continue
        if k in ("*", "all", "default"):
            wildcard_preset = preset
            continue
        if k in haystack and len(k) > best_len:
            best_len = len(k)
            best_preset = preset
    return best_preset if best_preset is not None else wildcard_preset


def match_material_param_overrides(
    param_overrides: dict[str, dict[str, Any]] | None,
    *,
    shape_name: str = "",
    material_name: str = "",
    diffuse_path: str = "",
    source_nif: str = "",
    preset_name: str = "",
) -> dict[str, Any]:
    """Merge matching per-part / per-preset parameter overrides (`material_preset_params`)."""
    if not param_overrides:
        return {}
    haystack = " ".join(
        s.lower() for s in (shape_name, material_name, diffuse_path, source_nif, preset_name) if s
    )
    merged: dict[str, Any] = {}
    # Apply wildcard first, then specific keys from shortest to longest so most specific wins
    specific: list[tuple[int, dict[str, Any]]] = []
    for raw_key, raw_dict in param_overrides.items():
        if not isinstance(raw_dict, dict):
            continue
        k = str(raw_key or "").strip().lower()
        if not k:
            continue
        if k in ("*", "all", "default"):
            merged.update(raw_dict)
        elif k in haystack:
            specific.append((len(k), raw_dict))
    for _, d in sorted(specific, key=lambda x: x[0]):
        merged.update(d)
    return merged


def parse_material_preset_cli_args(items: list[str] | None) -> dict[str, str]:
    """Parse repeatable CLI `--material-preset PART=PRESET` (or `PRESET` for `*`) entries."""
    out: dict[str, str] = {}
    for raw in items or []:
        s = str(raw or "").strip()
        if not s:
            continue
        if "=" in s:
            part, preset_raw = s.split("=", 1)
            part = part.strip() or "*"
            preset_raw = preset_raw.strip()
        else:
            part = "*"
            preset_raw = s
        canon = resolve_preset_name(preset_raw)
        if canon is None:
            valid = ", ".join(sorted(MATERIAL_PRESETS.keys()))
            raise ValueError(f"Unknown material preset '{preset_raw}'. Available: {valid}")
        out[part] = canon
    return out


_SKIP_AUTO_RE = re.compile(
    r"(^|_)(body|skin|head|face|brows?|lash(?:es)?|eyes?|mouth|teeth|tongue|hair|scalp|nails?|hands?|feet|foot)(_|\b)"
    r"|(female|male|3ba|cbbe|bhunp|erin)(body|skin|head|face|brows?|eyes?|mouth|hair|hands?|feet|foot)",
    re.IGNORECASE,
)

_ACCESSORY_OVERRIDE_TOKENS: tuple[str, ...] = (
    "horn",
    "mask",
    "helmet",
    "visor",
    "headphone",
    "earphone",
    "earcup",
    "hat",
    "crown",
    "tiara",
    "glasses",
    "goggle",
    "glove",
    "boot",
    "shoe",
    "heel",
    "sock",
    "stocking",
    "cuff",
    "ring",
    "collar",
    "choker",
    "band",
)


def is_organic_body_shape(shape_name: str = "", shader_type: int = 0) -> bool:
    """Return True when a NIF shape is organic body/head/face/hair/eye geometry to leave untouched."""
    if int(shader_type) in (5, 6, 16):
        return True
    low = (shape_name or "").strip().lower()
    if not low:
        return False
    if not _SKIP_AUTO_RE.search(low):
        return False
    # Allow explicit headwear/footwear/accessory shapes like "Head_Horn", "HeadPhone", "Hand_Glove"
    if any(tok in low for tok in _ACCESSORY_OVERRIDE_TOKENS):
        return False
    return True


_ZERO_PREREQ_DEMOTION: dict[str, str] = {
    "stocking": "satin",
    "silk_sheer": "satin",
    "lace_sheer": "satin",
    "latex": "patent_leather",
    "black_latex": "patent_leather",
    "iridescent_pvc": "patent_leather",
    "crystal_glass": "porcelain",
    "hologram": "cyber_glitch",
    "liltoon_skin": "satin",
    "liltoon_face": "satin",
    "liltoon_hair": "satin",
    "liltoon_cloth": "satin",
    "liltoon_metal": "chrome_metal",
    "liltoon_sheer": "satin",
}


def demote_preset_for_zero_prereq(preset: MaterialPreset | None) -> MaterialPreset | None:
    """Map a prereq-requiring translucent preset to its closest zero-prereq opaque equivalent."""
    if preset is None or not preset.requires_prereq:
        return preset
    fallback_name = _ZERO_PREREQ_DEMOTION.get(preset.name, "patent_leather")
    return MATERIAL_PRESETS.get(fallback_name, MATERIAL_PRESETS["patent_leather"])


def infer_material_preset(
    *,
    shape_name: str = "",
    material_name: str = "",
    diffuse_path: str = "",
    source_nif: str = "",
    is_translucent: bool = False,
    allow_translucent: bool = True,
    shader_type: int = 0,
    flags1: int = 0,
    flags2: int = 0,
    glossiness: float = 80.0,
    specular_strength: float = 1.0,
    has_env_mask: bool = False,
    has_emissive: bool = False,
) -> MaterialPreset | None:
    """Heuristically infer a material preset from Skyrim NIF shader signals and naming.

    Designed to be conservative and skip organic skin/body/head/hair/eye meshes completely.
    When `allow_translucent=False`, never returns a `requires_prereq=True` preset.
    """
    hay_full = " ".join(
        s.lower() for s in (shape_name, material_name, diffuse_path, source_nif) if s
    )
    # Never auto-restyle organic body/head/hair/eye meshes
    if is_organic_body_shape(shape_name, shader_type):
        if not (is_translucent and allow_translucent):
            return None

    def _has_any(tokens: tuple[str, ...]) -> bool:
        return any(tok in hay_full for tok in tokens)

    if is_translucent:
        if not allow_translucent:
            return None
        if _has_any(("hologram", "holo_", "_holo", "shield", "energy_field", "projection")):
            return MATERIAL_PRESETS["hologram"]
        if _has_any(("iridescent", "laser", "prism", "aurora", "holographic", "rainbow_pvc")):
            return MATERIAL_PRESETS["iridescent_pvc"]
        if _has_any(("crystal", "glass", "gem", "jewel", "visor", "jelly", "diamond", "lens")):
            return MATERIAL_PRESETS["crystal_glass"]
        if _has_any(("stocking", "pantyhose", "tights", "thighhigh", "nylon", "fishnet", "legging", "sock", "inner_t", "inner.t")):
            return MATERIAL_PRESETS["stocking"]
        if _has_any(("lace", "netting", "mesh_sheer", "meshnet", "veil")):
            return MATERIAL_PRESETS["lace_sheer"]
        if _has_any(("silk", "chiffon", "gauze", "organza", "sheer", "tulle")):
            return MATERIAL_PRESETS["silk_sheer"]
        return MATERIAL_PRESETS["latex"]

    # Opaque surface keyword signals
    if _has_any(("glitch", "cyber_glitch")):
        return MATERIAL_PRESETS["cyber_glitch"]
    if has_emissive and _has_any(("rainbow", "prism_glow", "rgb_neon")):
        return MATERIAL_PRESETS["neon_rainbow"]
    if has_emissive and _has_any(("flicker", "spark", "arc_neon")):
        return MATERIAL_PRESETS["neon_flicker"]
    if has_emissive and _has_any(("neon", "tube", "glow", "light", "cyber")):
        return MATERIAL_PRESETS["neon_wave"]
    if _has_any(("chrome", "mirror_metal", "polished_metal", "spike")):
        return MATERIAL_PRESETS["chrome_metal"]
    if _has_any((
        "metal", "steel", "iron", "armor", "plate", "buckle", "clasp", "zipper",
        "chain", "stud", "ring", "gold", "silver", "brass", "alloy", "titanium",
        "cuirass", "pauldron",
    )):
        return MATERIAL_PRESETS["chrome_metal"] if glossiness >= 140.0 else MATERIAL_PRESETS["brushed_metal"]
    if _has_any(("patent", "latex", "vinyl", "pvc", "wetlook", "glossy")):
        return MATERIAL_PRESETS["patent_leather"]
    if _has_any(("porcelain", "ceramic", "enamel", "lacquer", "mecha", "headphone", "earphone", "earcup", "wing", "horn", "visor")):
        return MATERIAL_PRESETS["porcelain"]
    if _has_any(("leather", "strap", "belt", "holster", "harness", "boot", "heel", "sole", "glove", "collar", "choker", "cuff", "pouch")):
        return MATERIAL_PRESETS["leather"]
    if _has_any(("velvet", "suede", "plush", "velour", "corset", "bodice", "fur")):
        return MATERIAL_PRESETS["velvet"]
    if _has_any(("satin", "silk", "ribbon", "tights", "legging", "bodysuit", "stocking")):
        return MATERIAL_PRESETS["satin"]

    # Pure Skyrim NIF shader property signals (when names are generic like "Top_01" / "Part_A")
    if shader_type == 1 or (flags1 & SLSF1_ENVIRONMENT_MAPPING):
        if has_env_mask or glossiness >= 115.0 or specular_strength >= 1.4:
            return MATERIAL_PRESETS["chrome_metal"] if glossiness >= 150.0 else MATERIAL_PRESETS["brushed_metal"]
    if (flags1 & SLSF1_SPECULAR) and glossiness >= 140.0 and specular_strength >= 1.6:
        return MATERIAL_PRESETS["patent_leather"]
    if (flags2 & SLSF2_SOFT_LIGHTING) or (flags2 & SLSF2_RIM_LIGHTING):
        return MATERIAL_PRESETS["velvet"] if glossiness < 45.0 else MATERIAL_PRESETS["satin"]

    return None


@dataclass(frozen=True)
class OutfitMaterialProfile:
    """Curated outfit-level material upgrade bundle targeting a flagship Skyrim mod theme."""

    name: str
    label_zh: str
    description_zh: str
    outfit_hints: tuple[str, ...]
    zero_prereq: bool
    preset_map: dict[str, str]
    param_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    emissive_anim_mode: str = ""
    aliases: tuple[str, ...] = ()


def _build_outfit_profiles() -> dict[str, OutfitMaterialProfile]:
    profiles = [
        OutfitMaterialProfile(
            name="cat_walker",
            label_zh="Cat Walker 战术街头 PBR 升级",
            description_zh=(
                "零前置包写实战术材质：靴子/腰带/绑带走细粒皮革，卡扣/拉链/金属件走拉丝金属，"
                "耳机外壳走瓷釉漆面，紧身衣/连裤袜与夹克走柔和缎面布料，尾巴走丝绒质感"
            ),
            outfit_hints=("cat_walker", "cat walker", "catwalker"),
            zero_prereq=True,
            aliases=("catwalker",),
            preset_map={
                "boots": "leather",
                "boot": "leather",
                "belt": "leather",
                "strap": "leather",
                "holster": "leather",
                "pouch": "leather",
                "bag": "leather",
                "glove": "leather",
                "buckle": "brushed_metal",
                "clasp": "brushed_metal",
                "zipper": "brushed_metal",
                "metal": "brushed_metal",
                "ring": "brushed_metal",
                "chain": "brushed_metal",
                "stud": "brushed_metal",
                "headphone": "porcelain",
                "earphone": "porcelain",
                "earcup": "porcelain",
                "visor": "porcelain",
                "tights": "satin",
                "tight": "satin",
                "legging": "satin",
                "stocking": "satin",
                "bodysuit": "satin",
                "suit": "satin",
                "inner": "satin",
                "top": "satin",
                "shirt": "satin",
                "jacket": "satin",
                "coat": "satin",
                # `Cat Walker Pants_1.nif` / `Chest Rig_1.nif` ship no keyword the map above covers,
                # so the whole lower-body suit and the chest harness silently stayed vanilla PBR.
                "pants": "satin",
                "chest rig": "leather",
                # Leg knives live inside `Boots_1.nif`, whose name matches `boots`; `knife leg` is
                # longer so it wins the specificity tie-break.
                "knife leg": "brushed_metal",
                "knife": "brushed_metal",
                "necklace": "brushed_metal",
                "piercing": "brushed_metal",
                "tail": "velvet",
                "plush": "velvet",
                "fur": "velvet",
            },
            param_overrides={
                "jacket": {"roughness": 0.44, "subsurface_intensity": 0.14, "clearcoat_intensity": 0.0},
                "coat": {"roughness": 0.44, "subsurface_intensity": 0.14, "clearcoat_intensity": 0.0},
                "headphone": {"roughness": 0.14, "clearcoat_intensity": 0.78},
            },
        ),
        OutfitMaterialProfile(
            name="dark_rebel",
            label_zh="Dark Rebel 哥特漆皮与镀铬金属升级",
            description_zh=(
                "零前置包暗黑哥特材质：绑带高跟靴走高光漆皮，胸带/项圈/手套走战术皮纹，"
                "链条/铆钉/金属扣走镜面镀铬，束腰/裙摆走暗色丝绒，内搭走哑光缎面"
            ),
            outfit_hints=("dark_rebel", "dark rebel", "darkrebel"),
            zero_prereq=True,
            aliases=("darkrebel",),
            preset_map={
                "boots": "patent_leather",
                "boot": "patent_leather",
                "heel": "patent_leather",
                "sole": "patent_leather",
                "strap": "leather",
                "harness": "leather",
                "belt": "leather",
                "collar": "leather",
                "choker": "leather",
                "glove": "leather",
                "cuff": "leather",
                "bracer": "leather",
                "garter": "leather",
                "chain": "chrome_metal",
                "buckle": "chrome_metal",
                "stud": "chrome_metal",
                "spike": "chrome_metal",
                "ring": "chrome_metal",
                "metal": "chrome_metal",
                "clasp": "chrome_metal",
                "zipper": "brushed_metal",
                "corset": "velvet",
                "bodice": "velvet",
                "skirt": "velvet",
                "dress": "velvet",
                "ribbon": "velvet",
                "bow": "velvet",
                "top": "satin",
                "inner": "satin",
                "tight": "satin",
                "stocking": "satin",
                "pant": "satin",
                "short": "satin",
                # `Dark Rebel`'s outer jacket / bodysuit / kneepads matched no rule and fell through to
                # the heuristic tier (jacket even landed on brushed_metal); pin them to the profile intent.
                "jacket": "satin",
                "coat": "satin",
                "bodysuit": "satin",
                "knee": "leather",
            },
            param_overrides={
                "boot": {"roughness": 0.15, "clearcoat_intensity": 0.88},
                "corset": {"roughness": 0.72, "subsurface_intensity": 0.40},
            },
        ),
        OutfitMaterialProfile(
            name="nightveil_trancer",
            label_zh="NightveilTrancer 赛博机甲瓷釉与微纤维黑丝升级",
            description_zh=(
                "复用半透明前置包：半透明内搭/丝袜(inner_t)升级为掠射菲涅尔微纤维丝袜，"
                "机甲/翅膀/角/外套硬甲细节升级为黑白瓷釉漆面，靴子与尾巴走高光漆皮，发光层走流光霓虹"
            ),
            outfit_hints=("nightveil", "trancer", "夜幕幻舞"),
            zero_prereq=False,
            emissive_anim_mode="wave",
            aliases=("nightveil", "trancer"),
            preset_map={
                "inner_t": "stocking",
                "inner.t": "stocking",
                "_trans": "stocking",
                "translucent": "stocking",
                "stocking": "stocking",
                "tights": "stocking",
                "jacket_details": "porcelain",
                "mecha": "porcelain",
                "wings": "porcelain",
                "wing": "porcelain",
                "head_horn": "porcelain",
                "horns": "porcelain",
                "horn": "porcelain",
                "armor": "porcelain",
                "plate": "porcelain",
                "visor": "porcelain",
                "metal": "chrome_metal",
                "buckle": "chrome_metal",
                "joint": "chrome_metal",
                "frame": "brushed_metal",
                "boots": "patent_leather",
                "boot": "patent_leather",
                "tail": "patent_leather",
                "glove": "patent_leather",
                "jacket": "satin",
                "inner": "satin",
                "leg": "satin",
                "suit": "satin",
            },
            param_overrides={
                "stocking": {"base_alpha_scale": 0.92, "edge_alpha": 0.88, "velvet_scatter": 0.42},
                "porcelain": {"roughness": 0.13, "clearcoat_intensity": 0.84},
            },
        ),
        OutfitMaterialProfile(
            name="evilfall_re",
            label_zh="EvilFall Re 原汁原味黑胶与青蓝流光升级",
            description_zh=(
                "复用半透明前置包：保留原始黑胶/半透 PVC 审美，半透外套走清漆乳胶，"
                "暗色紧身衣(__sheer)走高光黑胶，不透明靴/手套/面罩/主体(.m)走高光漆皮，灯管(.l)走脉冲流光霓虹"
            ),
            outfit_hints=("evilfall", "efr_"),
            zero_prereq=False,
            emissive_anim_mode="pulse_wave",
            aliases=("evilfall", "efr"),
            preset_map={
                "__sheer": "black_latex",
                "efr_jacket.j": "latex",
                "jacket.j": "latex",
                "efr_glove.t": "latex",
                "glove.t": "latex",
                "efr_mainsuit.t": "black_latex",
                "mainsuit.t": "black_latex",
                "efr_jacket.l": "neon_wave",
                "efr_mainsuit.l": "neon_wave",
                "efr_boots.l": "neon_wave",
                "efr_gloves.l": "neon_wave",
                "efr_glove.l": "neon_wave",
                "efr_mask.l": "neon_wave",
                "efr_hipdress.l": "neon_wave",
                "jacket.l": "neon_wave",
                "mainsuit.l": "neon_wave",
                "boots.l": "neon_wave",
                "gloves.l": "neon_wave",
                "glove.l": "neon_wave",
                "mask.l": "neon_wave",
                "hipdress.l": "neon_wave",
                "light b.dds": "neon_wave",
                "light w.dds": "neon_wave",
                "light r.dds": "neon_wave",
                "light p.dds": "neon_wave",
                "light g.dds": "neon_wave",
                "light.dds": "neon_wave",
                "efr_boots.m": "patent_leather",
                "efr_gloves.m": "patent_leather",
                "efr_glove.m": "patent_leather",
                "efr_mask.m": "patent_leather",
                "efr_mainsuit.m": "patent_leather",
                "efr_hipdress.m": "patent_leather",
                "boots.m": "patent_leather",
                "gloves.m": "patent_leather",
                "glove.m": "patent_leather",
                "mask.m": "patent_leather",
                "mainsuit.m": "patent_leather",
                "hipdress.m": "patent_leather",
                # The outfit's remaining opaque `.m` shells are named `Shoes`/`Jacket`/`Mask_*`/`*Toy`,
                # none of which the `boots`/`mask` keys above match, so they stayed vanilla PBR.
                "shoes.m": "patent_leather",
                "jacket.m": "patent_leather",
                "tail.m": "patent_leather",
                "ear.m": "patent_leather",
                "mask_armar.m": "patent_leather",
                "mask_main.m": "patent_leather",
                "masktube.m": "patent_leather",
                "breasttoy.m": "patent_leather",
                "breasttube.m": "patent_leather",
                "analtoy.m": "patent_leather",
                "urinecollector.m": "patent_leather",
            },
            param_overrides={
                "efr_jacket.j": {"edge_alpha": 0.90, "clearcoat_roughness": 0.09},
                "efr_boots.m": {"roughness": 0.16, "clearcoat_intensity": 0.85},
            },
        ),
        OutfitMaterialProfile(
            name="evilfall_re_cyber",
            label_zh="EvilFall Re 赛博镭射手套与彩虹霓虹升级",
            description_zh=(
                "复用半透明前置包：外套主体(.j)保持清漆乳胶半透原味（不再上镭射炫彩），"
                "仅手套(.t)保留视角薄膜干涉镭射炫彩 PVC，灯管(.l)升级为 RGB 彩虹流动霓虹，"
                "面罩/手套走高光瓷釉，暗色紧身衣(__sheer)保持湿滑黑胶"
            ),
            outfit_hints=(),
            zero_prereq=False,
            emissive_anim_mode="rainbow",
            aliases=("evilfall_cyber", "evilfall_iridescent", "efr_cyber"),
            preset_map={
                "__sheer": "black_latex",
                # Cyber 2.0: the jacket shell stays translucent clearcoat latex — a full-body
                # iridescent film hid the original PVC transparency and read as "rainbow coat".
                "efr_jacket.j": "latex",
                "jacket.j": "latex",
                "efr_glove.t": "iridescent_pvc",
                "glove.t": "iridescent_pvc",
                "efr_mainsuit.t": "black_latex",
                "mainsuit.t": "black_latex",
                "efr_jacket.l": "neon_rainbow",
                "efr_mainsuit.l": "neon_rainbow",
                "efr_boots.l": "neon_rainbow",
                "efr_gloves.l": "neon_rainbow",
                "efr_glove.l": "neon_rainbow",
                "efr_mask.l": "neon_rainbow",
                "efr_hipdress.l": "neon_rainbow",
                "jacket.l": "neon_rainbow",
                "mainsuit.l": "neon_rainbow",
                "boots.l": "neon_rainbow",
                "gloves.l": "neon_rainbow",
                "glove.l": "neon_rainbow",
                "mask.l": "neon_rainbow",
                "hipdress.l": "neon_rainbow",
                "light b.dds": "neon_rainbow",
                "light w.dds": "neon_rainbow",
                "light r.dds": "neon_rainbow",
                "light p.dds": "neon_rainbow",
                "light g.dds": "neon_rainbow",
                "light.dds": "neon_rainbow",
                "efr_mask.m": "porcelain",
                "mask.m": "porcelain",
                "efr_gloves.m": "porcelain",
                "efr_glove.m": "porcelain",
                "gloves.m": "porcelain",
                "glove.m": "porcelain",
                "efr_boots.m": "patent_leather",
                "efr_mainsuit.m": "patent_leather",
                "efr_hipdress.m": "patent_leather",
                "boots.m": "patent_leather",
                "mainsuit.m": "patent_leather",
                "hipdress.m": "patent_leather",
                # Cyber variant: every face-covering shell becomes glazed porcelain, the rest stays PVC.
                "shoes.m": "patent_leather",
                "jacket.m": "patent_leather",
                "tail.m": "patent_leather",
                "ear.m": "patent_leather",
                "mask_armar.m": "porcelain",
                "mask_main.m": "porcelain",
                "masktube.m": "porcelain",
                "breasttoy.m": "patent_leather",
                "breasttube.m": "patent_leather",
                "analtoy.m": "patent_leather",
                "urinecollector.m": "patent_leather",
            },
            param_overrides={
                "iridescent_pvc": {"iridescence_strength": 0.90, "edge_alpha": 0.92, "clearcoat_roughness": 0.08},
                "porcelain": {"roughness": 0.14, "clearcoat_intensity": 0.85},
                # Jacket back on translucent latex: match the `evilfall_re` clearcoat tuning.
                "efr_jacket.j": {"edge_alpha": 0.90, "clearcoat_roughness": 0.09},
                "jacket.j": {"edge_alpha": 0.90, "clearcoat_roughness": 0.09},
            },
        ),
        OutfitMaterialProfile(
            name="vrc_liltoon",
            label_zh="VRChat / lilToon 动漫渲染方案",
            description_zh=(
                "使用原生 lilToon 卡通着色（双段柔影、AsUnlit 提亮、RimShade、背光与 MatCap 高光）"
                "按部位自动匹配皮肤/脸部/头发/织物/金属/半透薄纱（自动产出共享前置包）"
            ),
            outfit_hints=("vrc", "liltoon", "milltina", "airi", "cian"),
            zero_prereq=False,
            aliases=("liltoon", "anime_vrc", "vrc_anime"),
            preset_map={
                "face": "liltoon_face",
                "head": "liltoon_face",
                "eye": "liltoon_face",
                "lash": "liltoon_face",
                "skin": "liltoon_skin",
                "body": "liltoon_skin",
                "hand": "liltoon_skin",
                "foot": "liltoon_skin",
                "hair": "liltoon_hair",
                "ear": "liltoon_hair",
                "tail": "liltoon_hair",
                "metal": "liltoon_metal",
                "buckle": "liltoon_metal",
                "chain": "liltoon_metal",
                "clasp": "liltoon_metal",
                "zipper": "liltoon_metal",
                "sheer": "liltoon_sheer",
                "veil": "liltoon_sheer",
                "stocking": "liltoon_sheer",
                "lace": "liltoon_sheer",
                "tights": "liltoon_sheer",
                "*": "liltoon_cloth",
            },
        ),
    ]
    return {p.name: p for p in profiles}


OUTFIT_MATERIAL_PROFILES: dict[str, OutfitMaterialProfile] = _build_outfit_profiles()

_PROFILE_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _prof in OUTFIT_MATERIAL_PROFILES.values():
    _PROFILE_ALIAS_TO_CANONICAL[_prof.name.lower()] = _prof.name
    for _al in _prof.aliases:
        _PROFILE_ALIAS_TO_CANONICAL[_al.lower()] = _prof.name


def resolve_profile_name(name: str) -> str | None:
    """Resolve an outfit material profile name or alias (case-insensitive) to its canonical key."""
    key = str(name or "").strip().lower().replace("-", "_").replace(" ", "_")
    return _PROFILE_ALIAS_TO_CANONICAL.get(key)


def get_outfit_material_profile(name: str) -> OutfitMaterialProfile | None:
    """Return the `OutfitMaterialProfile` for a canonical name or alias, or None."""
    canon = resolve_profile_name(name)
    return OUTFIT_MATERIAL_PROFILES.get(canon) if canon is not None else None


def list_outfit_material_profiles() -> list[OutfitMaterialProfile]:
    """Return all registered curated outfit material profiles."""
    return list(OUTFIT_MATERIAL_PROFILES.values())


def suggest_outfit_material_profile(
    *,
    config_name: str = "",
    outfit_mod_dir: str = "",
    extra_text: str = "",
) -> OutfitMaterialProfile | None:
    """Auto-suggest a matching curated outfit material profile from config name or outfit directory."""
    hay = " ".join(s.lower() for s in (config_name, outfit_mod_dir, extra_text) if s)
    if not hay:
        return None
    for prof in OUTFIT_MATERIAL_PROFILES.values():
        if prof.outfit_hints and any(h.lower() in hay for h in prof.outfit_hints):
            return prof
    return None


def resolve_effective_material_preset(
    *,
    shape_name: str = "",
    material_name: str = "",
    diffuse_path: str = "",
    source_nif: str = "",
    explicit_presets: dict[str, str] | None = None,
    profile_name: str = "",
    auto_presets: bool = False,
    zero_prereq: bool = False,
    is_translucent: bool = False,
    is_translucent_net: bool = False,
    is_cutout_decal: bool = False,
    is_face: bool = False,
    shader_type: int = 0,
    flags1: int = 0,
    flags2: int = 0,
    glossiness: float = 80.0,
    specular_strength: float = 1.0,
    has_env_mask: bool = False,
    has_emissive: bool = False,
) -> tuple[MaterialPreset | None, str]:
    """Unified material preset precedence resolver.

    Priority:
      1. Explicit `material_presets` override (`source="explicit"`)
      2. Curated `material_profile` mapping (`source="profile"`)
      3. Heuristic `auto_material_presets` classifier (`source="auto"`)

    Enforces:
      - Organic face/body/hair/eye shapes & companion `__net` / alpha-cutout decals are skipped
        by profile and auto tiers (only explicit user overrides can touch them).
      - When `zero_prereq=True` or the active profile sets `zero_prereq=True`, any preset with
        `requires_prereq=True` is demoted to its closest zero-prereq opaque equivalent.
    """
    profile = get_outfit_material_profile(profile_name) if profile_name else None
    eff_zero_prereq = bool(zero_prereq or (profile is not None and profile.zero_prereq))

    # 1. Explicit per-part / wildcard override
    exp = match_material_preset_override(
        explicit_presets,
        shape_name=shape_name,
        material_name=material_name,
        diffuse_path=diffuse_path,
        source_nif=source_nif,
    )
    if exp is not None:
        if eff_zero_prereq and exp.requires_prereq:
            exp = demote_preset_for_zero_prereq(exp)
        return exp, "explicit"

    # Protect organic body/head/hair/eye and companion cutout/net shells from profile/auto rules
    if is_face or is_translucent_net or is_cutout_decal:
        return None, "none"
    if is_organic_body_shape(shape_name, shader_type) and not is_translucent:
        return None, "none"

    # 2. Curated outfit profile mapping
    if profile is not None:
        prof_preset = match_material_preset_override(
            profile.preset_map,
            shape_name=shape_name,
            material_name=material_name,
            diffuse_path=diffuse_path,
            source_nif=source_nif,
        )
        if prof_preset is not None:
            if eff_zero_prereq and prof_preset.requires_prereq:
                prof_preset = demote_preset_for_zero_prereq(prof_preset)
            return prof_preset, "profile"

    # 3. Heuristic auto-classifier
    if auto_presets:
        inferred = infer_material_preset(
            shape_name=shape_name,
            material_name=material_name,
            diffuse_path=diffuse_path,
            source_nif=source_nif,
            is_translucent=is_translucent,
            allow_translucent=not eff_zero_prereq,
            shader_type=shader_type,
            flags1=flags1,
            flags2=flags2,
            glossiness=glossiness,
            specular_strength=specular_strength,
            has_env_mask=has_env_mask,
            has_emissive=has_emissive,
        )
        if inferred is not None:
            if eff_zero_prereq and inferred.requires_prereq:
                inferred = demote_preset_for_zero_prereq(inferred)
            return inferred, "auto"

    return None, "none"


def resolve_effective_param_overrides(
    *,
    profile_name: str = "",
    user_param_overrides: dict[str, dict[str, Any]] | None = None,
    shape_name: str = "",
    material_name: str = "",
    diffuse_path: str = "",
    source_nif: str = "",
    preset_name: str = "",
) -> dict[str, Any]:
    """Layer parameter overrides: `profile.param_overrides` < `user material_preset_params`."""
    merged: dict[str, Any] = {}
    profile = get_outfit_material_profile(profile_name) if profile_name else None
    if profile is not None and profile.param_overrides:
        merged.update(
            match_material_param_overrides(
                profile.param_overrides,
                shape_name=shape_name,
                material_name=material_name,
                diffuse_path=diffuse_path,
                source_nif=source_nif,
                preset_name=preset_name,
            )
        )
    if user_param_overrides:
        merged.update(
            match_material_param_overrides(
                user_param_overrides,
                shape_name=shape_name,
                material_name=material_name,
                diffuse_path=diffuse_path,
                source_nif=source_nif,
                preset_name=preset_name,
            )
        )
    return merged


def evaluate_shape_material_recommendations(
    shape_records: list[dict[str, Any]],
    *,
    profile_name: str = "",
    explicit_presets: dict[str, str] | None = None,
    auto_presets: bool = True,
    zero_prereq: bool = False,
) -> dict[str, Any]:
    """Pure-Python recommendation evaluator shared by `recommend-materials` CLI and unit tests.

    Each entry in `shape_records` should supply keys like `shape_name`, `source_nif`,
    `diffuse_path`, `shader_type`, `flags1`, `flags2`, `glossiness`, `specular_strength`,
    `has_alpha_blend`, `has_alpha_test`, `has_env_mask`, `has_emissive`, `is_translucent`,
    `is_translucent_net`, `is_cutout_decal`, `is_sheer_cup`, `is_face`.
    """
    profile = get_outfit_material_profile(profile_name) if profile_name else None
    eff_zero_prereq = bool(zero_prereq or (profile is not None and profile.zero_prereq))

    rows: list[dict[str, Any]] = []
    recommended_presets: dict[str, str] = {}
    upgraded_count = 0
    skipped_organic_count = 0
    requires_prereq = False

    for rec in shape_records:
        sname = str(rec.get("shape_name") or "")
        snif = str(rec.get("source_nif") or "")
        dpath = str(rec.get("diffuse_path") or "")
        sh_type = int(rec.get("shader_type", 0) or 0)
        flags1 = int(rec.get("flags1", 0) or 0)
        flags2 = int(rec.get("flags2", 0) or 0)
        gloss_raw = rec.get("glossiness")
        gloss = 80.0 if gloss_raw is None else float(gloss_raw)
        spec_raw = rec.get("specular_strength")
        spec_str = 1.0 if spec_raw is None else float(spec_raw)
        has_ab = bool(rec.get("has_alpha_blend", False))
        has_at = bool(rec.get("has_alpha_test", False))
        has_env = bool(rec.get("has_env_mask", False))
        has_em = bool(rec.get("has_emissive", False))
        is_net = bool(rec.get("is_translucent_net", False) or sname.lower().endswith("__net"))
        is_sheer = bool(rec.get("is_sheer_cup", False) or sname.lower().endswith("__sheer"))
        # Callers that decoded the diffuse (the advisor does) hand us a texture-driven verdict; honour
        # it instead of re-deriving from the raw `SLSF1_Alpha_Test` flag, which SSE outfits leave set
        # on opaque cloth and which would otherwise block every curated profile rule.
        if "is_cutout_decal" in rec:
            is_cutout = bool(rec.get("is_cutout_decal"))
        else:
            is_cutout = bool(has_at and not has_ab)
        if "is_translucent" in rec:
            is_trans = bool(rec.get("is_translucent"))
        else:
            is_trans = bool(has_ab and not has_at and not is_net)
        is_face = bool(rec.get("is_face", False))
        is_organic = bool(is_face or (is_organic_body_shape(sname, sh_type) and not is_trans))

        signals: list[str] = []
        if is_trans:
            signals.append("alpha_blend")
        if is_cutout:
            signals.append("alpha_test")
        if is_net:
            signals.append("mesh_net")
        if is_sheer:
            signals.append("sheer_cup")
        if has_env or (flags1 & SLSF1_ENVIRONMENT_MAPPING) or sh_type == 1:
            signals.append("env_map")
        if has_em:
            signals.append("emissive")
        if gloss >= 120.0:
            signals.append(f"gloss={gloss:.0f}")

        if is_organic:
            skipped_organic_count += 1
            current_path = "skin_or_body"
        elif is_net:
            current_path = "alphaclip_net"
        elif is_cutout:
            current_path = "alphaclip_decal"
        elif is_sheer:
            current_path = "native_latex(black_sheer)" if not eff_zero_prereq else "glossy_latex"
        elif is_trans:
            current_path = "native_latex(default)" if not eff_zero_prereq else "dither_opaque"
        elif has_em:
            current_path = "native_anim_emissive"
        else:
            current_path = "standard_vmt_pbr"

        preset, source = resolve_effective_material_preset(
            shape_name=sname,
            diffuse_path=dpath,
            source_nif=snif,
            explicit_presets=explicit_presets,
            profile_name=profile.name if profile is not None else "",
            auto_presets=auto_presets,
            zero_prereq=eff_zero_prereq,
            is_translucent=is_trans,
            is_translucent_net=is_net,
            is_cutout_decal=is_cutout,
            is_face=is_face,
            shader_type=sh_type,
            flags1=flags1,
            flags2=flags2,
            glossiness=gloss,
            specular_strength=spec_str,
            has_env_mask=has_env,
            has_emissive=has_em,
        )

        shape_prereq = bool(
            (preset is not None and preset.requires_prereq)
            or (preset is None and (is_trans or is_sheer) and not eff_zero_prereq)
        )
        if shape_prereq:
            requires_prereq = True

        if preset is not None:
            upgraded_count += 1
            if sname and sname not in recommended_presets:
                recommended_presets[sname] = preset.name

        rows.append(
            {
                "shape_name": sname,
                "source_nif": snif,
                "diffuse_path": dpath,
                "signals": signals,
                "current_path": current_path,
                "recommended_preset": preset.name if preset is not None else "",
                "recommended_label": preset.label_zh if preset is not None else "",
                "recommended_kind": preset.kind if preset is not None else "",
                "source": source,
                "requires_prereq": shape_prereq,
                "is_organic": is_organic,
            }
        )

    return {
        "profile": profile.name if profile is not None else "",
        "profile_label": profile.label_zh if profile is not None else "",
        "emissive_anim_mode": profile.emissive_anim_mode if profile is not None else "",
        "zero_prereq": eff_zero_prereq,
        "requires_prereq": requires_prereq,
        "total_shapes": len(shape_records),
        "upgraded_count": upgraded_count,
        "skipped_organic_count": skipped_organic_count,
        "recommended_presets": recommended_presets,
        "shapes": rows,
    }


def liltoon_profile_to_shader_params(
    profile: dict[str, Any],
    *,
    zero_prereq: bool = False,
) -> dict[str, Any]:
    """Translate an extracted Unity `liltoon_mat.extract_liltoon_shader_profile` dict into
    HD2 shader parameters (shared by `materials.py` and pure-Python unit tests).

    Returns a dictionary whose `"kind"` is:
      - `"native_latex"` (with `"shader_defaults"` containing `opaque_mode`, `toon_*`,
        `rmo_roughness_u8`, `rmo_metallic_u8`, `cutout_alpha_threshold`, `emissive_rgb`, etc.)
        when `zero_prereq=False`.
      - `"alphaclip"` or `"advanced_pbr"` when `zero_prereq=True`.
    """
    surf_mode = str(profile.get("surface_mode") or "OPAQUE").upper()
    cutoff = max(0.0, min(1.0, float(profile.get("cutoff", 0.5))))
    double_sided = bool(profile.get("double_sided", False))
    color_a = float((profile.get("color") or (1.0, 1.0, 1.0, 1.0))[3])
    use_refl = bool(profile.get("use_reflection", False))
    smoothness = max(0.0, min(1.0, float(profile.get("smoothness", 0.0))))
    metallic = max(0.0, min(1.0, float(profile.get("metallic", 0.0))))
    if use_refl:
        roughness = max(0.08, min(0.95, 1.0 - smoothness * 0.85))
        eff_metallic = metallic
    else:
        roughness = 0.72
        eff_metallic = 0.0

    use_em = bool(profile.get("use_emission", False))
    em_col_raw = profile.get("emission_color") or (1.0, 1.0, 1.0, 1.0)
    em_blend = max(0.0, min(1.0, float(profile.get("emission_blend", 1.0))))
    em_strength = max(float(em_col_raw[0]), float(em_col_raw[1]), float(em_col_raw[2])) * em_blend
    em_rgb = (float(em_col_raw[0]), float(em_col_raw[1]), float(em_col_raw[2]))
    em_intensity = min(4.0, em_strength * 1.4) if (use_em and em_strength > 0.02) else 0.0

    use_shadow = bool(profile.get("use_shadow", False))
    shadow_str = max(0.0, min(1.0, float(profile.get("shadow_strength", 0.0))))
    toon_strength = max(0.35, shadow_str) if use_shadow else 0.25

    if zero_prereq:
        if surf_mode == "CUTOUT":
            return {
                "kind": "alphaclip",
                "opacity_threshold": cutoff,
                "roughness": roughness,
                "metallic": eff_metallic,
                "emissive_intensity": em_intensity,
                "emissive_color": em_rgb,
            }
        # Zero-prereq opaque/blend fallback via HD2 advanced.material (soft SSS wrap approximates anime ramp)
        as_unlit = max(0.0, min(1.0, float(profile.get("as_unlit", 0.0))))
        return {
            "kind": "advanced_pbr",
            "roughness": max(0.22, roughness) if not use_refl else roughness,
            "metallic": eff_metallic,
            "clearcoat_intensity": 0.45 if (use_refl and smoothness > 0.55) else 0.05,
            "clearcoat_roughness": max(0.10, 1.0 - smoothness),
            "subsurface_intensity": max(0.20, min(0.65, 0.35 + 0.3 * as_unlit)),
            "subsurface_wrap": 0.45,
            "subsurface_diffusion": 0.72,
            "subsurface_thickness": 0.30,
            "micro_ao_intensity": 0.12,
            "emissive_intensity": em_intensity,
            "emissive_color": em_rgb,
        }

    is_blend = surf_mode == "BLEND"
    is_cutout = surf_mode == "CUTOUT"
    opaque_mode = not is_blend

    rmo_r_u8 = int(max(12, min(245, round(roughness * 255.0))))
    rmo_m_u8 = int(max(0, min(255, round(eff_metallic * 255.0))))

    s1_col = profile.get("shadow_color") or (0.82, 0.76, 0.85)
    s2_col = profile.get("shadow2_color") or (0.68, 0.62, 0.74)
    rs_col = profile.get("rim_shade_color") or (0.75, 0.70, 0.80)
    bl_col = profile.get("backlight_color") or (1.0, 0.96, 0.92)
    rim_col = profile.get("rim_color") or (1.0, 1.0, 1.0)
    mc_col = profile.get("matcap_color") or (1.0, 1.0, 1.0)

    mc_str = float(profile.get("matcap_strength", 0.0)) * float(profile.get("matcap_blend", 1.0)) if profile.get("use_matcap") else 0.0

    shader_defaults: dict[str, Any] = {
        "opaque_mode": opaque_mode,
        "double_sided": bool(double_sided or is_blend or is_cutout),
        "cutout_alpha_threshold": cutoff if is_cutout else 0.0,
        "base_alpha_scale": color_a if is_blend else 1.0,
        "edge_alpha": max(0.85, color_a) if is_blend else 1.0,
        "fresnel_power": 2.2 if is_blend else 1.0,
        "fresnel_strength": 0.90 if is_blend else 0.0,
        "specular_boost": (0.15 + 0.55 * smoothness) if use_refl else 0.06,
        "specular_preserve": 0.35 + 0.50 * eff_metallic if use_refl else 0.25,
        "clearcoat_roughness": max(0.12, roughness),
        "rim_boost": 0.04 if is_blend else 0.0,
        "rim_power": 2.6,
        "rmo_roughness_u8": rmo_r_u8,
        "rmo_metallic_u8": rmo_m_u8,
        "alpha_default_u8": int(max(32, min(255, round(color_a * 255.0)))) if is_blend else 255,
        "toon_strength": toon_strength,
        "toon_shadow_border": float(profile.get("shadow_border", 0.5)),
        "toon_shadow_blur": float(profile.get("shadow_blur", 0.1)),
        "toon_shadow_color": (float(s1_col[0]), float(s1_col[1]), float(s1_col[2])),
        "toon_shadow2_strength": float(profile.get("shadow2_strength", 0.0)) if use_shadow else 0.0,
        "toon_shadow2_border": float(profile.get("shadow2_border", 0.35)),
        "toon_shadow2_blur": float(profile.get("shadow2_blur", 0.15)),
        "toon_shadow2_color": (float(s2_col[0]), float(s2_col[1]), float(s2_col[2])),
        "toon_as_unlit": float(profile.get("as_unlit", 0.0)),
        "toon_rim_shade_strength": float(profile.get("rim_shade_strength", 0.0)) if profile.get("use_rim_shade") else 0.0,
        "toon_rim_shade_border": float(profile.get("rim_shade_border", 0.5)),
        "toon_rim_shade_blur": float(profile.get("rim_shade_blur", 0.3)),
        "toon_rim_shade_color": (float(rs_col[0]), float(rs_col[1]), float(rs_col[2])),
        "toon_backlight_strength": float(profile.get("backlight_strength", 0.0)) if profile.get("use_backlight") else 0.0,
        "toon_backlight_border": float(profile.get("backlight_border", 0.35)),
        "toon_backlight_color": (float(bl_col[0]), float(bl_col[1]), float(bl_col[2])),
        "toon_rim_strength": float(profile.get("rim_strength", 0.0)) if profile.get("use_rim") else 0.0,
        "toon_rim_color": (float(rim_col[0]), float(rim_col[1]), float(rim_col[2])),
        "toon_rim_border": float(profile.get("rim_border", 0.85)),
        "toon_rim_blur": float(profile.get("rim_blur", 0.25)),
        "toon_rim_fresnel_power": float(profile.get("rim_fresnel_power", 3.0)),
        "toon_rim_dir_strength": float(profile.get("rim_dir_strength", 0.5)),
        "toon_matcap_strength": mc_str,
        "toon_matcap_color": (float(mc_col[0]), float(mc_col[1]), float(mc_col[2])),
        "toon_matcap_blend_mode": int(profile.get("matcap_blend_mode", 1)),
        "toon_matcap_power": max(2.0, 2.5 + 8.0 * smoothness) if use_refl else 5.0,
        "emissive_intensity": em_intensity,
        "emissive_rgb": em_rgb,
    }
    return {
        "kind": "native_latex",
        "surface_mode": surf_mode,
        "shader_defaults": shader_defaults,
    }


