"""净室重写：AIVision-EMS 图像预处理算子层。

按《算法规格说明书》（decompiled/算法规格说明书.md）§3–§7 实现：
  - §3 阈值分割族（6 个）
  - §4 图像增强族（5 个 + Gamma-R-G-B）
  - §5 颜色与通道族（11 个）
  - §6 方向光差分族（14 个）
  - §7 特殊预处理（3 个）
  - §2 公共后处理尾部

参数与原软件设置块偏移一一对应（见 PreprocessParams 注释），
便于后续把现场配方（settings 序列化块）直接迁移过来。
"""

from .preprocess import (
    PreprocessParams,
    apply_preprocess,
    common_tail,
    defaults_for,
    in_range_binarize,
    list_operators,
)

__all__ = [
    "PreprocessParams",
    "apply_preprocess",
    "common_tail",
    "defaults_for",
    "in_range_binarize",
    "list_operators",
]
