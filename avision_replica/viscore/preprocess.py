"""预处理算子层实现（净室重写）。

依据：decompiled/算法规格说明书.md §2–§7。
所有算子签名统一为 fn(in1, in2, params) -> out。
in2 仅 3DDEPTH 使用（CV_16UC1 深度图），其余算子忽略。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 参数结构：字段注释为原软件设置块偏移，便于配方对齐
# ---------------------------------------------------------------------------

@dataclass
class PreprocessParams:
    upper: float = 255.0   # +0x2A00 阈值上限 / maxValue / clipLimit / HEATMAP 色表 / SAM 模式 / 3DDEPTH 界a
    lower: float = 0.0     # +0x2A08 阈值下限 / 邻域 r / adaptiveMethod / 3DDEPTH 界b
    median: float = 0.0    # +0x2A10 中值核半宽（ksize = 2v-1）/ thresholdType / R 上限等
    p4: float = 0.0        # +0x2A18
    p5: float = 0.0        # +0x2A20
    p6: float = 0.0        # +0x2A28
    p7: float = 0.0        # +0x2A30
    p8: float = 0.0        # +0x2A38
    p9: float = 0.0        # +0x2A40
    p10: float = 0.0       # +0x2A48


def defaults_for(op: str) -> PreprocessParams:
    """各算子的库默认参数（按原软件 settings 字段语义设置）。

    关键点：公共尾部是「上限/下限/中值」三参，上限必须默认 255，
    否则全零尾部会被解释为 inRange(v, 0, 0) 反相二值化。
    尾部不在基础三参（+0x2A00/+0x2A08/+0x2A10）上的算子，
    要把对应的扩展字段默认成 255：
      AdaptiveThreshold / SAM -> p6；GammaEnhance -> median；
      ClaheEnhance / HEATMAP -> lower；HSV -> p7。
    掩码族（RGB / R>G|B / B>R|G / R-G-B / HSV）各区间默认全范围放行。
    Gamma-R-G-B 使用辅助函数中已确认的直通区间，不代表已核对原构造默认值。
    """
    p = PreprocessParams()
    if op == "ClaheEnhance":
        p.upper = 40.0    # 原软件构造默认 clipLimit = 40.0
        p.lower = 255.0   # 尾部上限在 +0x2A08
    elif op == "HEATMAP":
        p.upper = 0.0     # 默认色表 JET
        p.lower = 255.0   # 尾部上限在 +0x2A08
    elif op == "GammaEnhance":
        p.median = 255.0  # 尾部上限在 +0x2A10
    elif op == "Gamma-R-G-B":
        # FUN_14002cfc0: these eight bounds bypass the composite mask.
        p.lower = p.p4 = p.p6 = p.p8 = 255.0
        p.p5 = p.p7 = p.p9 = -255.0
    elif op in ("AdaptiveThreshold", "SAM"):
        p.p6 = 255.0      # 尾部上限在 +0x2A28
    elif op == "HSV":
        # H ∈ [+0x2A00, +0x2A08] 自动交换，255/0 即全范围；S/V 默认全范围
        p.p4 = 255.0      # S 上限
        p.p6 = 255.0      # V 上限
        p.p7 = 255.0      # 尾部上限在 +0x2A30
    elif op == "RGB":
        p.median = p.p5 = p.p7 = 255.0  # R/G/B 上限
    elif op in ("R>G|B", "B>R|G"):
        p.median = p.p5 = 255.0         # 主差 d1 / 侧差 d2 上限
    elif op == "R-G-B":
        p.median = p.p5 = p.p7 = 255.0  # RG / RB / GB 上限
        p.p4 = p.p6 = p.p8 = -255.0     # 通道差下限允许负值
    return p


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------

def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.copy()
    if img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"unsupported channel count: {img.shape}")


def _to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img.copy()


def _clamp_ksize(v: float) -> int:
    """中值核：ksize = 2v-1。稳健性偏差：钳到 >=3（原软件 v=1 时 ksize=1 会被 OpenCV 拒绝）。"""
    return max(3, 2 * int(v) - 1)


def _clamp_block(bs: int) -> int:
    """adaptiveThreshold 的 blockSize：奇数且 >=3，做最小钳制。"""
    bs = max(3, bs)
    if bs % 2 == 0:
        bs += 1
    return bs


def in_range_binarize(src: np.ndarray, upper: float, lower: float) -> np.ndarray:
    """FUN_140030020：先把 3/4 通道输入转灰，再逐像素 out = (lower <= v <= upper) ? 255 : 0。"""
    gray = _to_gray(src)
    return cv2.inRange(gray, float(lower), float(upper))


def common_tail(img: np.ndarray, upper: float, lower: float, median_half: float) -> np.ndarray:
    """公共后处理（说明书 §2）。三参全默认时直通。"""
    if upper == 255.0 and lower == 0.0 and median_half == 0.0:
        return img
    out = img
    if out.ndim == 3 and out.shape[2] == 3:
        out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    elif out.ndim == 3 and out.shape[2] == 4:
        out = cv2.cvtColor(out, cv2.COLOR_BGRA2GRAY)
    if upper != 255.0 or lower != 0.0:
        out = cv2.inRange(out, float(lower), float(upper))
    if median_half > 0:
        out = cv2.medianBlur(out, _clamp_ksize(median_half))
    return out


def _split16(bgr: np.ndarray):
    """拆通道并转 int32，避免 uint8 溢出。"""
    b, g, r = cv2.split(bgr)
    return b.astype(np.int32), g.astype(np.int32), r.astype(np.int32)


def _side_estimate(b, g, r):
    """侧光估计 m = min(255, (B + 5G + 2R) >> 3)（权重 B1:G5:R2）。"""
    return np.minimum((b + 5 * g + 2 * r) >> 3, 255)


# ---------------------------------------------------------------------------
# §3 阈值分割族
# ---------------------------------------------------------------------------

def _op_primal(in1, in2, p):
    out = in1.copy()
    return common_tail(out, p.upper, p.lower, p.median)


def _op_otsu(in1, in2, p):
    gray = _to_gray(in1)
    _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return common_tail(out, p.upper, p.lower, p.median)


def _op_mean_threshold(in1, in2, p):
    gray = _to_gray(in1)
    bs = _clamp_block(2 * int(p.lower) - 1)  # +0x2A08 = 邻域 r，blockSize = 2r-1
    out = cv2.adaptiveThreshold(gray, p.upper, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY, bs, 0)
    # 原软件此处公共尾部为死代码（外层要求 +0x2A10==0、内层要求 >0），不执行
    return out


def _op_gaussian_threshold(in1, in2, p):
    gray = _to_gray(in1)
    bs = _clamp_block(2 * int(p.lower) - 1)
    out = cv2.adaptiveThreshold(gray, p.upper, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, bs, 0)
    return out  # 同上，死代码尾部不执行


def _op_adaptive_threshold(in1, in2, p):
    gray = _to_gray(in1)
    method = cv2.ADAPTIVE_THRESH_MEAN_C if int(p.lower) == 0 else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    ttype = cv2.THRESH_BINARY if int(p.median) == 0 else cv2.THRESH_BINARY_INV
    bs = _clamp_block(int(p.p4))   # +0x2A18 blockSize 直接取值
    out = cv2.adaptiveThreshold(gray, p.upper, method, ttype, bs, p.p5)  # C = +0x2A20
    return common_tail(out, p.p6, p.p7, p.p8)  # 尾部在 +0x2A28/+0x2A30/+0x2A38


def _op_user_define_threshold(in1, in2, p):
    # 本体即区间二值化，再可选中值（无独立尾部）
    out = in_range_binarize(in1, p.upper, p.lower)
    if p.median > 0:
        out = cv2.medianBlur(out, _clamp_ksize(p.median))
    return out


# ---------------------------------------------------------------------------
# §4 图像增强族
# ---------------------------------------------------------------------------

def _op_hist_enhance(in1, in2, p):
    bgr = _to_bgr(in1)
    out = cv2.merge([cv2.equalizeHist(c) for c in cv2.split(bgr)])
    return common_tail(out, p.upper, p.lower, p.median)


def _op_laplace_enhance(in1, in2, p):
    bgr = _to_bgr(in1)
    kernel = np.array([[0, -1, 0], [0, 5, 0], [0, -1, 0]], np.float32)
    out = cv2.filter2D(bgr, -1, kernel)
    return common_tail(out, p.upper, p.lower, p.median)


def _op_log_enhance(in1, in2, p):
    # Native dispatch converts single-channel input before enhancement.
    if in1.ndim == 2:
        in1 = cv2.cvtColor(in1, cv2.COLOR_GRAY2BGR)
    f = in1.astype(np.float32) / 255.0
    f = np.log1p(f)  # ln(1 + v/255)
    out = cv2.normalize(f, None, 0, 255, cv2.NORM_MINMAX)
    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return common_tail(out, p.upper, p.lower, p.median)


def _op_gamma_enhance(in1, in2, p):
    if in1.ndim == 2:
        in1 = cv2.cvtColor(in1, cv2.COLOR_GRAY2BGR)
    k = float(int(p.upper))  # +0x2A00 系数 k（取整）
    gamma = p.lower          # +0x2A08 γ
    f = in1.astype(np.float32) / 255.0
    f = k * np.power(np.maximum(f, 0.0), gamma)
    out = cv2.normalize(f, None, 0, 255, cv2.NORM_MINMAX)
    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return common_tail(out, p.median, p.p4, p.p5)  # 尾部 +0x2A10/+0x2A18/+0x2A20


def _op_gamma_rgb(in1, in2, p):
    # FUN_140024cf0: Gamma(k=1), FUN_14002cfc0 mask, then p10 median.
    gamma = p.upper
    f = _to_bgr(in1).astype(np.float32) / 255.0
    f = np.power(np.maximum(f, 0.0), gamma)
    out = cv2.normalize(f, None, 0, 255, cv2.NORM_MINMAX)
    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    bounds = (p.lower, p.median, p.p4, p.p5, p.p6, p.p7, p.p8, p.p9)
    if bounds != (255.0, 0.0, 255.0, -255.0, 255.0, -255.0, 255.0, -255.0):
        b, g, r = _split16(out)
        m = _side_estimate(b, g, r)
        # The composite bounds are shifted one field from R-G-B.
        mask = ((m >= p.median) & (m <= p.lower) &
                (r - g >= p.p5) & (r - g <= p.p4) &
                (r - b >= p.p7) & (r - b <= p.p6) &
                (g - b >= p.p9) & (g - b <= p.p8))
        out = cv2.cvtColor(np.where(mask, 255, 0).astype(np.uint8),
                           cv2.COLOR_GRAY2BGR)
    if p.p10 > 0:
        out = cv2.medianBlur(out, _clamp_ksize(p.p10))
    return out


def _op_clahe_enhance(in1, in2, p):
    clip = p.upper if p.upper > 0 else 40.0
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    if in1.ndim == 2:
        out = clahe.apply(in1)
    else:
        out = cv2.merge([clahe.apply(c) for c in cv2.split(_to_bgr(in1))])
    if out is None or out.size == 0:
        out = in1.copy()  # 失败回退原图
    return common_tail(out, p.lower, p.median, p.p4)  # 尾部 +0x2A08/+0x2A10/+0x2A18


# ---------------------------------------------------------------------------
# §5 颜色与通道族
# ---------------------------------------------------------------------------

def _op_invert(in1, in2, p):
    out = cv2.bitwise_not(_to_bgr(in1))
    return common_tail(out, p.upper, p.lower, p.median)


_COLORMAPS = {0: cv2.COLORMAP_JET, 1: cv2.COLORMAP_HOT, 2: cv2.COLORMAP_VIRIDIS}


def _op_heatmap(in1, in2, p):
    gray = _to_gray(in1)
    cm = _COLORMAPS.get(int(p.upper))  # +0x2A00：0=JET 1=HOT 2=VIRIDIS，其它值不映射
    if cm is None:
        out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        out = cv2.applyColorMap(gray, cm)
        out = cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX)
        out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return common_tail(out, p.lower, p.median, p.p4)  # 尾部 +0x2A08/+0x2A10/+0x2A18


def _make_channel(idx):
    def fn(in1, in2, p):
        out = cv2.split(_to_bgr(in1))[idx].copy()
        return common_tail(out, p.upper, p.lower, p.median)
    return fn


# MULTICOLOR 6 档伪彩：按 R 通道值分档（BGR 顺序），阈值 61/81/101/129/201
_MC_LEVELS = (
    (61,  (64, 64, 64)),      # 深灰
    (81,  (255, 64, 64)),     # 蓝
    (101, (255, 255, 128)),   # 浅青
    (129, (64, 255, 64)),     # 绿
    (201, (128, 255, 255)),   # 黄
    (256, (64, 64, 255)),     # 红
)


def _build_mc_lut():
    lut = np.zeros((256, 3), np.uint8)
    prev = 0
    for edge, bgr in _MC_LEVELS:
        lut[prev:edge] = bgr
        prev = edge
    return lut


_MC_LUT = _build_mc_lut()


def _op_multicolor(in1, in2, p):
    r = cv2.split(_to_bgr(in1))[2]
    out = cv2.merge([cv2.LUT(r, _MC_LUT[:, c]) for c in range(3)])
    return common_tail(out, p.upper, p.lower, p.median)


def _op_hsvv(in1, in2, p):
    out = cv2.split(_to_bgr(in1))[2].copy()  # 第 3 通道（输入为 HSV 图时即 V）
    return common_tail(out, p.upper, p.lower, p.median)


def _op_rgb(in1, in2, p):
    """RGB 颜色范围掩码：均值 m 与 R/G/B 四重区间全部满足 -> 255。"""
    b, g, r = _split16(_to_bgr(in1))
    m = _side_estimate(b, g, r)
    mask = ((m >= p.lower) & (m <= p.upper) &     # 均值 [+0x2A08, +0x2A00]
            (r >= p.p4) & (r <= p.median) &       # R [+0x2A18, +0x2A10]
            (g >= p.p6) & (g <= p.p5) &           # G [+0x2A28, +0x2A20]
            (b >= p.p8) & (b <= p.p7))            # B [+0x2A38, +0x2A30]
    out = np.where(mask, 255, 0).astype(np.uint8)
    out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)  # FUN_14002f600 writes B/G/R.
    if p.p9 > 0:  # 中值半宽 +0x2A40
        out = cv2.medianBlur(out, _clamp_ksize(p.p9))
    return out


def _op_red_dominant(in1, in2, p):
    """R>G|B 红色占优掩码。"""
    b, g, r = _split16(_to_bgr(in1))
    m = _side_estimate(b, g, r)
    d1 = r - g            # R-G ∈ [+0x2A18, +0x2A10]
    d2 = np.abs(g - b)    # |G-B| ∈ [+0x2A28, +0x2A20]
    mask = ((m >= p.lower) & (m <= p.upper) &
            (r > g) & (r > b) &
            (d1 >= p.p4) & (d1 <= p.median) &
            (d2 >= p.p6) & (d2 <= p.p5))
    out = np.where(mask, 255, 0).astype(np.uint8)
    if p.p7 > 0:  # 中值 +0x2A30
        out = cv2.medianBlur(out, _clamp_ksize(p.p7))
    return out


def _op_blue_dominant(in1, in2, p):
    """B>R|G 蓝色占优掩码（R>G|B 的镜像）。"""
    b, g, r = _split16(_to_bgr(in1))
    m = _side_estimate(b, g, r)
    d1 = b - r
    d2 = np.abs(r - g)
    mask = ((m >= p.lower) & (m <= p.upper) &
            (b > r) & (b > g) &
            (d1 >= p.p4) & (d1 <= p.median) &
            (d2 >= p.p6) & (d2 <= p.p5))
    out = np.where(mask, 255, 0).astype(np.uint8)
    if p.p7 > 0:
        out = cv2.medianBlur(out, _clamp_ksize(p.p7))
    return out


def _op_r_g_b_diff(in1, in2, p):
    """R-G-B 通道差范围掩码。"""
    b, g, r = _split16(_to_bgr(in1))
    m = _side_estimate(b, g, r)
    rg, rb, gb = r - g, r - b, g - b
    mask = ((m >= p.lower) & (m <= p.upper) &
            (rg >= p.p4) & (rg <= p.median) &   # R-G ∈ [+0x2A18, +0x2A10]
            (rb >= p.p6) & (rb <= p.p5) &       # R-B ∈ [+0x2A28, +0x2A20]
            (gb >= p.p8) & (gb <= p.p7))        # G-B ∈ [+0x2A38, +0x2A30]
    out = np.where(mask, 255, 0).astype(np.uint8)
    out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)  # FUN_14002f0d0 writes B/G/R.
    if p.p9 > 0:  # 中值 +0x2A40
        out = cv2.medianBlur(out, _clamp_ksize(p.p9))
    return out


def _op_hsv(in1, in2, p):
    hsv = cv2.cvtColor(_to_bgr(in1), cv2.COLOR_BGR2HSV)
    lo = (min(p.upper, p.lower), min(p.median, p.p4), min(p.p5, p.p6))
    hi = (max(p.upper, p.lower), max(p.median, p.p4), max(p.p5, p.p6))
    out = cv2.inRange(hsv, lo, hi)
    return common_tail(out, p.p7, p.p8, p.p9)  # 尾部 +0x2A30/+0x2A38/+0x2A40


# ---------------------------------------------------------------------------
# §6 方向光差分族（14 个）
# ---------------------------------------------------------------------------

def _lighting(in1, p, fn):
    """方向光算子公共骨架：拆通道 -> int32 计算 -> clamp [0,255] -> 三通道灰写回 -> 公共尾部。"""
    b, g, r = _split16(_to_bgr(in1))
    m = _side_estimate(b, g, r)
    v = np.clip(fn(b, g, r, m), 0, 255).astype(np.uint8)
    out = cv2.merge([v, v, v])
    return common_tail(out, p.upper, p.lower, p.median)


_LIGHTING = {
    "TOPLOW":      lambda b, g, r, m: r - b,                          # 顶光 - 底光
    "LOWTOP":      lambda b, g, r, m: b - r,                          # 底光 - 顶光
    "DIFFTOPSIDE": lambda b, g, r, m: r - m,                          # 顶光 - 侧光估计
    "DIFFSIDETOP": lambda b, g, r, m: m - r,                          # 侧光 - 顶光
    "LOWSIDE":     lambda b, g, r, m: b - m + 60,                     # 底光 - 侧光（+60）
    "SIDELOW":     lambda b, g, r, m: m - b - 60,                     # 侧光 - 底光（-60）
    "2LOWSIDE":    lambda b, g, r, m: 2 * b + 120 - ((b + 5 * g + 2 * r) >> 5),
    "DIFFTSL":     lambda b, g, r, m: np.abs(r - b),                  # |顶 - 底|
    "MINTSL":      lambda b, g, r, m: np.minimum(b, r),               # 顶底取小
    "ADD":         lambda b, g, r, m: np.minimum(255, m + r),         # 侧光叠加顶光
    "ADD3":        lambda b, g, r, m: 2 * (m + b) - 250,              # 侧+底增强
    "TWOREDTOP":   lambda b, g, r, m: 2 * r - b,                      # 双红顶光
}


def _op_halfside(in1, in2, p):
    """HALFSIDE / OUTLINE：每通道 ×2 饱和增益（两算子原实现逐字节相同）。"""
    out = cv2.add(_to_bgr(in1), _to_bgr(in1))  # 饱和加 = min(255, 2c)
    return common_tail(out, p.upper, p.lower, p.median)


# ---------------------------------------------------------------------------
# §7 特殊预处理
# ---------------------------------------------------------------------------

def _op_xyprojection(in1, in2, p):
    gray = _to_gray(in1)
    h, w = gray.shape[:2]
    if w < h:  # 竖图：水平投影（逐行和），左锚黑条
        proj = cv2.reduce(gray, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S)
        proj = cv2.normalize(proj, None, 0, w, cv2.NORM_MINMAX)
        out = np.full((h, w, 3), 255, np.uint8)
        for y in range(h):
            v = int(proj[y, 0])
            if v > 0:
                cv2.line(out, (0, y), (v - 1, y), (0, 0, 0))
    else:      # 横图：垂直投影（逐列和），底锚黑条
        proj = cv2.reduce(gray, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S)
        proj = cv2.normalize(proj, None, 0, h, cv2.NORM_MINMAX)
        out = np.full((h, w, 3), 255, np.uint8)
        for x in range(w):
            v = int(proj[0, x])
            if v > 0:
                cv2.line(out, (x, h - 1), (x, h - v), (0, 0, 0))
    return common_tail(out, p.upper, p.lower, p.median)


def _op_sam(in1, in2, p):
    # FUN_14002f890 only bypasses inference when the mode is exactly zero.
    if p.upper != 0.0:
        raise ValueError(
            f"SAM mode {p.upper!r} is not supported: inference backend is not connected; "
            "only mode 0 passthrough is available"
        )
    out = cv2.cvtColor(in1, cv2.COLOR_GRAY2BGR) if in1.ndim == 2 else in1.copy()
    return common_tail(out, p.p6, p.p7, p.p8)  # 尾部 +0x2A28/+0x2A30/+0x2A38


def _op_3ddepth(in1, in2, p):
    if in2 is None or in2.size == 0 or in2.dtype != np.uint16 or in2.ndim != 2:
        raise ValueError("3DDEPTH 需要第二输入为 CV_16UC1 深度图")
    lo = min(int(p.upper), int(p.lower))
    hi = max(int(p.upper), int(p.lower))
    out = cv2.inRange(in2, lo, hi)  # 深度窗口掩码，窗内 255
    if p.median != 0 and p.p4 > 0:  # 后处理使能 +0x2A10，中值 +0x2A18
        out = cv2.medianBlur(out, _clamp_ksize(p.p4))
    return out


# ---------------------------------------------------------------------------
# 分发器
# ---------------------------------------------------------------------------

_OPERATORS = {
    # §3 阈值
    "PRIMAL": _op_primal,
    "OtsuThreshold": _op_otsu,
    "MeanThreshold": _op_mean_threshold,
    "GaussianThreshold": _op_gaussian_threshold,
    "AdaptiveThreshold": _op_adaptive_threshold,
    "UserDefineThreshold": _op_user_define_threshold,
    # §4 增强
    "HistEnhance": _op_hist_enhance,
    "LaplaceEnhance": _op_laplace_enhance,
    "LogEnhance": _op_log_enhance,
    "GammaEnhance": _op_gamma_enhance,
    "Gamma-R-G-B": _op_gamma_rgb,
    "ClaheEnhance": _op_clahe_enhance,
    # §5 颜色与通道
    "INVERT": _op_invert,
    "HEATMAP": _op_heatmap,
    "R": _make_channel(2),
    "G": _make_channel(1),
    "B": _make_channel(0),
    "MULTICOLOR": _op_multicolor,
    "HSVV": _op_hsvv,
    "RGB": _op_rgb,
    "R>G|B": _op_red_dominant,
    "B>R|G": _op_blue_dominant,
    "R-G-B": _op_r_g_b_diff,
    "HSV": _op_hsv,
    # §7 特殊
    "XYPROJECTION": _op_xyprojection,
    "SAM": _op_sam,
    "3DDEPTH": _op_3ddepth,
}
# §6 方向光差分族
for _name, _fn in _LIGHTING.items():
    _OPERATORS[_name] = lambda in1, in2, p, _f=_fn: _lighting(in1, p, _f)
_OPERATORS["HALFSIDE"] = _op_halfside
_OPERATORS["OUTLINE"] = _op_halfside


def list_operators():
    return sorted(_OPERATORS)


def apply_preprocess(op: str, in1: np.ndarray,
                     params: PreprocessParams | None = None,
                     in2: np.ndarray | None = None) -> np.ndarray:
    """按算子名执行预处理。op 不存在或输入非法时抛 ValueError。"""
    if in1 is None or getattr(in1, "size", 0) == 0:
        raise ValueError("input image is empty")
    fn = _OPERATORS.get(op)
    if fn is None:
        raise ValueError(f"unknown operator: {op!r}; available: {list_operators()}")
    if params is None:
        params = defaults_for(op)
    if in2 is None:
        in2 = np.empty((0, 0), np.uint8)
    return fn(in1, in2, params)
