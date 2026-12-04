"""Operator-facing names; saved algorithm and parameter identifiers stay stable."""

ALGORITHMS = {
    "COLOR_DIFF": "\u6807\u51c6\u8272\u5dee\uff08Lab\uff09",
    "COLOR_DIFFERENCE": "\u6807\u51c6\u8272\u5dee\uff08Lab\uff0c\u517c\u5bb9\u540d\uff09",
    "TEMPLATEMATCHCIRCLE": "旋转模板匹配", "EDGETEMPLATEMATCH": "边缘模板匹配",
    "COUNTMATCH": "模板计数", "CIRCLE_DISTANCE": "圆心距离", "MAX_CIRCLE": "最大圆",
    "AREA": "面积", "TEMPLATE_DIFF": "模板差分", "BRIGHTNESS_RING": "圆环亮度",
    "INK": "断墨检测", "CONTOUR_ANGLE": "轮廓角度", "CENTROID": "重心定位",
    "STRIP": "条带宽度与间距", "LINE": "直线计数", "MASK_AVERAGE": "掩码平均值",
    "RING_AVERAGE": "圆环平均值", "RECT_SIZE": "矩形尺寸", "AREA_PERCENT": "面积占比",
    "CENTER_LINE": "中心线距离", "CALIPER": "卡尺测宽", "BARCODE": "条码识别",
    "QR_CODE": "二维码识别", "DATAMATRIX": "DataMatrix 识别", "AIOCR_EX": "文字识别",
    "COLORANALYSISHSV": "HSV 颜色范围检测",
    "GRIDCIRCLEAREA": "网格双圆面积检测",
}

FIELDS = {
    "grid_x": "横向格数", "grid_y": "纵向格数",
    "radius_a": "圆 A 半径（像素）", "radius_b": "圆 B 半径（像素）",
    "area_a": "圆 A 面积", "area_b": "圆 B 面积",
    "cell_count": "网格总数", "failed_cells": "失败格数",
    "h_lower": "H 下限（0～179）", "h_upper": "H 上限（0～179）",
    "s_lower": "S 下限（0～255）", "s_upper": "S 上限（0～255）",
    "v_lower": "V 下限（0～255）", "v_upper": "V 上限（0～255）",
    "enabled": "启用模板内容校验",
    "difference_threshold": "允许灰度差（0..255）",
    "max_bad_fraction": "差异像素最大占比（0..1）",
    "max_edge_loss_fraction": "参考边缘最大缺失占比（0..1）",
    "local_window_size": "局部检查窗口（像素）",
    "max_local_bad_fraction": "局部差异像素最大占比（0..1）",
    "max_local_edge_loss_fraction": "局部参考边缘最大缺失占比（0..1）",
    "edge_tolerance": "边缘位置容差（像素）",
    "bad_fraction": "灰度差异像素占比（0..1）",
    "edge_loss_fraction": "参考边缘缺失占比（0..1）",
    "local_bad_fraction_max": "局部灰度差异像素最大占比（0..1）",
    "local_bad_x": "局部灰度差异最大区域 X（像素）",
    "local_bad_y": "局部灰度差异最大区域 Y（像素）",
    "local_edge_loss_fraction_max": "局部参考边缘最大缺失占比（0..1）",
    "local_edge_loss_x": "局部边缘缺失最大区域 X（像素）",
    "local_edge_loss_y": "局部边缘缺失最大区域 Y（像素）",
    "validation_pixels": "内容校验像素数",
    "bad_pixels": "灰度差异像素数",
    "mean_abs_difference": "平均绝对灰度差（0..255）",
    "reference_edge_pixels": "参考边缘像素数",
    "lost_edge_pixels": "缺失边缘像素数",
    "validation_x": "内容对齐 X（像素）",
    "validation_y": "内容对齐 Y（像素）",
    "validation_search_radius": "内容对齐搜索半径（像素）",
    "reference_r": "\u53c2\u8003\u8272 R\uff080..255\uff09",
    "reference_g": "\u53c2\u8003\u8272 G\uff080..255\uff09",
    "reference_b": "\u53c2\u8003\u8272 B\uff080..255\uff09",
    "delta_e": "\u5e73\u5747\u8272\u5dee Delta E\uff08CIE76\uff09",
    "delta_e_max": "\u6700\u5927\u5355\u50cf\u7d20\u8272\u5dee Delta E",
    "threshold": "前景阈值", "area_min": "最小轮廓面积（像素²）",
    "area_max": "最大轮廓面积（像素²）", "axis": "测量方向", "pyramid_levels": "金字塔层数",
    "method": "匹配方法", "canny_low": "边缘下阈值", "canny_high": "边缘上阈值",
    "circle_min_distance": "圆心最小间距（像素）", "circle_param1": "圆边缘阈值",
    "circle_param2": "圆检测票数阈值", "min_radius": "最小半径（像素）",
    "max_radius": "最大半径（像素）", "inner_radius": "内圈半径（像素）",
    "outer_radius": "外圈半径（像素）", "segments": "分段数", "margin": "边距（像素）",
    "angle_range": "角度搜索范围（度）", "angle_step": "角度步长（度）",
    "max_angles": "最多搜索角度数", "max_edge_points": "最多边缘点数",
    "score_min": "最低匹配得分", "score_max": "最高匹配得分", "overlap_ratio": "重叠比例",
    "max_matches": "最大匹配数量", "retrieval": "轮廓提取范围", "alignment": "对齐方式",
    "diff_threshold": "差分阈值", "median_kernel": "中值滤波尺寸",
    "sift_ratio": "特征匹配比例", "ransac_threshold": "对齐误差阈值",
    "detect_radius": "检测半径（像素）", "rho_resolution": "直线距离分辨率",
    "theta_degrees": "直线角度分辨率", "hough_threshold": "直线票数阈值",
    "max_lines": "最大直线数", "reference_x": "参考点 X", "reference_y": "参考点 Y",
    "fit_distance": "拟合方式", "min_points": "最少拟合点数", "polarity": "边缘类型",
    "edge_threshold": "边缘强度阈值", "smoothing_sigma": "平滑强度",
    "score": "匹配得分", "count": "数量", "distance": "距离（像素）",
    "diameter": "直径（像素）", "area": "面积（像素²）", "defect_area": "缺陷面积（像素²）",
    "inner_percent": "内圈占比（%）", "ring_percent": "圆环占比（%）",
    "coverage_percent": "覆盖率（%）", "projection_min": "最小投影值",
    "angle_degrees": "角度（度）", "offset_x": "X 位移（像素）", "offset_y": "Y 位移（像素）",
    "width_min": "最小宽度（像素）", "width_max": "最大宽度（像素）",
    "gap_min": "最小间距（像素）", "gap_max": "最大间距（像素）",
    "line_count": "直线数量", "mean": "平均灰度（0..255）", "width": "宽度（像素）",
    "height": "高度（像素）", "area_percent": "面积占比（%）",
    "raw_score": "原始得分", "x": "X 坐标", "y": "Y 坐标", "pyramid_level": "实际金字塔层数",
    "template_index": "模板序号", "circle_count": "圆数量", "center_x": "中心 X",
    "center_y": "中心 Y", "radius": "半径（像素）", "contour_count": "轮廓数量",
    "inlier_count": "有效匹配点数", "segment_count": "实际分段数", "rho": "直线距离",
    "edge_1": "第一边缘位置", "edge_2": "第二边缘位置",
    "expected_text": "预期内容", "contains": "必须包含", "starts_with": "开头内容",
    "ends_with": "结尾内容", "min_length": "最小码长", "max_length": "最大码长",
    "min_raw_length": "原始最小码长", "max_raw_length": "原始最大码长",
    "case": "字母大小写转换", "case_sensitive": "区分大小写", "strip": "去除首尾空白",
    "remove_spaces": "去除空格", "reverse_text": "倒序文本", "substring_start": "截取起始位置",
    "substring_length": "截取长度", "reverse_match": "反向内容判定",
    "similarity_text": "相似度比较内容", "min_similarity": "最低相似度",
    "max_similarity": "最高相似度", "min_count": "最少识别数量", "max_count": "最多识别数量",
    "max_attempts": "最多识别尝试", "timeout_ms": "识别时限（毫秒）",
    "annotate": "标注识别区域", "formats": "允许码制", "lua_filter_source": "条码过滤脚本",
    "lua_filter_enabled": "启用条码过滤脚本", "lua_timeout_ms": "脚本时限（毫秒）",
    "min_confidence": "最低置信度", "max_confidence": "最高置信度",
    "ocr_backend": "文字识别引擎", "ocr_separator": "文字分隔符",
    "ocr_use_angle_classifier": "启用文字方向识别", "ocr_rotation": "图片旋转角度",
    "ocr_model_dir": "文字识别模型目录",
}

CHOICES = {
    "auto": "自动", "x": "水平", "y": "垂直", "tree": "全部层级", "external": "外部轮廓",
    "translation": "平移对齐", "none": "不对齐", "sift": "特征对齐", "bright": "亮条带",
    "dark": "暗条带", "either": "任意", "preserve": "保持原样", "upper": "转大写",
    "lower": "转小写", "rapidocr_onnxruntime": "RapidOCR",
}

FIELDS.update({
    "ocr_language": "识别语言",
    "ocr_single_line": "单行小字识别",
    "ocr_scale": "文字放大倍率（0 为自动）",
    "linear_enhance": "细小一维码增强核对",
})

FIELD_HINTS = {
    "enabled": "开启后，模板定位分数与内容检查都须通过。旧配方未配置时默认开启，旧的得分通过样品可能因内容异常改判不合格；结果记录使用默认或显式设置。关闭恢复仅按原匹配检查判定。边缘匹配只校验结构；反向匹配不运行内容校验。",
    "difference_threshold": "比较定位后原始灰度像素，不自动补偿亮度。绝对差严格大于此值计为差异像素；默认30。不是匹配得分，边缘模板匹配不使用此项。",
    "max_bad_fraction": "差异像素数除以模板掩码内像素数，0..1。默认0.02即2%；不填2。超过上限不合格，需用良品及遮挡、漏印样品验证。",
    "max_edge_loss_fraction": "参考边缘中未在当前位置容差内找到当前边缘的比例，0..1。默认0.05即5%；用于检查局部文字或线条消失。",
    "local_window_size": "在重叠的局部窗口内单独检查差异，防止大面积空白稀释小字或条码遮挡。默认16像素，允许8至128像素；应结合关键字符的成像尺寸标定。",
    "max_local_bad_fraction": "局部窗口内灰度差异像素的最大比例，默认0.30即30%；任一窗口超过上限即NG。适合发现占整个检测框比例很小的胶带或局部污损。",
    "max_local_edge_loss_fraction": "局部窗口内参考边缘的最大缺失比例，默认0.45即45%；任一有效窗口超过上限即NG，用于拦截被覆盖的小字和细线。",
    "edge_threshold": "模板内容校验使用Canny低阈值，高阈值为两倍；默认40灰度单位。卡尺算法仍按其边缘强度定义。",
    "edge_tolerance": "模板边缘与当前边缘允许偏差，0至3像素，默认1。不会自动扩大；模板掩码边界一像素不参与边缘统计。",
    "bad_fraction": "实测差异像素比例，0..1；它是异常占比，越小越好，不是置信度或匹配分数。",
    "edge_loss_fraction": "实测参考边缘缺失比例，0..1。参考模板没有有效边缘时不生成该值，结果明确标为无参考边缘。",
    "local_bad_fraction_max": "所有有效局部窗口中最大的灰度差异像素比例；同时记录发生区域左上角坐标。",
    "local_edge_loss_fraction_max": "所有有效局部窗口中最大的参考边缘缺失比例；同时记录发生区域左上角坐标。",
    "reference_r": "点击“读取良品参考色”自动填写红通道，范围0～255；读取的是当前测试项检测框内的良品原色。也可由管理员手动微调。",
    "reference_g": "点击“读取良品参考色”自动填写绿通道，范围0～255；与R、B一起组成参考颜色。",
    "reference_b": "点击“读取良品参考色”自动填写蓝通道，范围0～255；与R、G一起组成参考颜色。",
    "delta_e": "\u9010\u50cf\u7d20\u8ba1\u7b97 Lab CIE76 \u8272\u5dee\u540e\u53d6\u5e73\u5747\u503c\uff1b\u5fc5\u987b\u8bbe\u7f6e\u5408\u683c\u8303\u56f4\u3002\u9700\u56fa\u5b9a\u5149\u7167\u3001\u66dd\u5149\u548c\u767d\u5e73\u8861\uff0c\u4e0d\u7b49\u540c\u4e8e\u6821\u51c6\u8272\u5dee\u4eea\u3002",
    "delta_e_max": "\u53ef\u9009\uff1a\u9650\u5236\u533a\u57df\u5185\u6700\u5927\u5355\u50cf\u7d20\u8272\u5dee\uff0c\u907f\u514d\u5c0f\u9762\u79ef\u8272\u5dee\u88ab\u5e73\u5747\u503c\u7a00\u91ca\u3002",
    "ocr_language": "中文/英文保持原模型；拉丁字母用于欧洲语言、土耳其语等字母。选择拉丁字母时不能用于中文；字母或重音符号读错仍判不合格。",
    "linear_enhance": "允许码制只选一维码，例如 CODE_128、EAN_13。通过轻微纠偏和多次解码核对细小条纹；读数冲突或不足两次一致时不合格，不用二维码或文字代替。",
    "ocr_single_line": "只框一行文字，跳过文字定位步骤直接识别。不要包含条码、图标或多行文字；仍按实际读数、置信度和预期内容判定。",
    "ocr_scale": "0 保留自动倍率；1 不放大；2 至 4 为放大倍数。放大不能恢复原图已经丢失的笔画。",
}

CHOICES.update({"ch_en": "中文 / 英文", "latin": "拉丁字母 / 欧洲语言"})

FIELD_HINTS.update({
    "delta_e": "与参考色相比的平均色差，越小越接近。下限通常填0；上限需用多件良品和不良品试测确定。例如良品均低于3、不良品均高于8时，可试填0至5并继续验证。这只是填写示例，不是通用标准。读取良品参考色不会自动修改合格范围。",
    "delta_e_max": "可选：限制框内最偏色的一个像素。两格均留空表示不启用；启用时下限通常填0，上限用实际样品确定。对反光点、噪点敏感，不需要时留空。",
    "area_percent": "白色前景占检测区域的百分比，范围0～100。先用颜色或灰度筛选把目标变白，再填合格范围；例如目标应占80%至95%，填写80和95，不填0.8和0.95。",
    "threshold": "0～255，算法将灰度严格大于此值的像素视为白色前景。预处理已输出黑白图时通常保持127；不是合格范围。",
    "mean": "平均亮度，0为黑、255为白。用良品和过深/过浅样品试测后填写合格下限、上限；不要把自动二值化后的平均值当原图深浅。",
})


def color_algorithm_help(operator):
    color_diff_help = (
        "配置步骤：固定相机、光源、曝光和白平衡，放入良品并框选单一、均匀的颜色区域；"
        "点击“读取良品参考色”自动填充 R/G/B。再分别检测多件良品，以及轻微偏色、明显偏色不良品，"
        "按显示的平均 Delta E 设置必填范围。下限通常为0；上限应高于最差良品读数、低于最轻不良品读数并留余量。"
        "例如良品最高3、不良品最低8，可先试0至5，这只是调试起点，不是通用标准。"
        "若两类读数重叠，应先改善成像或缩小检测区域。最大色差是可选的局部异常限制，不需要可留空。"
        "读取只填入参考色，不会自动修改合格范围；保存后参考色固定，生产检测不会自动跟随产品更新。"
        "预处理用 PRIMAL，后处理保持 255/0/0。"
    )
    return {
        "COLOR_DIFF": color_diff_help,
        "COLOR_DIFFERENCE": color_diff_help,
        "AREA_PERCENT": "统计筛选后白色区域占比（0～100%）。颜色用RGB/HSV，黑白用UserDefineThreshold；合格上下限在“判定与扩展”。",
        "AVERAGE": "平均灰度范围0..255：0黑、255白。p0是合格上限、p1是下限，边界包含。保留原生BGR亮度加权后截断取整；显示实测灰度和合格范围，不将亮度伪装成质量分数。统计原图深浅用PRIMAL、后处理255/0/0，按良/不良品读数确定范围。",
        "TEMPLATEMATCH": "定位分数范围为p1至p0，形状不改变分数判定。定位后还须通过原始灰度差异像素占比和参考边缘缺失占比检查；这些阈值位于模板内容校验设置。",
        "TEMPLATEMATCHSHIFT": "匹配分数范围为p5至p4，X位移为p0至p1，Y位移为p2至p3；内容完整性另外检查，不自动放宽分数或位移限制。",
        "TEMPLATEMATCHCIRCLE": "旋转定位分数须满足score范围，定位后还检查原始灰度差异和参考边缘缺失。模板内容校验阈值单独设置，不自动补偿亮度或放宽得分。",
        "EDGETEMPLATEMATCH": "边缘定位分数须满足score范围，内容校验只检查参考边缘缺失；不检查绝对灰度差，以保留边缘匹配的亮度变化不敏感特性。",
        "MASK_AVERAGE": "统计选定区域的平均亮度；0黑、255白，按良品和深浅异常样品确定mean合格范围。",
    }.get(str(operator).upper(), "")


def field_hint(name):
    return FIELD_HINTS.get(name, "")


def field_label(name):
    return FIELDS.get(name, name)


def choice_label(value):
    return CHOICES.get(str(value), str(value))
