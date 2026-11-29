"""
画面填充方式的 ffmpeg 滤镜（cover / contain / fill）

切片截取（clip_utils.cut_clip）与滤镜链渲染（render.ffmpeg）都要把画面适配到目标尺寸，
两条路径必须产出同一种取景，所以滤镜串只在这里定义一份；取值语义与 config.parse_fit 一致。
"""
from __future__ import annotations

from typing import Optional, Tuple


def fit_filter(
    width: int,
    height: int,
    fit: str = "cover",
    src_crop: Optional[Tuple[int, int, int, int]] = None,
) -> str:
    """
    生成把任意尺寸画面适配到 width x height 的 ffmpeg 滤镜链。

    参数:
        width (int): 目标宽
        height (int): 目标高
        fit (str): cover=裁剪铺满 / contain=完整显示补黑边 / fill=拉伸铺满
        src_crop (tuple): 源片自带黑边的裁切框 (宽, 高, x, y)，先裁再缩放；
            None 表示源片没有黑边。cover 依赖它真正铺满（源片自己刻进画面的
            黑边等比放大后仍会留在画面里）

    返回:
        str: 滤镜串（含 setsar=1）
    """
    width, height = int(width), int(height)
    prefix = ""
    if src_crop:
        crop_w, crop_h, crop_x, crop_y = (int(value) for value in src_crop)
        prefix = f"crop={crop_w}:{crop_h}:{crop_x}:{crop_y},"
    if fit == "contain":
        # decrease 保证整个画面落进目标框；force_divisible_by=2 避免 yuv420p 出现奇数尺寸
        return (
            f"{prefix}scale={width}:{height}:force_original_aspect_ratio=decrease:"
            f"force_divisible_by=2,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1"
        )
    if fit == "fill":
        return f"{prefix}scale={width}:{height},setsar=1"
    return (
        f"{prefix}scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1"
    )
