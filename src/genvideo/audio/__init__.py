"""
多轨音频编排与混音系统。

三层职责：

    - 素材层（外部只读）：semantic-video 的 ``assets`` / ``units``，见 ``utils/clip_utils``
    - 编排层（本包）：``AudioProject`` → 轨道 / 剪辑 / 自动化，可存库、可导入导出
    - 渲染层：``compile`` 出 ``AudioPlan``，由 ``render/ffmpeg`` 编译成滤镜图

时间轴以**项目**为准（旁白只是其中一条轨道），所以旁白可以被摆到任意位置、
中间留出无人声的场景。
"""
from genvideo.audio.compile import compile_project
from genvideo.audio.model import (
    AudioClip,
    AudioProject,
    AudioTrack,
    AutomationPoint,
    DUCKABLE_ROLES,
    ROLE_AMBIENCE,
    ROLE_MUSIC,
    ROLE_NARRATION,
    ROLE_SFX,
    ROLE_TRANSITION,
    ROLES,
)
from genvideo.audio.runtime import (
    default_project_name,
    narration_source,
    prepare_project,
    project_cells,
    shift_cues,
)

__all__ = [
    "AudioClip",
    "AudioProject",
    "AudioTrack",
    "AutomationPoint",
    "DUCKABLE_ROLES",
    "ROLES",
    "ROLE_AMBIENCE",
    "ROLE_MUSIC",
    "ROLE_NARRATION",
    "ROLE_SFX",
    "ROLE_TRANSITION",
    "compile_project",
    "default_project_name",
    "narration_source",
    "prepare_project",
    "project_cells",
    "shift_cues",
]
