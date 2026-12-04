# genVideo - 智能图片轮播视频生成器

[![Python Version](https://img.shields.io/badge/python-3.7%2B-blue.svg)](https://python.org)
[![MoviePy](https://img.shields.io/badge/MoviePy-2.0.0%2B-green.svg)](https://github.com/Zulko/moviepy)
[![PyAV](https://img.shields.io/badge/PyAV-10.0.0%2B-orange.svg)](https://github.com/PyAV-Org/PyAV)
[![Test Coverage](https://img.shields.io/badge/coverage-80%25-yellow.svg)](tests/TESTING_REPORT.md)

genVideo 是一个基于 MoviePy 和 PyAV 的智能图片/视频混合轮播视频生成工具。它能够自动将图片、视频、音频等素材合成为具有专业效果的轮播视频，支持多种动画过渡效果和自定义配置。

## ✨ 主要功能

- 🎬 **智能轮播**: 按原文稿段落末尾切图（段落字数超过阈值才切），自动分配媒体展示时间
- 🖼️ **视频支持**: 支持图片和视频混合轮播，视频自动循环播放
- 💬 **字幕烧录**: 基于 PyAV 解析 SRT 字幕并叠加到画面（硬字幕）；ffmpeg 后端用 libass 整轨烧录
- 🎵 **音频同步**: 完美匹配视频与音频时长，确保音画同步
- 🎨 **动画效果**: 支持缩放、平移等多种动画效果，可随机或固定配置
- 🔄 **过渡效果**: 内置淡入淡出过渡，营造流畅的视觉体验
- 📱 **多尺寸支持**: 支持横屏、竖屏、方形等多种视频尺寸预设
- ⚡ **高性能**: 静音检测交给 ffmpeg 的 `silencedetect`（一次解码），切片背景整片只编码一次
- 🎯 **智能适配**: 自动循环使用媒体以覆盖所有音频段落

## 📋 系统要求

- Python 3.7+
- macOS / Linux / Windows
- FFmpeg (MoviePy 依赖)

## 🚀 快速开始

### 1. 安装依赖

```bash
# 克隆项目
git clone <repository-url>
cd genVideo

# 以可编辑模式安装（同时装好依赖，并注册 `genvideo` 命令）
pip install -e .
```

### 2. 准备素材

默认目录约定（都在 `config.yaml` 里可改）：

```
genVideo/
├── assets/
│   ├── images/          # 图片 (jpg, jpeg, png, gif, webp, tiff, bmp)
│   │   ├── image1.jpg
│   │   └── image2.png
│   └── audio/           # 音频 audio.wav (或 audio.mp3)
│       ├── audio.wav
│       └── audio.srt    # 字幕与音频同名，自动配对
├── output/              # 生成结果（自动创建）
│   └── generated.mp4
└── src/genvideo/        # 源码包（含默认 config.yaml）
```

**字幕与音频按文件名配对**：`assets/audio/audio.wav` 自动使用 `assets/audio/audio.srt`；
音频叫 `第14节.wav` 就用 `第14节.srt`。名字不一致时在 `config.yaml` 写死：

```yaml
subtitle:
  path: assets/audio/017、第14节：资产配置的真正含义.srt
```

**图片与视频混排**：放在同一个目录即可（`config.yaml` 的 `media.dir`，默认 `assets/images`），
程序按扩展名区分图片与视频，再按文件名排序依次轮播。一个项目只用一个素材目录，
想换目录改 `media.dir`，或用 `--media` 临时指定。

兼容旧目录：默认的 `assets/images`、`assets/audio` 不存在时，会依次回退到
`media/`、`images/`（图片）和项目根目录（音频），并打印提示告诉你用了哪个、怎么迁移。

#### 从 CosyVoice 同步音频 / 字幕 / 原文稿

`src/` 只读取项目内 `assets/` 下的素材，项目外的东西一律由 `scripts/` 拷进来。
若音频由 CosyVoice 生成，先跑同步脚本（源配置读取 `.env` 的 `COSYVOICE_CONFIG`，
默认 `/Volumes/T9/code/CosyVoice/gen_config.yaml`）：

```bash
# 按 .env 配置同步
sh scripts/cp-audio.sh

# 或临时指定 CosyVoice 配置
COSYVOICE_CONFIG=/path/to/gen_config.yaml sh scripts/cp-audio.sh
```

脚本从 `gen_config.yaml` 读取 `out`（音频）、`srt`（字幕）、`text_file`（原文稿），
按配置文件所在目录解析相对路径，分别同步为 `assets/audio/audio.<源格式>`、`audio.srt`、
`audio.txt`；缺少 `srt` / `text_file` 时只提示跳过，不影响音频同步。
把 `config.yaml` 的 `media.audio` 指向同步过来的音频即可（默认 `assets/audio/audio.m4a`）。

### 3. 生成视频

```bash
# 使用默认配置生成视频
python -m genvideo

# 指定输出文件和尺寸
python -m genvideo --output my_video.mp4 --size HD_720P

# 禁用动画效果
python -m genvideo --animation false

# 查看所有可用尺寸
python -m genvideo --list-sizes
```

### 4. 编排与渲染分两步（可选）

编排本身是渲染流程里的一步。想先审工程文件、改完再出片，就拆成两步：

```bash
# 第一步：只编排，写出工程文件（不选片、不渲染；llm 模式只花一次模型调用）
python -m genvideo --gen-script

# 手改 output/script.yaml（增删轨道、调增益、换素材、改起止）后

# 第二步：按这份工程渲染，不再重新编排
python -m genvideo --script output/script.yaml
```

`--gen-script` 是「生产工程文件」，`--script` 是「消费工程文件」，两者互斥；`--gen-script`
也不与 `--preview` 同用（那个会先跑完选片）。

## 📖 详细使用说明

### 基本用法

#### 1. 准备素材

将图片放入 `assets/images/`，两个目录都可以在 `config.yaml` 的 `media` 区块里修改。

音频、字幕、原文稿都放在 `assets/audio/`，按同名配对（`audio.m4a` → `audio.srt` / `audio.txt`），
用 `scripts/cp-audio.sh` 从 CosyVoice 同步过来。`src/` 不读取项目外的任何文件。

支持的媒体格式：

**图片格式**：

- JPG/JPEG
- PNG
- GIF
- WebP
- TIFF
- BMP

**视频格式**：

- MP4
- MOV
- AVI
- MKV
- WebM
- M4V
- FLV

#### 2. 运行生成

```bash
python -m genvideo
```

程序会自动：

- 扫描 `images/` 目录中的图片
- 按 `media.audio` 读音频，并按同名配对读取字幕（`.srt`）与原文稿（`.txt`）
- 按 `switch.mode` 决定切图时机：
  - `paragraph`（默认）：切分原文稿段落，把每段末尾（段落字数 > `switch.min_chars`）对应到音频时间点
  - `silence`：检测音频静音段，在停顿处切图
- 两种模式共用 `min_pause`（停顿时长下限）、`noise_threshold`（判静音阈值）、`min_interval`（相邻切换点最小间隔）
- 生成轮播视频 `generated.mp4`

### 高级配置

#### 视频尺寸设置

```bash
# 使用预设尺寸
python -m genvideo --size HD_720P          # 1280x720
python -m genvideo --size PORTRAIT_1080P   # 1080x1920 (竖屏)
python -m genvideo --size SQUARE_1080      # 1080x1080 (方形)

# 自定义尺寸
python -m genvideo --size 1920x1080

# 测试尺寸（快速预览）
python -m genvideo --size TEST_SMALL       # 480x360
```

#### 动画和过渡效果

```bash
# 为每张图片启用随机缩放/平移动画（Ken Burns 效果）
python -m genvideo --animation true

# 显式关闭（等价于 config.yaml 里 animation: false）
python -m genvideo --animation false

# 调整过渡效果时长
python -m genvideo --transition 0.5        # 0.5秒过渡
python -m genvideo --transition 2.0        # 2秒过渡
```

> 动画默认**关闭**：静态图片只做一次缩放裁剪后逐帧复用，速度最快。
> 开启 `--animation` 后，平移用纯 numpy 切片实现（几乎无额外开销），
> 缩放需要逐帧重采样（Ken Burns 必需），编码速度会有所下降。

#### 性能和输出控制

```bash
# 指定输出文件
python -m genvideo --output my_video.mp4

# 调整帧率
python -m genvideo --fps 30                # 30fps（更流畅）
python -m genvideo --fps 15                # 15fps（文件更小）

# 限制输出时长（同时截断音频，常用于快速试跑）
python -m genvideo --duration 00:03:00        # 3 分钟
python -m genvideo --duration 1:30            # 1 分 30 秒
python -m genvideo --duration 90              # 90 秒
python -m genvideo --duration 90s             # 带单位：90s / 3m / 1.5h
python -m genvideo --duration 00:01:30.250    # 精确到毫秒

# 指定素材目录（图片与视频混放）
python -m genvideo --media ./my_media

# 指定音频：文件或目录皆可
python -m genvideo --audio ./my_audio.mp3
python -m genvideo --audio ./my_audio_dir
```

#### 视频处理

项目支持图片和视频混合轮播：

```bash
# 图片和视频放在同一个目录（在 config.yaml 里配好，或用参数）
python -m genvideo --media ./media
```

视频处理特性：

- 视频会自动循环播放以匹配分配的时长
- 视频会统一缩放到目标分辨率
- 图片和视频可以混合排序使用
- 动画效果仅应用于图片（视频保持原始播放）

#### 字幕叠加（硬字幕）

默认会自动查找与音频同名的字幕文件（如 `audio.wav` → `audio.srt`）并烧录到画面上；
无需字幕时加 `--subtitles-enabled false` 关闭。

```bash
# 自动查找并叠加同名字幕
python -m genvideo

# 快速预览 无LLM
python -m genvideo  --duration  10 --script output/script.yaml

# 指定字幕文件
python -m genvideo --subtitles ./speech.srt

# 关闭字幕
python -m genvideo --subtitles-enabled false

# 调整字幕样式
python -m genvideo --subtitle-size 0.052       # 字号：占视频高度的比例（推荐）；写 40 则按像素
python -m genvideo --subtitle-bottom 0.1       # 距底部比例（默认 0.08）
python -m genvideo --subtitle-font /path/to/font.ttf   # 指定字体（默认自动选系统中文字体）
```

**字号单位**：`0~1` 是「占视频高度的比例」，`>1` 是像素。配置里默认 `size: 0.021`（竖屏
1080x1920 约 40px）、`size_landscape: 0.052`（横屏 1080p 约 56px），所以换 `size`
（720P → 1080P → 4K、横竖屏切换）时字幕会等比缩放，不会变小或变大。阴影
`stroke_width` 同理：`0~1` 是字号的比例（默认 `0.055` ≈ 3px），`>1` 是像素。
旧配置里的 `size: 40` / `stroke_width: 3` 仍按像素生效，不会被误解。

##### 字幕字体（`subtitle.font`）

`font: null` 时按 `FONT_CANDIDATES` 取系统上第一个可用的中文字体（本机是冬青黑体简体）。
显式指定支持五种写法，**都不区分大小写**：

```yaml
font: /System/Library/Fonts/Hiragino Sans GB.ttc    # 绝对路径
font: assets/fonts/SourceHanSansSC-Regular.otf      # 相对路径（相对运行目录）
font: Hiragino Sans GB.ttc                          # 文件名
font: Hiragino Sans GB                              # 字体名（family）
font: Hiragino Sans GB W6                           # 字体名 + 字重
font: /System/Library/Fonts/Supplemental/Songti.ttc#6   # 路径 + face 序号
```

只写「文件名 / 字体名」时，会在 `FONT_SEARCH_DIRS` 里找：`/System/Library/Fonts`、
`/System/Library/Fonts/Supplemental`、`/Library/Fonts`、`~/Library/Fonts`、
`/usr/share/fonts`、`/usr/local/share/fonts`、`C:/Windows/Fonts`，再加上 macOS
「系统设置 → 字体」里下载的字体目录 `/System/Library/AssetsV2/com_apple_MobileAsset_Font*/*.asset/AssetData`
（报隶书 `Baoli SC`、翩翩体 `Hanzipen SC`、娃娃体 `Wawati SC` 这类只在这里）。

如果这个名字在两个地方都找不到，**不会**回退 `Sans`：纯字体名会原样交给 libass 的字体
提供者（macOS 走 coretext，能命中系统已注册的字体）；只有写的是**路径**且文件不存在时
才告警并回退 `Sans`——那种情况多半是路径拼错了。
索引会枚举 `.ttc` 里的**每个 face**（不只第 0 个），所以 `Heiti SC Medium`、
`Songti SC Regular` 都能命中。名字解析不到时会打印警告并回退 `Sans`，不会静默变字体。

macOS 上实测可用的中文字体（`font` 可以直接写 family 名）：

| family                           | 字重（face 序号）                               | 文件                                         |
| -------------------------------- | ----------------------------------------------- | -------------------------------------------- |
| `Hiragino Sans GB`               | W3 `#0`、W6 `#2`                                | `/System/Library/Fonts/Hiragino Sans GB.ttc` |
| `Heiti SC`                       | Light `#1`、Medium `#1`                         | `STHeiti Light.ttc` / `STHeiti Medium.ttc`   |
| `Songti SC`                      | Regular `#6`、Bold `#1`、Black `#0`、Light `#3` | `Supplemental/Songti.ttc`                    |
| `STSong`                         | Regular `#4`                                    | 同上                                         |
| `LXGW WenKai Medium`（霞鹜文楷） | Regular `#0`                                    | `~/Library/Fonts/LXGWWenKai-Medium.ttf`      |

**字重怎么生效**（容易踩坑）：libass 只按 **family 名**找字体，不认 face 序号，所以
「解析到 `#6`」还不够。实际做法分两种：

- **粗体字重**（`Bold` / `Black` / `Heavy` / `W6`~`W9`）→ ASS 的 `Style` 里写 `Bold=-1`，
  libass 会以 weight 700 请求，coretext / fontconfig 因此挑中半粗或粗体那一档；
- **非粗体但非 Regular 的字重**（`Medium` / `Light`）→ `Fontname` 写「family + 字重」整名
  （`Heiti SC Medium`），coretext 能精确命中；只写 family 时，索引优先取 Regular，
  没有 Regular 才退到 Medium（例如 `Heiti SC` → Medium，不会莫名其妙变成 Light）。

只写 family（如 `Songti SC`）现在拿到的是 **Regular**，而不是 `Songti.ttc` 里的第 0 个
`Songti SC Black`——索引按「Regular > Medium > 其它」排序后才登记 family 键。**写文件名
（`Songti.ttc`）同样取 Regular**，不会因为「文件里第 0 个 face 是 Black」就变粗。

所有名字匹配都**不区分大小写**：`Songti SC` / `songti sc` / `SONGTI.TTC` 解析到同一个 face。
只有「绝对/相对路径」这一种写法受文件系统影响——macOS 的 APFS 默认不区分大小写，Linux 区分，
路径拼错大小写在 Linux 上会真的找不到文件（此时会告警并回退 `Sans`）。

逐帧后端（`frame`）直接按 face 序号取字重，比 ASS 更精确；因此 `--renderer frame`
和 `--renderer ffmpeg` 在同一份配置下字形一致。命令行临时覆盖同理：
`--subtitle-font "Hiragino Sans GB W6"`。

实现说明：

- 字幕解析使用 **PyAV 的 Subtitle API**（`container.streams.subtitles` + `SubtitleStream.decode2`
  得到 `SubtitleSet`，读取 `AssSubtitle` 的文本与时间轴），无需额外第三方字幕库；
- 常见 PyAV 版本差异（如 16.x 的 `dialogue` 属性异常）已做回退兼容。

两种后端烧字幕的方式不同，样式参数（字号 / 颜色 / 底部距离 / 横竖屏两套值 / 去标点 / 最大宽度）都生效：

- **`frame` 后端**：Pillow 生成带描边与半透明底色的 RGBA 图层，再由 MoviePy 按时间区间叠加，底色是**圆角框**；
- **`ffmpeg` 后端**：整轨字幕写成一份临时 `.ass`，用 libass 的 `ass` 滤镜一次烧录（字幕条数不影响滤镜图规模），
  底色框是**直角方框**（libass 的 `BorderStyle=4`，不支持圆角）。中文字体按 `subtitle.font` 解析，
  找不到时自动选系统中文字体。

#### 编码器与渲染后端（性能）

默认 `encoder: auto`，会自动探测并启用硬件编码器（macOS 的 VideoToolbox、NVIDIA 的 NVENC 等），探测不到才回退软件编码 `libx264`：

```bash
# 默认：自动探测硬件编码器（已设为默认，无需显式指定）
python -m genvideo

# 显式指定编码器
python -m genvideo --encoder libx264            # 软件编码（跨平台、画质体积可控）
python -m genvideo --encoder h264_videotoolbox  # macOS 硬编
python -m genvideo --encoder h264_nvenc         # NVIDIA 硬编

# 软件编码速度档位（越快画质略降）
python -m genvideo --encoder libx264 --preset superfast

# 硬件编码器建议适当调高码率
python -m genvideo --encoder h264_videotoolbox --bitrate 12000k
```

`backend` 决定「帧如何生成与合成」：

- `frame`（默认）：MoviePy 逐帧后端。支持视频混排、Ken Burns 动画、可插拔布局（fullscreen/card/hero），灵活但逐帧在 Python 层处理。
- `ffmpeg`：纯 ffmpeg 滤镜链后端。把**缩放、转场、字幕全部下推到 ffmpeg**，整条管线在 ffmpeg 内部完成，配硬件编码器后接近剪辑软件速度。
  图片轮播与**切片背景（视频段）**都走这条链路；整片只编码一次，实测 1080×1920@24fps 约 8 倍实时（≈190 fps）。

```bash
# 图片轮播 + 更快的滤镜链渲染
python -m genvideo --backend ffmpeg
```

> 本地素材目录（`media.type: dir`）里含视频或动画时，`ffmpeg` 后端仍会报错并提示改用 `frame`——那条路径的
> 定位/循环由 MoviePy 负责。切片库（`media.type: database`）固定走 `ffmpeg`，`backend` 参数会被忽略。

### 可用的视频尺寸预设

#### 横屏尺寸

- `HD_720P` (1280×720) - 标准高清
- `HD_1080P` (1920×1080) - 全高清
- `UHD_4K` (3840×2160) - 4K 超高清
- `WIDESCREEN_2K` (2560×1440) - 2K 宽屏

#### 竖屏尺寸（适合短视频平台）

- `PORTRAIT_720P` (720×1280) - 竖屏 720P
- `PORTRAIT_1080P` (1080×1920) - 竖屏 1080P

#### 方形尺寸（适合 Instagram）

- `SQUARE_720` (720×720) - 方形 720
- `SQUARE_1080` (1080×1080) - 方形 1080

#### 测试尺寸

- `TEST_SMALL` (480×360) - 小尺寸测试
- `TEST_MEDIUM` (640×480) - 中等测试尺寸

## 🧪 测试说明

### 测试结构

项目包含完整的测试套件，分为单元测试和集成测试：

```
tests/
├── unit/                     # 单元测试
│   ├── test_config.py       # 配置模块测试
│   ├── test_audio_utils.py  # 音频工具测试
│   ├── test_image_utils.py  # 图片工具测试
│   ├── test_video_utils.py  # 视频工具测试
│   ├── test_slideshow_utils.py # 轮播控制器测试
│   └── test_animation_utils.py # 动画工具测试
├── integration/              # 集成测试
│   └── test_generate_workflow.py # 端到端工作流测试
└── pytest.ini              # pytest 配置
```

### 运行测试

#### 基本测试命令

```bash
# 运行所有测试
python -m pytest tests/

# 运行单元测试
python -m pytest tests/unit/

# 运行集成测试
python -m pytest tests/integration/

# 生成覆盖率报告
python -m pytest tests/ --cov --cov-report=html

# 查看覆盖率报告（HTML格式）
open htmlcov/index.html  # macOS
# 或在浏览器中打开 htmlcov/index.html
```

#### 高级测试选项

```bash
# 详细输出
python -m pytest tests/ -v

# 只运行快速测试（排除slow标记）
python -m pytest tests/ -m "not slow"

# 运行特定测试文件
python -m pytest tests/unit/test_config.py

# 在第一个失败时停止
python -m pytest tests/ -x

# 并行运行（需要 pytest-xdist）
python -m pytest tests/ -n auto
```

### 测试覆盖率

当前测试覆盖率：**80.94%**

#### 各模块覆盖率详情

| 模块                              | 覆盖率 | 状态      |
| --------------------------------- | ------ | --------- |
| config.py                         | 100%   | ✅ 优秀   |
| genvideo/utils/image_utils.py     | 100%   | ✅ 优秀   |
| genvideo/utils/video_utils.py     | 100%   | ✅ 优秀   |
| genvideo/utils/slideshow_utils.py | 91%    | ✅ 良好   |
| genvideo/utils/animation_utils.py | 82%    | ✅ 良好   |
| genvideo/utils/audio_utils.py     | 44%    | ⚠️ 待改进 |

### 测试标记

项目使用 pytest 标记来分类测试：

```python
@pytest.mark.unit          # 单元测试
@pytest.mark.integration   # 集成测试
@pytest.mark.slow          # 慢速测试
@pytest.mark.requires_images   # 需要图片文件
@pytest.mark.requires_audio    # 需要音频文件
```

### 添加新测试

#### 单元测试示例

```python
import pytest
from genvideo.utils.your_module import your_function

@pytest.mark.unit
def test_your_function():
    """测试你的函数"""
    result = your_function("test_input")
    assert result == "expected_output"
```

#### 集成测试示例

```python
import pytest
from genvideo.generate import create_slideshow

@pytest.mark.integration
@pytest.mark.requires_images
@pytest.mark.requires_audio
def test_generate_video_workflow():
    """测试视频生成完整工作流"""
    # 测试代码
    pass
```

## ⚙️ 配置说明

### config.yaml（推荐）

项目根目录的 `config.yaml` 保存各项默认值，**优先级：命令行参数 > config.yaml > 代码内置默认值**。

```yaml
mode: llm # 编排模式（选片 + 音频共用）：llm（模型编排）| embedding（向量 + 启发式）
script: output/script.yaml # 编排产物（当前承载声音轨道），--script 直接消费它
size: HD_720P # 尺寸预设或 "1280x720"
fps: 24 # 帧率（总帧数 = 时长 x fps，直接影响耗时）
duration: null # 输出时长；null = 用完整音频（写法见下）
transition: 1.0 # 媒体切换过渡时长（秒）
encoder: auto # libx264 | h264_videotoolbox | h264_nvenc | ... | auto
preset: veryfast # 仅 libx264 生效
bitrate: 5000k
animation: false # 图片是否加随机缩放/平移动画
backend: frame # frame（MoviePy 逐帧）| ffmpeg（滤镜链，更快；切片库固定用它）
layout: fullscreen # 画面布局组件：fullscreen | card | hero

switch:
  mode: paragraph # paragraph（原文稿段落末尾）| silence（音频静音段）
  min_pause: 0.3 # 两种模式共用：停顿时长下限（秒）；需小于段落间气口（CosyVoice 约 0.4s）
  noise_threshold: -35 # 两种模式共用：判静音的阈值（dB）
  min_interval: 5.0 # 两种模式共用：相邻切换点的最小间隔（秒）
  min_chars: 40 # paragraph 模式：段落字数 > 该值才在段末切图（只数文字与数字）

media:
  dir: assets/images # 素材目录（图片与视频混放，按文件名排序轮播）
  audio: assets/audio/audio.m4a # 音频完整路径（写目录则在该目录里找 audio.wav/audio.mp3）
  output: output/generated.mp4 # 输出文件（目录不存在会自动创建）
  type: dir # dir（本地素材轮播，默认）| database（semantic-video 切片库）
  database: # type=database 时生效（见「切片背景」章节）
    db: /path/to/semantic_video.db # semantic-video 的 SQLite（只读）
    model: BAAI/bge-base-zh-v1.5 # 向量模型名或本地路径
    cache_dir: output/.clips # 截取片段与向量缓存
    priority_videos: [] # 开头几格优先用的影片（assets.id，按格序对应）：[7, 8] = 格 1 用影片 7、格 2 用影片 8

subtitle:
  enabled: true # 是否叠加字幕
  path: null # null = 自动查找与音频同名的 .srt
  font: null # null = 自动选择系统中文字体
  size: null # 字号（像素）；null = 按视频高度自适应（height x 0.05）

  bottom: 0.08 # 距底部高度比例
  max_width: 0.9 # 单行最大宽度比例，超出自动折行
  line_spacing: 1.25 # 行距倍数
  stroke_width: 3 # 描边宽度（像素）

  text_color: "#FFFFFF" # "#RRGGBB" / "#RRGGBBAA" / [r, g, b]
  box_color: [0, 0, 0] # 文字底色
  box_alpha: 150 # 底色透明度 0-255（0 = 只描边不画底色）
```

**输出时长** `duration` 支持多种写法（可精确到毫秒），留空即用完整音频：

```yaml
duration: 00:03:00 # 3 分钟；也可写 180 / 180.5 / 180s / 3m / 1.5h / 3:00 / 00:03:00.250
# duration: null            # 不限制，用完整音频
```

只写想改的键即可，其余自动回落内置默认值。例如做竖屏短视频的字幕样式：

```yaml
subtitle:
  size: 48
  bottom: 0.12
  text_color: "#FFE066"
  box_color: [0, 0, 0]
  box_alpha: 180
```

命令行仍可临时覆盖其中几项（`--subtitle-size` / `--subtitle-font` / `--subtitle-bottom` / `--subtitles-enabled`）：

```bash
python -m genvideo --subtitle-size 20      # 只改这一项，其余沿用 config.yaml
```

> `config.yaml` 解析失败会直接报错并指出文件路径（不会静默忽略你的配置）。
> 读取它需要 `PyYAML`（已在 pyproject.toml 中）。

### 切片背景（semantic-video）

把背景从「本地图片轮播」换成「按解说内容自动配影片镜头」：沿用现有切换点把时间轴切成格子，
取每格内的字幕文字，与 semantic-video 库里每个切片的语义描述做向量相似度打分，取分数最高的
切片作为该格第一镜；一格比这个切片长时，按得分顺序接续下一个候选（每格必有结果，
日志会打印相似度与接续的镜头链，方便人工判断选片质量）。

```bash
# 1. 安装可选依赖（sentence-transformers）
pip install -e ".[clips]"

# 2. 首次运行会下载向量模型（约 95MB；境外站点先 proxy_on）
#    如果 HF 镜像不可用，可临时指定官方站点：
HF_ENDPOINT=https://huggingface.co python -m genvideo

# 3. 在 config.yaml 打开
#    media.type: database
#    media.database.db: /Volumes/T9/code/semantic-video/output/semantic_video.db
python -m genvideo
```

要点：

- **直接查库**：`src` 以只读方式连接 semantic-video 的 SQLite（`media.database.db`），不导出清单。
  读的是 `assets` + `units` 两表：`assets.kind='video'` 的单元当切片，`assets.kind='audio'` 的单元当音频素材；
  库里没有可用数据（源文件缺失、描述为空/四个字段全为「无」、时间无效）时会打印汇总并跳过，需要对方修数据。
- **音频层**：库里有 `kind='audio'` 素材时自动铺多轨，编排方式跟配置顶层的 `mode` 走（选片与音频共用一个开关）：
  `llm`（默认）读文稿切节拍交给模型挑素材；`embedding` 按原文稿段落与素材的 CLAP 向量打分挑素材
  （需要 `semantic-video` CLI：`audio-embed` 现导音频向量、`audio-encode` 编码段落文本，本项目不装 CLAP）。
  **送 `audio-encode` 的文本必须是英文**：CLAP 的文本塔只在英文语料上训练，中文直接编码会明显退化。
  实测「雨夜，主角推开门，雷声滚过」top1 命中 `nokia-resurrection`（0.45，完全不相干），
  换成 `rainy night, thunder and wind` 才正确命中 `mixkit-light-rain-loop`（0.49）；
  「紧张的悬疑氛围」top1 是键盘敲击声，`tense suspenseful atmosphere, strings approaching`
  才命中 `dark-horror-buildup-stinger`。当前 `mode: embedding` 仍直接把中文段落送去编码（效果会退化），
  改造方向是先把段落译成英文再送。这也说明不能用通用文本 embedding 替代：它中文更好，但和音频不在同一空间。
  契约细节见 `semantic-video/docs/adr/0004-clap-embedding-contract.md`。
  **待修（未完成）**：`embedding` 模式的文本入口仍是中文原文（`audio/runtime.py` 的 `beat["text"]`），
  尚未加「先译英文再 `audio-encode`」这一步；在修好之前，`embedding` 的选材质量会低于 `llm`。
  两种模式都把结果写成工程文件 `output/script.yaml`，可手改后用 `--script` 直接渲染。
  **成片时长 = 旁白时长 + 留白**：编排会在段落之间插「人声停、某一路声音独占」的留白（3~12 秒），
  旁白被切成多段后整体后推，留白区间自成画面格——所以成片一定比原音频长。
  `llm` 由模型判断插在哪、留多久、谁独占（音乐铺底 / 环境声 / 音效 / 静音）；
  `embedding` 没有模型判断，按时间均匀插（约每 120s 一处 5s），压在环境声场景上就让环境声独占、其余让音乐铺底。
  **留白只落在段落边界**：旁白是一条连续录音，切在句子中间会听出「话被掐断」。
  `apply_holds` 会把插入点往前吸到最近的段落起点（容差 2s），偏太远的那一处直接不留白并告警。
  字幕同理：SRT 的时间码有 ±0.5s 的抖动，某条字幕可能压住段落边界。`shift_cues` 一律把这条字幕
  截到留白起点——留白期间不显示任何字幕，绝不会把留白时长算进显示时间（原来会把字幕拉长 4~6 秒）。
  转场音效**只用中性风声**（名字带 `whoosh / air / sweep / swish` 的转场素材，鼓点、riser、喜剧音效一律排除），
  池里没有中性素材就不挂；挂载位置**结束在岔口上**（提前 `duration` 起播）。
  `llm` 模式只在模型标了 `transition: true` 的节拍末尾挂（全片 3~8 处），`embedding` 模式在每个画面切点挂。
  **电平按素材响度归一，不信模型给的绝对值**：`gain_db = 目标 - 素材 loudness_db`
  （音乐 -28 / 环境声 -24 / 音效 -20 / 转场 -22，旁白母带实测约 -14.7），模型给的 dB 只当 ±3dB 微调——
  否则同一部片里音乐自身能差 11dB，首段会明显吵。
  **混音优先级：旁白 > 环境声 > 音乐 > 音效 / 转场**，两条链路分开处理：
  - 音乐 / 环境声：旁白 + 音效混成 key 送 `sidechaincompress` 实时闪避；
  - 音效 / 转场：**不走压缩器**。编译期（`audio/compile.py`）算每条音效与旁白实际发声区间的交集，
    只在重叠的那几秒降 6dB，前后各留 0.15s / 0.08s 的过渡，不重叠的部分保持原音量。
    压缩器的 attack/release 会把 2 秒 whoosh 的音头一起压掉，所以按时间轴静态控制更可控、也能手改。
    重叠短于 0.15s 不处理。参数见 `audio_mix.py` 的 `SFX_DUCK_*`。
    音量与闪避参数是 `src/genvideo/utils/audio_mix.py` 顶部的常量，各轨目标电平是 `audio/script.py` 的 `TARGET_LOUDNESS`。
    **选材依据写进工程文件**：每条 clip 可带 `selection`（`method: llm|clap|rule`、`reason`、
    `score`、`model`），只用于追溯、不参与渲染；旧工程没有这个字段照常渲染。
    音效由标签（`背景音乐 / 音效 / 环境音`）判用途，没有 CLAP 标签时按所在目录（`Audio/bgm`、`Audio/effect`）兜底。
    **音频标签按维度使用**：素材库按 `乐器 / 事件 / 来源 / 情绪 / 风格 / 质感 / 节奏 / 结构 / 用途 / 人声特征`
    十个维度独立判定，读进 `AudioUnit.tag_details`（含维度、来源、置信状态、分数），提示词里写成
    `标签 事件·滴水、来源·雨声/雷声` 这样带维度、同维度合并的形式（最多 5 个）​。`status=uncertain`
    （维度内前两名太近）的标签**不进提示词**，否则模型会把噪声当特征（例如把雨声说成雷声）；
    只有全部标签都不可信时才退而用原名做角色兜底。
    **描述只取语义部分**：素材库的 `description` 以技术参数为主（`时长 15.0s / 44.1kHz / 响度 -30.5
dBFS / 谱质心 2670Hz / 风格：雨声、雷声`），而清单里已经单独列了时长与响度，原文照搬既重复又会
    把末尾真正的语义挤出 40 字窗口。`semantic_description` 只取「风格：」之后的部分（无该标记时按
    `/` 切段、丢掉含技术参数的段），再与标签去重——标签已经说过的词不重复，只补 `（钢琴、合唱）`。
    `description_source`（`vlm` / `clap` / `dsp`）与 `role_margin`（角色判定第一名与第二名的分差）
    一并读入：前者判断描述是否有语义，后者衡量角色判定可靠度。老版库没有这些列时逐列降级。
    **转场只挑中性气流声**：先看标签（`事件·呼啸`、`来源·风声`），再看文件名（`whoosh / air / sweep`），
    鼓点、riser、喜剧音效两类都不沾，一律排除；池里没有中性素材就不挂转场。
- **固定走 `ffmpeg` 滤镜链**：切片路径不再逐帧合成，`backend` 参数被忽略（传 `frame` 只会打印提示），
  成片一次性编码，字幕由 libass 整轨烧录。
- **画面按 fullscreen 铺满**：切片会缩放到成片尺寸并裁切（cover），`card` / `hero` 的布局参数不生效。
- **开头指定影片**：`media.database.priority_videos` 按格序写影片 id（如 `[7, 8]`，即 `assets.id`），第 1 格优先用影片 7、
  第 2 格优先用影片 8。它只把该影片的切片提到候选最前面，广告过滤 / 时长不足 / 片段去重规则照旧；
  该影片没有可用切片时自动退回正常匹配，日志会打印每格的优先结果。
- **横竖版跟随 `size`**：横屏成片（`HD_1080P` 等）优先挑横版切片，竖屏成片（`PORTRAIT_1080P`）优先挑竖版切片；
  判断依据是源片尺寸（`assets.width/height`），只重排候选、不淘汰，同向切片用完后照常落到异向切片。
  尺寸未知的切片不参与取舍。
- **一格多镜**：第一镜取内容相关度最高的切片，剩余时长按得分顺序接续下一镜（广告 / 文字卡 /
  本片用过的切片跳过，同一格内不重复），镜与镜之间硬切、格与格之间保留 `transition` 转场；
  只有候选全部用完才回到循环填满（日志会标「循环填充」）。不足 1.5 秒的切片不单独成镜，避免闪帧。
  截取结果与向量都存在 `media.database.cache_dir`，同一镜重复渲染直接复用（缓存文件名带版本前缀，
  编码参数变化后旧片不会被误用）。同一 clip 被多个镜头选中时只从源片转码一次
  （生成长度足够的「母版」），其余镜头从母版派生。
- **耗时分布**：日志会打印 `[计时] 静音检测 / 切片截取 / 渲染` 三段耗时，便于定位瓶颈。
  实测（1080×1920@24fps，整片 853.9 秒、42 个切换点）：

  | 阶段       | 首轮（无缓存） | 再次运行（缓存命中）            |
  | ---------- | -------------- | ------------------------------- |
  | 静音检测   | 0.2s           | 0.2s                            |
  | 切片截取   | 157.1s         | 11.9s（其中向量模型加载约 10s） |
  | 渲染       | 122.8s         | 124.7s                          |
  | **总耗时** | **4 分 40 秒** | **2 分 17 秒**                  |

  逐帧后端（`frame`）同一条片约 73 分 34 秒，即渲染环节快了约 40 倍（≈167~187 fps vs 4.65 fps）。

- **匹配质量**：分数是余弦相似度，中文小模型下 0.4~0.6 属正常区间；想更准可以换更大的模型
  （`media.database.model` 支持任意 sentence-transformers 模型名或本地路径）。
- **CLAP 模式的中文处理**：`audio.mode: embedding` 用 CLAP 编码段落，而 CLAP 的文本塔是英文语料
  训练的——中文直接送进去，向量会落到不相关区域（实测「雨打屋檐」最像「街头人声」）。现在先用
  大模型把每段压成 5~8 个英文关键词再编码，结果缓存在 `output/.audio_embed/text-translation.json`
  （同一段只翻一次，重跑零成本）；模型不可用、超时或返回格式不对时自动回退原文，不阻断出片。
- **标签参与 rerank**：向量判断的是「氛围像不像」，素材库标签补的是「具体是什么声音」。段落里
  出现了某个标签（完整包含，或首尾字都在——`雨声` 匹配「雨打屋檐的声音」）就给该素材 +0.05，
  最多算 3 个。中文段落与中文标签直接对上号，不需要翻译。命中后排序会翻转的是那些「余弦只差
  0.02~0.05」的情形，正是中文误判最容易出错的地方。
- **画面预检（广告 / 文字卡）**：每格候选按得分从高到低检查，抽帧 OCR 后判两件事——
  命中博彩/推广关键词（广告）或画面只有居中文字（片头片尾演职员表、章节标题卡）都跳过，改用下一个候选；
  全部候选都命中时仍用最高分那个，保证视频照常生成。判定结果按切片缓存在 `ad_checks.json`，
  重复渲染不重复识别。

### 片头与片尾

成片最前面可以加一段**独立的标题画面**（0.5~1s，大字居中），结尾失焦 + 标题渐现收尾：

```yaml
title:
  enabled: true
  text: 刻奇与幻想，昆德拉与拉康 # null = media.title → 文稿文件名
  duration: 0.8 # 独占时长（秒）
  font: Songti SC # 与 subtitle.font 同一套写法
  size: 0.09 # 占视频高度的比例（1080p 约 97px）
  color: "#FFFFFF"
  background_mode: frame # frame = 正片第一镜的一帧做底（默认）；color = 纯色
  background_dim: 0.25 # 压暗强度（0 不压暗，1 全黑），与模糊一起随片头收敛到 0
  background_blur: 36 # **起始**模糊半径（像素）：对焦渐变的起点，收尾归零
  background: "#000000" # background_mode=color 时的底色
  fade_in: null # 淡入：null = 整段匀速渐变；数字 = 秒；0 = 直接出现
  fade_out: 0.4 # 片头 → 正文的交叉淡化（秒），0 = 硬切
  max_width: 0.86 # 超过这个宽度自动折行/缩字号

outro:
  enabled: true
  fade: 1.5       # 额外延长的片尾（秒）：末帧失焦 + 压暗 + 标题渐现
  audio_fade: null  # 音乐/环境声/音效的淡出；null = 与 fade 一致。旁白不参与
```

几个要点：

- **片头独占时间**：旁白、字幕、画面切点整体后移同一个偏移量（`AudioProject.with_intro`），
  成片变长 `duration` 秒。`--duration 8` 得到的是 8 + 0.8 = 8.8s，`--duration` 只截正文；
- **底色不是纯黑**：默认 `background_mode: frame`，从正片第一镜抽一帧，模糊后压暗 55% 做底，
  标题像浮在画面上；片头结束切到正片时是「由虚到实」，像对了一次焦。想要纯色横幅改成 `color`；
- **渐变以对焦为主**：片头是逐帧渲染的视频，**背景**从 `background_blur` 的模糊一路收到清晰，
  压暗（`background_dim`）与亮度也同步收敛到「不处理」——最后一帧与正文首帧逐像素一致，
  交叉淡化时画面不跳，只有标题在淡出。标题单独叠在最上层，全程保持清晰；
  清晰成分按 1.5 次幂进场（人眼对「清晰度」的感知是凸的，线性混合会显得前半段没变化、
  最后突然锐利）；
- **片头里有「封面帧」**：渐变在片头时长的 75% 处就收敛（`FOCUS_SETTLE`），之后到交叉
  淡化开始之间是**清晰背景 + 完整标题 + 无字幕**的静止画面（0.8s 片头约 0.2s 窗口，
  即 0.6~0.8s）。想截封面就取这一段：`ffmpeg -ss 0.75 -i output/generated.mp4 -frames:v 1 cover.png`；
  想要更长的窗口就把 `title.duration` 调大（窗口按比例变长）；
- **片尾与片头对称，重在 `background_blur`**：片尾不是简单变黑，而是从最后一镜的末帧出发，
  **由清晰渐变到「70% 模糊混合 + 压暗 25%」**，标题同时逐渐显现，最后停在
  「模糊 + 压暗的画面 + 完整标题」而不是黑场。模糊终点混的是片头那套「模糊版 ↔ 清晰版」
  的 70%（`OUTRO_BLUR_MIX`），半径用同一个 `title.background_blur`（片头是模糊起点，片尾是
  模糊终点）；压暗沿用 `title.background_dim`（默认 0.25），标题透明度在片尾 80% 处收敛。
  `outro.fade` 秒是**额外加在成片末尾**的一段独立视频，所以 `--duration 8` 实际输出
  8 + 0.8（片头）+ 1.5（片尾）= 10.3s；
- **只淡音乐，不动旁白**：`audio_fade` 挂在音乐/环境声/音效的 bus 上，旁白那条线不进淡出
  （结尾被压低会听不清最后一句）。音频会截在正文结束处、之后补静音，所以片尾是安静的；
  只有旁白、没有其他轨道时完全不淡出；
- **两段渐变速率要对齐**：片头内部（0~0.8s）与「片头 → 正文」的交叉淡化是两段渐变，
  如果交叉段太快，观感就是「一直很慢，最后一秒突然一亮」。把 `background_dim` 压到 0.25
  （片头全亮时亮度接近正文）并把 `fade_out` 拉到 0.4s，两段每帧变化量就基本一致
  （实测 +1.43/帧 与 +1.79/帧）；
  片头结束用 `fade_out` 与正文交叉淡化（xfade，标题渐隐、第一镜渐显），`fade_out` 超过片头
  时长的 60% 会被截断，否则标题来不及看清；
- **标题来源统一**：`title.text` → `media.title` → 文稿文件名（`audio.m4a`、`narration.m4a`
  这类通用名跳过）→ 工程名。这套链算出的就是**默认标题**：`card` / `hero` 等布局的 `title`
  缺省（`null`）时自动用它，所以改一处 `title.text` 全片生效；某布局想单独换文案，再单独填；
- **字号与折行**：`size` 与字幕同单位（`0~1` 占高度，`>1` 像素）。标题最多 2 行，优先在标点后
  断行（`刻奇与幻想，` / `昆德拉与拉康`），放不下就等比缩字号，不会出画；
- **字体**：`font` 支持路径 / 文件名 / 字体名 / 字体名+字重 / `#序号`，与字幕完全一致；
- **关掉就是原样**：`enabled: false` 或把时长都设 0 时不生成任何额外滤镜，输出与开启前逐帧一致；
- 片头只在切片模式（`media.type: database`）生效（它需要平移时间轴）；片尾对两种模式都生效。

### 预览选中的片段

渲染成片之前先看选片，不进入渲染：

```bash
python -m genvideo --preview
```

产出 `output/preview/`：

- `index.html`：每格一张卡片——影片名、源区间、得分、内容、标签、描述、3 张缩略图，以及可点播的片段
- `clips_preview.mp4`：每格取开头 1.5 秒硬切拼成的快剪片（无转场、无字幕、无音轨），用来感受节奏

预览只读 `cache_dir` 里已经切好的片段，不重新解码源片；被画面预检（广告 / 文字卡）跳过的候选会列在页面末尾。
仅对 `media.type: database` 生效。

### 画面布局组件

画面层是**可插拔的组件**，用 `layout` 切换（`--layout` 可临时覆盖）。
内置两个，字幕是另一个独立组件，始终叠加在上面：

| 组件         | 说明                                                        |
| ------------ | ----------------------------------------------------------- |
| `fullscreen` | 全屏铺满：图片覆盖式缩放 + 居中裁剪（默认）                 |
| `card`       | 卡片式：背景模糊压暗铺满 + 前景留边圆角卡片（不铺满）+ 标题 |

`fullscreen` 的画面适配方式由 `fit` 控制（类比 CSS `background-size`），
切片背景（`media.type: database`）共用同一个值：

```yaml
layouts:
  fullscreen:
    fit:
      cover # cover=裁剪铺满（默认，无黑边）
      # contain=完整显示，多余部分补黑边
      # fill=拉伸铺满，不保持比例
    position: center # 裁剪位置，仅 fit=cover 生效
```

`card` / `hero` 的前景图固定按 cover 取景，不受 `fit` 影响。

切片背景用 `cover` 时，会先探测并裁掉源片自带的黑边（letterbox / pillarbox）。
源片自己刻进画面的黑边不会被 cover 裁掉——宽高比与成片一致时（比如 16:9 片源
里画着 2.39:1 画面），放大后黑边原样留在画面里。

```yaml
layout: card # fullscreen | card

layouts:
  card:
    inset: 0.07 # 卡片四周留白（占短边比例）
    radius: 40 # 圆角半径（像素）
    shadow: 24 # 阴影模糊半径（0 = 不画）
    background_blur: 24 # 背景模糊半径（0 = 不模糊）
    background_darken: 0.35 # 背景压暗强度 0~1
    title: null # 标题；null = 用片头的 title.text
    title_size: 60
    title_color: "#FFFFFF"
    title_position: top # top | bottom
```

```bash
# 标题不写时自动取音频文件名，例如「017、第14节：资产配置的真正含义」
python -m genvideo --layout card
```

**新增一个组件**：在 `src/genvideo/utils/layouts.py` 里写一个函数（签名
`fn(source_image, video_size, duration, options) -> frame(t)`），用
`@register_layout("名字")` 注册即可，随后 `layout: 名字` 就能用。

### VideoSize 预设类

在 `src/genvideo/config.py` 中定义了所有可用的视频尺寸预设：

```python
from genvideo.config import VideoSize, parse_video_size

# 使用预设
size = VideoSize.HD_720P  # (1280, 720)

# 解析字符串
size = parse_video_size("PORTRAIT_1080P")  # (1080, 1920)

# 解析自定义格式
size = parse_video_size("1920x1080")  # (1920, 1080)
```

### 动画配置

```python
from genvideo.utils.animation_utils import AnimationConfig, EasingCurve

# 创建自定义动画配置
config = AnimationConfig(
    animation_type="zoom",
    intensity=0.2,
    easing=EasingCurve.EASE_IN_OUT_QUAD
)
```

## 🔧 开发指南

### 项目结构

```
genVideo/
├── README.md              # 项目说明文档
├── AGENTS.md              # 项目目标和依赖说明
├── pyproject.toml         # 项目元数据 / 依赖 / CLI 入口（genvideo 命令）
├── assets/               # 素材（默认位置，可在 config.yaml 改）
│   ├── images/           # 图片
│   └── audio/            # 音频 audio.<格式> + 同名字幕 audio.srt + 原文稿 audio.txt
├── output/               # 生成结果（自动创建）
├── scripts/
│   └── cp-audio.sh        # 从 CosyVoice 的 gen_config.yaml 同步 音频/字幕/原文稿 到 assets/audio/
├── src/                  # 源码（src 布局，标准 Python 库项目）
│   └── genvideo/
│       ├── __init__.py    # 包元数据与轻量公共 API
│       ├── __main__.py    # 支持 `python -m genvideo`
│       ├── config.py      # 配置管理（尺寸预设 + config.yaml 读取）
│       ├── config.yaml    # 默认配置（目录/尺寸/帧率/编码器/字幕样式）
│       ├── generate.py    # 主程序入口（create_slideshow + CLI main）
│       ├── render/        # 渲染层（编码器选择 / 进度计时 / ffmpeg 滤镜链后端）
│       │   ├── encoder.py # 硬件编码器探测 + auto 解析 + 编码参数
│       │   ├── progress.py # 渲染进度与 fps 计时
│       │   ├── subtitles_ass.py # ASS 字幕构建（libass 烧录用，横竖屏样式映射）
│       │   └── ffmpeg.py  # ffmpeg 滤镜链后端（缩放/字幕/转场下推）
│       └── utils/         # 工具模块
│           ├── audio_utils.py    # 音频处理工具
│           ├── media_utils.py    # 媒体处理工具（图片+视频）
│           ├── image_utils.py    # 图片处理工具（兼容旧版）
│           ├── video_utils.py    # 视频处理工具
│           ├── subtitle_utils.py # 字幕解析与渲染
│           ├── script_utils.py   # CosyVoice 三件套 + 原文稿段落切图时机
│           ├── clip_utils.py     # semantic-video 切片背景：查库/匹配/截取
│           ├── layouts.py        # 画面布局组件（fullscreen / card / hero，可插拔）
│           ├── slideshow_utils.py # 轮播控制器
│           └── animation_utils.py # 动画效果工具
└── tests/                # 测试目录
    ├── unit/             # 单元测试
    ├── integration/      # 集成测试
    ├── data/             # 测试数据
    ├── fixtures/         # 测试夹具
    └── TESTING_REPORT.md # 测试报告
```

### 添加新功能

1. **添加新的视频尺寸预设**：

   ```python
   # 在 src/genvideo/config.py 中添加
   MY_CUSTOM_SIZE = (1024, 768)
   ```

2. **添加新的动画效果**：

   ```python
   # 在 src/genvideo/utils/animation_utils.py 中扩展
   class AnimationType:
       MY_NEW_ANIMATION = "my_new_animation"
   ```

3. **添加新的工具函数**：
   ```python
   # 在相应的 src/genvideo/utils/*.py 中添加
   def my_new_function():
       """新功能说明"""
       pass
   ```

### 代码规范

- 遵循 PEP 8 代码风格
- 添加类型注解
- 编写文档字符串
- 为新功能添加测试
- 确保测试覆盖率不低于 80%

## 🐛 故障排除

### 常见问题

#### 1. 找不到素材文件

```
错误: 素材目录不存在: assets/images
错误: 目录 `assets/images` 中没有可用的媒体文件。
```

**解决方案**：

- 把图片/视频放入 `assets/images/`，或在 `config.yaml` 里改 `media.dir`
- 确保素材格式正确（图片 jpg/jpeg/png/gif/webp/tiff/bmp；视频 mp4/mov/avi/mkv/webm/m4v/flv）
- 临时指定：`--media ./my_media`
- 若素材在旧目录，可在 `config.yaml` 写 `media.dir: media`

#### 2. 找不到音频文件

```
错误: 未找到音频文件（查找位置: `assets/audio/audio.wav`）。
```

**解决方案**：

- 把音频放到 `assets/audio/`，或在 `config.yaml` 的 `media.audio` 里写完整路径
- 临时指定：`--audio ./my_audio.mp3`（文件或目录都可以）
- 字幕需与音频同名（`xxx.wav` → `xxx.srt`），否则用 `subtitle.path` 指定

#### 3. MoviePy 版本兼容性

```
AttributeError: module 'moviepy' has no attribute 'VideoFileClip'
```

**解决方案**：

```bash
# 升级到最新版本
pip install --upgrade moviepy

# 或安装特定版本
pip install moviepy==2.0.0
```

#### 4. PyAV 音频处理问题

**解决方案**：

```bash
# 升级 PyAV
pip install --upgrade av

# 如果仍有问题，重新安装
pip uninstall av
pip install av
```

#### 5. FFmpeg 路径问题

**解决方案**：

```bash
# 安装 FFmpeg
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt-get install ffmpeg

# Windows (使用 conda)
conda install ffmpeg
```

### 调试模式

启用详细日志输出：

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 📈 性能优化

### 提升生成速度

1. **使用较小的测试尺寸进行预览**：

   ```bash
   python -m genvideo --size TEST_SMALL
   ```

2. **降低帧率**：

   ```bash
   python -m genvideo --fps 15
   ```

3. **禁用动画效果**：

   ```bash
   python -m genvideo --animation false
   ```

4. **减少过渡效果时长**：
   ```bash
   python -m genvideo --transition 0.3
   ```

### 内存优化

- 对于大量图片，使用较小的测试尺寸进行调试
- 分批处理大量素材
- 及时释放不需要的视频片段对象

## 🤝 贡献指南

欢迎提交 Issue 和 Pull Request！

### 贡献流程

1. Fork 项目
2. 创建特性分支：`git checkout -b feature/new-feature`
3. 提交更改：`git commit -am 'Add new feature'`
4. 推送分支：`git push origin feature/new-feature`
5. 提交 Pull Request

### 提交规范

- **feat**: 新功能
- **fix**: 修复 bug
- **docs**: 文档更新
- **test**: 测试相关
- **refactor**: 代码重构
- **style**: 代码格式调整

## 📄 许可证

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE) 文件。

## 🙏 致谢

- [MoviePy](https://github.com/Zulko/moviepy) - 强大的 Python 视频处理库
- [PyAV](https://github.com/PyAV-Org/PyAV) - Python 的 FFmpeg 绑定
- [NumPy](https://numpy.org/) - 科学计算基础库

## 📞 联系方式

如有问题或建议，请通过以下方式联系：

- 提交 [Issue](../../issues)
- 发送邮件至：[your-email@example.com]

---

⭐ 如果这个项目对你有帮助，请给个 Star！
