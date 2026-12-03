"""
preview_utils.py 的单元测试（选片预览）

覆盖：
- build_preview_video：ffmpeg 命令组装（每格 trim + concat）、失败时报错
- write_preview_page：影片/标签/描述/跳过项/转义都进页面
- build_preview：缩略图 + 页面 + 快剪视频一起产出
- generate._log_chosen_clip：日志带影片、源区间、标签、描述
"""
import types

import pytest

from genvideo.utils import preview_utils
from genvideo.utils.clip_utils import ClipInfo
from genvideo.utils.preview_utils import (
    _card,
    _summary_block,
    PreviewItem,
    PreviewSkipped,
    build_preview,
    build_preview_video,
    write_preview_page,
)


def _item(index=0, total=3, start=0.0, end=10.0, clip_path="/tmp/c1.mp4",
          text="这一段讲的是孤独与记忆。"):
    return PreviewItem(
        index=index,
        total=total,
        start=start,
        end=end,
        clip_path=clip_path,
        clip_id="1-37",
        score=0.6234,
        film="事实.mp4",
        content="b_roll",
        source_duration=23.4,
        looped=False,
        description="场景：户外\n人物：一个女性",
        text=text,
        tags=("人物", "中景"),
    )


class TestBuildPreviewVideo:
    def test_command_trims_and_concats(self, monkeypatch, tmp_path):
        calls = []
        monkeypatch.setattr(preview_utils, "_ffmpeg_exe", lambda: "ffmpeg")
        monkeypatch.setattr(
            preview_utils.subprocess, "run",
            lambda cmd, **kwargs: calls.append(cmd) or types.SimpleNamespace(returncode=0, stderr=""),
        )
        clips = [str(tmp_path / "a.mp4"), str(tmp_path / "b.mp4")]
        for path in clips:
            open(path, "wb").close()
        out = str(tmp_path / "preview.mp4")

        result = build_preview_video([_item(clip_path=clips[0]), _item(clip_path=clips[1])], out, (1920, 1080))

        assert result == out
        cmd = calls[0]
        assert [cmd[cmd.index("-i") + 1]] + [cmd[i + 1] for i, part in enumerate(cmd) if part == "-i"][1:] == clips
        filters = cmd[cmd.index("-filter_complex") + 1]
        assert filters.count("trim=0:1.500") == 2
        assert "concat=n=2:v=1:a=0" in filters
        assert "-an" in cmd and out in cmd

    def test_missing_files_returns_none(self, monkeypatch, tmp_path):
        monkeypatch.setattr(preview_utils, "_ffmpeg_exe", lambda: "ffmpeg")
        assert build_preview_video([_item(clip_path=str(tmp_path / "nope.mp4"))], str(tmp_path / "o.mp4"), (640, 360)) is None

    def test_failure_raises(self, monkeypatch, tmp_path):
        clip = tmp_path / "a.mp4"
        clip.write_bytes(b"")
        monkeypatch.setattr(preview_utils, "_ffmpeg_exe", lambda: "ffmpeg")
        monkeypatch.setattr(
            preview_utils.subprocess, "run",
            lambda cmd, **kwargs: types.SimpleNamespace(returncode=1, stderr="boom\nbad"),
        )
        with pytest.raises(RuntimeError, match="生成预览视频失败"):
            build_preview_video([_item(clip_path=str(clip))], str(tmp_path / "o.mp4"), (640, 360))


class TestWritePreviewPage:
    def test_page_contains_details(self, tmp_path):
        items = [_item(), _item(index=1, start=10.0, end=20.0, clip_path="/tmp/c2.mp4")]
        skipped = [
            PreviewSkipped(index=1, clip_id="1-37", film="事实.mp4", hits=("娱乐城", "葡京"),
                           start=589.1, end=612.5)
        ]
        page = write_preview_page(items, str(tmp_path), skipped, "assets/audio/audio.m4a", 20.0)
        text = open(page, encoding="utf-8").read()

        assert "事实.mp4" in text
        assert "clip 1-37" in text and "得分 0.623" in text
        assert "人物" in text and "中景" in text
        assert "场景：户外" in text
        assert "字幕" in text and "这一段讲的是孤独与记忆。" in text
        assert "被跳过（广告 / 文字卡）" in text and "娱乐城" in text
        assert "audio.m4a" in text
        assert text.count("<video") == 2

    def test_page_shows_placeholder_without_text(self, tmp_path):
        page = write_preview_page([_item(text="")], str(tmp_path))
        assert "（这一格没有字幕）" in open(page, encoding="utf-8").read()

    def test_html_escapes_description(self, tmp_path):
        item = _item()
        item.description = "<script>alert(1)</script>"
        item.tags = ("a<b",)
        page = write_preview_page([item], str(tmp_path))
        text = open(page, encoding="utf-8").read()
        assert "<script>alert(1)</script>" not in text
        assert "&lt;script&gt;" in text and "a&lt;b" in text


class TestBuildPreview:
    def test_writes_thumbs_page_and_video(self, monkeypatch, tmp_path):
        monkeypatch.setattr(preview_utils, "_save_frame", lambda path, moment, dst: open(dst, "wb").close() or True)
        monkeypatch.setattr(
            preview_utils, "build_preview_video",
            lambda items, out, stage, **kwargs: out,
        )
        item = _item(clip_path=str(tmp_path / "clips" / "c1.mp4"))
        page, video = build_preview([item], str(tmp_path / "preview"), (1920, 1080))

        assert page.endswith("index.html") and video.endswith("clips_preview.mp4")
        assert len(item.thumbnails) == 3
        assert item.clip_href == "../clips/c1.mp4"
        text = open(page, encoding="utf-8").read()
        assert "../clips/c1.mp4" in text and "thumbs/01_0.jpg" in text


class TestChosenClipLog:
    def _clip(self):
        return ClipInfo(
            clip_id="1-37", video_path="/x/事实.mp4", start=589.12, end=612.53,
            duration=23.4, description="场景：户外\n人物：女性", content="b_roll",
            tags=("人物", "中景"), video_name="事实.mp4",
        )

    def test_log_has_film_tags_and_description(self, capsys):
        from genvideo.generate import _log_chosen_clip

        _log_chosen_clip(0, 3, 0.0, 10.0, {"clip": self._clip(), "score": 0.6, "looped": False})
        out = capsys.readouterr().out
        assert "格 1/3: 0.00-10.00s ← clip 1-37" in out
        assert "影片: 事实.mp4" in out and "源区间: 589.12-612.53s" in out
        assert "标签: 人物/中景" in out
        assert "描述: 场景：户外 人物：女性" in out

    def test_long_description_truncated(self, capsys):
        from genvideo.generate import _log_chosen_clip

        clip = self._clip()
        clip.description = "场景：" + "很长的描述" * 40
        _log_chosen_clip(0, 1, 0.0, 1.0, {"clip": clip, "score": 0.5, "looped": True})
        out = capsys.readouterr().out
        assert "…" in out and "循环填充" in out


class TestUsageSummary:
    """预览页底部的素材使用总结：复用、影片数、接续片段"""

    @staticmethod
    def _item(index, clip_id="57-71", film="伊万", extra=()):
        return PreviewItem(
            index=index, total=3, start=index * 5.0, end=index * 5.0 + 5,
            clip_path="", clip_id=clip_id, score=0.9, film=film, content="",
            source_duration=16.0, looped=False, description="", text="t",
            extra_shots=extra,
        )

    def test_reports_reuse(self):
        block = _summary_block([self._item(0), self._item(1)])
        assert "2 格 2 镜" in block
        assert "57-71 × 2" in block and "重复 1 处" in block

    def test_reports_no_reuse(self):
        block = _summary_block([self._item(0), self._item(1, "4-418", "28年后")])
        assert "没有切片被重复使用" in block
        assert "2 条不同切片" in block

    def test_counts_extra_shots_and_films(self):
        item = self._item(0, extra=(("4-418", "28年后"),))
        block = _summary_block([item])
        assert "1 格 2 镜" in block and "2 部影片" in block

    def test_card_shows_extra_film(self):
        page = _card(self._item(0, extra=(("4-418", "28年后"),)))
        assert "接续" in page and "28年后" in page
