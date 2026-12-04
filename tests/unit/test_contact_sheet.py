"""
选片核对图：两张图的落地与路径解析。

缩略图用临时生成的纯色小图模拟，不依赖真实素材库；重点是「找不到缩略图不崩、
分页正确、选中项能标出来」这三件容易写错的事。
"""
import os

import pytest
from PIL import Image

from genvideo.utils import contact_sheet as cs
from genvideo.utils.clip_utils import ClipInfo


def _clip(clip_id="1-0", thumb=""):
    return ClipInfo(
        clip_id, "/v.mp4", 0.0, 5.0, 5.0, "场景：森林", video_name="某片", thumbnail_path=thumb
    )


def _thumb(path, color=(200, 120, 40)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (480, 270), color).save(path)
    return path


class TestResolveThumbnail:
    def test_absolute_path(self, tmp_path):
        path = _thumb(str(tmp_path / "a.jpg"))
        assert cs.resolve_thumbnail(_clip(thumb=path)) == path

    def test_relative_to_db_root(self, tmp_path):
        root = tmp_path / "proj"
        _thumb(str(root / "output" / "thumbs" / "a.jpg"))
        clip = _clip(thumb="output/thumbs/a.jpg")
        assert cs.resolve_thumbnail(clip, str(root)) == str(root / "output" / "thumbs" / "a.jpg")

    def test_missing_returns_none(self):
        assert cs.resolve_thumbnail(_clip(thumb="output/thumbs/none.jpg"), "/tmp/nowhere") is None
        assert cs.resolve_thumbnail(_clip(thumb="")) is None


class TestOverview:
    @staticmethod
    def _cells(tmp_path):
        cells = []
        for index in range(3):
            thumb = _thumb(str(tmp_path / f"t{index}.jpg"))
            cells.append(
                {
                    "index": index,
                    "text": f"第 {index} 段",
                    "shots": [{"clip": _clip(f"{index}-0", thumb)}],
                }
            )
        return cells

    def test_writes_image(self, tmp_path):
        cells = self._cells(tmp_path)
        out = cs.build_overview(cells, str(tmp_path / "overview.jpg"), subtitle="总览")
        assert os.path.exists(out)
        with Image.open(out) as image:
            assert image.width > cs.THUMB[0]

    def test_all_shots_of_a_cell_are_shown(self, tmp_path):
        """接续换镜的格子有多条，总览要把它们都排进去"""
        thumb = _thumb(str(tmp_path / "t.jpg"))
        cells = [
            {
                "index": 0,
                "text": "一段",
                "shots": [{"clip": _clip("1-0", thumb)}, {"clip": _clip("1-1", thumb)}],
            }
        ]
        out = cs.build_overview(cells, str(tmp_path / "o.jpg"))
        with Image.open(out) as image:
            # 两张缩略图并排：宽度至少两列
            assert image.width >= cs.THUMB[0] * 2

    def test_empty_raises(self, tmp_path):
        with pytest.raises(ValueError):
            cs.build_overview([], str(tmp_path / "o.jpg"))


class TestGrids:
    @staticmethod
    def _data(tmp_path, cells=2, per_cell=3):
        thumb = _thumb(str(tmp_path / "t.jpg"))
        cells_data, candidates = [], []
        for index in range(cells):
            options = [
                (_clip(f"{index}-{rank}", thumb), 0.9 - rank * 0.05)
                for rank in range(per_cell)
            ]
            cells_data.append({"index": index, "text": f"第 {index} 段旁白", "shots": []})
            candidates.append(options)
        return cells_data, candidates

    def test_writes_single_sheet(self, tmp_path):
        cells, candidates = self._data(tmp_path)
        paths = cs.build_grids(cells, candidates, {0: "0-1"}, str(tmp_path / "out"))
        assert len(paths) == 1
        assert os.path.exists(paths[0])

    def test_chunks_by_rows(self, tmp_path):
        cells, candidates = self._data(tmp_path, cells=3)
        paths = cs.build_grids(
            cells, candidates, {}, str(tmp_path / "out"), rows_per_sheet=1
        )
        assert len(paths) == 3
        assert all(os.path.exists(path) for path in paths)

    def test_missing_thumbnail_still_renders(self, tmp_path):
        """缩略图缺失时画占位块，不能因此让整张核对图失败"""
        cells = [{"index": 0, "text": "一", "shots": []}]
        candidates = [[(_clip("1-0", "no/such.jpg"), 0.5)]]
        paths = cs.build_grids(cells, candidates, {}, str(tmp_path / "out"))
        assert os.path.exists(paths[0])

    def test_no_candidates_raises(self, tmp_path):
        with pytest.raises(ValueError):
            cs.build_grids([], [], {}, str(tmp_path / "out"))
