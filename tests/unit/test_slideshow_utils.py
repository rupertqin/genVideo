"""
slideshow_utils.py 模块的单元测试
"""
import pytest

from genvideo.utils.media_utils import MediaItem, MediaType
from genvideo.utils.slideshow_utils import MediaSegment, SlideshowController


def _images(*names):
    """按名字构造图片类型的 MediaItem 列表"""
    return [MediaItem(path=name, media_type=MediaType.IMAGE, name=name) for name in names]


class TestSlideshowController:
    """SlideshowController 类的测试"""

    def test_initialization(self):
        """测试初始化"""
        media_items = _images("img1.jpg", "img2.jpg", "img3.jpg")
        change_points = [0.0, 2.0, 4.0, 6.0]

        controller = SlideshowController(media_items, change_points)

        assert controller.media_items == media_items
        assert controller.change_points == change_points
        assert controller.n_items == 3
        assert controller.idx == 0
        assert controller.random_loop is True
        assert controller.last_media_item is None

    def test_next_method_basic(self):
        """测试基本的 next() 方法"""
        media_items = _images("img1.jpg", "img2.jpg")
        change_points = [0.0, 1.0, 3.0, 5.0]

        controller = SlideshowController(media_items, change_points, random_loop=False)

        # 第一次调用
        segment1 = controller.next()
        assert (segment1.media_item.name, segment1.start_time, segment1.end_time) == ("img1.jpg", 0.0, 1.0)
        assert segment1.segment_index == 0
        assert controller.idx == 1

        # 第二次调用
        segment2 = controller.next()
        assert (segment2.media_item.name, segment2.start_time, segment2.end_time) == ("img2.jpg", 1.0, 3.0)
        assert controller.idx == 2

        # 第三次调用（循环使用图片）
        segment3 = controller.next()
        assert (segment3.media_item.name, segment3.start_time, segment3.end_time) == ("img1.jpg", 3.0, 5.0)
        assert controller.idx == 3

        # 第四次调用（应该返回 None）
        assert controller.next() is None
        assert controller.idx == 3

    def test_next_method_single_image(self):
        """测试只有一张图片的情况"""
        media_items = _images("single.jpg")
        change_points = [0.0, 2.0, 4.0, 6.0]

        controller = SlideshowController(media_items, change_points)

        # 所有调用都应该返回同一张图片
        for i in range(3):
            segment = controller.next()
            assert segment.media_item.name == "single.jpg"
            assert segment.start_time == change_points[i]
            assert segment.end_time == change_points[i + 1]
            assert controller.idx == i + 1

        # 第四次调用返回 None
        assert controller.next() is None

    def test_next_method_image_cycle(self):
        """测试图片循环使用"""
        media_items = _images("img1.jpg", "img2.jpg", "img3.jpg")
        change_points = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]  # 6 个区间

        controller = SlideshowController(media_items, change_points, random_loop=False)

        expected = ["img1.jpg", "img2.jpg", "img3.jpg", "img1.jpg", "img2.jpg", "img3.jpg"]
        for expected_name in expected:
            segment = controller.next()
            assert segment.media_item.name == expected_name

    def test_random_loop_avoids_consecutive_duplicates(self):
        """素材少于切换点时随机循环，但不连续使用同一素材"""
        media_items = _images("img1.jpg", "img2.jpg")
        change_points = [float(i) for i in range(10)]  # 9 个区间

        controller = SlideshowController(media_items, change_points, random_loop=True)

        names = []
        while True:
            segment = controller.next()
            if segment is None:
                break
            names.append(segment.media_item.name)

        assert len(names) == 9
        for prev, cur in zip(names, names[1:]):
            assert prev != cur

    def test_reset_method(self):
        """测试 reset() 方法"""
        media_items = _images("img1.jpg", "img2.jpg")
        change_points = [0.0, 1.0, 3.0, 5.0]

        controller = SlideshowController(media_items, change_points)

        # 推进几次
        controller.next()
        controller.next()
        assert controller.idx == 2

        # 重置
        controller.reset()
        assert controller.idx == 0
        assert controller.last_media_item is None

        # 重置后重新从头返回
        segment = controller.next()
        assert segment.start_time == 0.0
        assert segment.media_item.name == "img1.jpg"

    def test_get_remaining_changes(self):
        """测试 get_remaining_changes() 方法"""
        media_items = _images("img1.jpg", "img2.jpg")
        change_points = [0.0, 1.0, 3.0, 5.0]  # 3 个切换

        controller = SlideshowController(media_items, change_points)

        # 初始状态
        assert controller.get_remaining_changes() == 3

        # 推进一次
        controller.next()
        assert controller.get_remaining_changes() == 2

        # 推进两次
        controller.next()
        assert controller.get_remaining_changes() == 1

        # 推进三次
        controller.next()
        assert controller.get_remaining_changes() == 0

    def test_get_total_changes(self):
        """测试 get_total_changes() 方法"""
        # 不同数量的切换点
        test_cases = [
            ([0.0, 1.0], 1),  # 2 个点，1 个切换
            ([0.0, 1.0, 3.0], 2),  # 3 个点，2 个切换
            ([0.0, 1.0, 3.0, 5.0, 7.0], 4),  # 5 个点，4 个切换
        ]

        for change_points, expected_total in test_cases:
            controller = SlideshowController(_images("img1.jpg"), change_points)
            assert controller.get_total_changes() == expected_total

    def test_edge_cases(self):
        """测试边界情况"""

        # 测试单个切换点
        controller = SlideshowController(_images("img1.jpg"), [0.0, 5.0])
        segment = controller.next()
        assert (segment.media_item.name, segment.start_time, segment.end_time) == ("img1.jpg", 0.0, 5.0)
        assert controller.next() is None

        # 测试空素材列表（只验证初始化行为）
        controller = SlideshowController([], [0.0, 1.0, 2.0])
        assert controller.n_items == 0
        assert controller.idx == 0

        # 测试单个时间点（没有切换）
        controller = SlideshowController(_images("img1.jpg"), [5.0])
        assert controller.get_total_changes() == 0
        assert controller.next() is None

    def test_time_tracking(self):
        """测试时间区间连续推进"""
        controller = SlideshowController(_images("img1.jpg"), [0.0, 1.0, 3.0, 5.0])

        time_cursor = 0.0
        while True:
            segment = controller.next()
            if segment is None:
                break
            # 片段起点接着上一片段终点
            assert segment.start_time == pytest.approx(time_cursor)
            assert segment.duration == pytest.approx(segment.end_time - segment.start_time)
            time_cursor = segment.end_time

        assert time_cursor == 5.0

    def test_consecutive_calls(self):
        """测试连续调用的行为"""
        media_items = _images("img1.jpg", "img2.jpg")
        change_points = [0.0, 2.0, 4.0]

        controller = SlideshowController(media_items, change_points, random_loop=False)

        # 连续调用直到耗尽
        results = []
        while True:
            segment = controller.next()
            if segment is None:
                break
            results.append(segment)

        assert len(results) == 2
        assert (results[0].media_item.name, results[0].start_time, results[0].end_time) == ("img1.jpg", 0.0, 2.0)
        assert (results[1].media_item.name, results[1].start_time, results[1].end_time) == ("img2.jpg", 2.0, 4.0)

        # 再次调用应该继续返回 None
        assert controller.next() is None

    def test_mixed_image_and_change_counts(self):
        """测试素材数量和切换点数量的不同组合"""

        # 素材比切换点多
        media_items = _images("img1.jpg", "img2.jpg", "img3.jpg")
        change_points = [0.0, 1.0, 2.0]  # 2 个切换
        controller = SlideshowController(media_items, change_points, random_loop=False)

        results = []
        while True:
            segment = controller.next()
            if segment is None:
                break
            results.append(segment)

        assert len(results) == 2
        assert results[0].media_item.name == "img1.jpg"
        assert results[1].media_item.name == "img2.jpg"  # 第三张图片不会被使用

        # 切换点比素材多
        media_items = _images("img1.jpg", "img2.jpg")
        change_points = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]  # 5 个切换
        controller = SlideshowController(media_items, change_points, random_loop=False)

        results = []
        while True:
            segment = controller.next()
            if segment is None:
                break
            results.append(segment)

        assert len(results) == 5
        expected_sequence = ["img1.jpg", "img2.jpg", "img1.jpg", "img2.jpg", "img1.jpg"]
        assert [segment.media_item.name for segment in results] == expected_sequence


class TestMediaSegment:
    """MediaSegment 数据类的测试"""

    def test_image_segment_properties(self):
        """图片片段：duration 与 is_image/is_video"""
        segment = MediaSegment(
            media_item=_images("img1.jpg")[0],
            start_time=1.0,
            end_time=3.5,
            segment_index=2,
        )

        assert segment.duration == pytest.approx(2.5)
        assert segment.is_image is True
        assert segment.is_video is False

    def test_video_segment_properties(self):
        """视频片段：is_video 为真、is_image 为假"""
        segment = MediaSegment(
            media_item=MediaItem(path="clip.mp4", media_type=MediaType.VIDEO, name="clip.mp4"),
            start_time=0.0,
            end_time=2.0,
            segment_index=0,
        )

        assert segment.is_video is True
        assert segment.is_image is False
