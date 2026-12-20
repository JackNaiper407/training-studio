"""Time segments from per-frame hits (studio/inference/smoothing.py)."""

import pytest

from studio.inference.smoothing import EventTracker, timecode


def feed(hits: str, window=10, min_hits=5, interval=1.0):
    """hits: one character per checked frame, 'x' = hit, '.' = nothing; frame i is at time i * interval."""
    tr = EventTracker(window, min_hits, interval)
    active = [tr.update(i * interval, c == "x", 0.5 + 0.01 * i if c == "x" else 0.0) for i, c in enumerate(hits)]
    return tr.finish(len(hits) * interval), active


def test_single_hits_are_not_events():
    segs, active = feed("x...x...x...x.....")
    assert segs == [] and not any(active)


def test_event_starts_at_its_first_hit_and_ends_after_its_last():
    segs, active = feed("....xxxxxxxx..............")
    assert len(segs) == 1
    s = segs[0]
    assert (s.start, s.end, s.hits) == (4.0, 12.0, 8)      # last hit at 11 covers 11..12
    assert active.index(True) == 8                          # it becomes certain at the 5th hit ...
    assert s.peak_score == pytest.approx(0.61)              # ... but the segment is not delayed


def test_flicker_within_an_event_is_tolerated():
    segs, _ = feed("..xxxx.xx.xxx.xx......")
    assert len(segs) == 1 and segs[0].start == 2.0 and segs[0].end == 16.0


def test_separate_events_stay_separate():
    segs, _ = feed("xxxxxx" + "." * 25 + "xxxxxx" + "." * 12)
    assert [(s.start, s.end) for s in segs] == [(0.0, 6.0), (31.0, 37.0)]


def test_events_with_a_short_gap_are_merged():
    # The first event closes when hits drop below 5 of the last 10; the second starts 9 checks after the first's
    # end, less than one window, so it's one event.
    segs, _ = feed("xxxxx" + "." * 9 + "xxxxx" + "." * 12)
    assert [(s.start, s.end) for s in segs] == [(0.0, 19.0)]


def test_an_event_running_at_the_end_is_closed_at_the_end():
    segs, active = feed("......xxxxxxxx")
    assert active[-1] and [(s.start, s.end) for s in segs] == [(6.0, 14.0)]


def test_events_record_which_classes_they_saw():
    tr = EventTracker(window=10, min_hits=5, interval=1.0)
    frames = [{"smoking": 0.9}, {"smoking": 0.8, "cigarette": 0.7}, {"cigarette": 0.95}, {"smoking": 0.6},
              {"smoking": 0.7}, {"smoking": 0.5}]
    for i, labels in enumerate(frames):
        tr.update(float(i), True, max(labels.values()), labels)
    (seg,) = tr.finish(10.0)
    assert seg.hits == 6
    assert seg.to_json()["classes"] == [{"label": "smoking", "hits": 5, "peak_score": 0.9},
                                        {"label": "cigarette", "hits": 2, "peak_score": 0.95}]


def test_events_fed_without_labels_have_no_classes_key():
    segs, _ = feed("xxxxxx....")
    assert "classes" not in segs[0].to_json()


def test_settings_are_checked():
    with pytest.raises(ValueError, match="min_hits"):
        EventTracker(window=3, min_hits=5)


@pytest.mark.parametrize("seconds,text", [(0, "00:00.00"), (12.5, "00:12.50"), (75.25, "01:15.25"),
                                          (3725, "1:02:05.00")])
def test_timecode(seconds, text):
    assert timecode(seconds) == text
