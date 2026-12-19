"""`studio predict` and `studio export` (Step 3): images, video segments, ONNX bundles, license check."""

import json
import shutil

import cv2
import numpy as np
import pytest

from studio.cli import main
from studio.inference.base import Detection, Detector
from studio.inference.media import predict_video
from studio.inference.models import (LicenseConfirmationNeeded, ModelNotFound, export_model, load_model, locate,
                                     predict)
from studio.inference.onnx_detector import OnnxDetector, postprocess
from studio.runner.train import train
from test_train import config


def write_video(path, seconds=8, fps=10, red=(2.0, 5.0), size=(96, 72)):
    """Grey frames, red between `red` seconds."""
    w, h = size
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(int(seconds * fps)):
        t = i / fps
        frame = np.full((h, w, 3), 128, np.uint8)
        if red[0] <= t < red[1]:
            frame[:] = (0, 0, 230)  # BGR red
        out.write(frame)
    out.release()
    return path


class RedDetector(Detector):
    """Finds a "smoking" box on red frames and a "person" box on every frame."""

    labels = ["person", "smoking"]
    source = "test"

    def detect(self, images, threshold=0.5):
        out = []
        for img in images:
            h, w = img.shape[:2]
            dets = [Detection("person", 0.9, (1, 1, w / 2, h / 2))]
            if img[..., 0].mean() > 180 and img[..., 2].mean() < 80:   # RGB: lots of red, little blue
                dets.insert(0, Detection("smoking", 0.95, (w / 4, h / 4, w * 3 / 4, h * 3 / 4)))
            out.append([d for d in dets if d.score > threshold])
        return out


def test_video_segments_and_files(tmp_path):
    video = write_video(tmp_path / "clip.mp4")
    out = tmp_path / "out"
    r = predict_video(RedDetector(), video, out, checks_per_second=5, window=5, min_hits=3,
                      alert={"smoking"}, progress=False)
    assert r["video"]["frames"] == 80 and r["video"]["fps"] == pytest.approx(10)
    assert r["settings"]["check_every_frames"] == 2 and r["settings"]["frames_checked"] == 40
    assert [(s["start"], s["end"]) for s in r["alerts"]] == [(2.0, 5.0)]
    assert r["alerts"][0]["start_time"] == "00:02.00"
    assert [(s["start"], s["end"]) for s in r["per_class"]["person"]] == [(0.0, 8.0)]   # not an alert class

    assert json.loads((out / "clip-segments.json").read_text(encoding="utf-8"))["alerts"] == r["alerts"]
    checked = (out / "clip-detections.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(checked) == 40 and json.loads(checked[0])["frame"] == 0
    cap = cv2.VideoCapture(str(out / "clip-annotated.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 80
    cap.release()


def test_onnx_postprocess():
    labels = ["a", "b"]
    logits = np.full((1, 3, 2), -10.0, np.float32)
    logits[0, 1, 1] = 3.0           # query 1 is class b, sure
    logits[0, 2, 0] = 0.1           # query 2 is class a, barely above 0.5
    boxes = np.array([[[0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.5, 0.5], [0.25, 0.25, 0.1, 0.1]]], np.float32)
    (dets,) = postprocess(logits, boxes, [(100, 200)], labels, threshold=0.5, top_k=300)
    assert [d.label for d in dets] == ["b", "a"]
    assert dets[0].box == pytest.approx((50.0, 25.0, 150.0, 75.0))
    assert postprocess(logits, boxes, [(100, 200)], labels, threshold=0.9, top_k=300)[0][0].label == "b"


# --------------------------------------------------------------------------- with a real (tiny) trained run
@pytest.fixture(scope="module")
def tiny_run(tiny_detector, tmp_path_factory):
    from conftest import make_coco_dataset

    root = tmp_path_factory.mktemp("inference")
    data = make_coco_dataset(root / "data")
    cfg = config(tiny_detector, data, root / "runs", settings={"epochs": 1, "batch": 3, "imgsz": 512})
    result = train(cfg, log=lambda _: None, progress=False)
    assert result.status == "finished", result.error
    return result.run_dir, data


def test_predict_images_with_a_run(tiny_run, tmp_path):
    run_dir, data = tiny_run
    model = load_model(run_dir, "cpu")
    assert model.kind == "run" and model.predictor.labels == ["cigarette", "smoking"]
    what, out, summary = predict(model, data / "test", tmp_path / "p", threshold=0.0)
    assert what == "images" and len(summary["images"]) == 3
    assert all((out / i["annotated"]).exists() for i in summary["images"])
    assert (out / "detections.json").exists()
    assert all(d["score"] > 0 for i in summary["images"] for d in i["detections"])


def test_export_onnx_and_predict_with_the_bundle(tiny_run, tmp_path):
    run_dir, data = tiny_run
    bundle, meta = export_model(run_dir, "onnx", tmp_path / "onnx", log=lambda _: None)
    assert {p.name for p in bundle.iterdir()} == {"model.onnx", "studio-onnx.json", "LICENSE-NOTE.txt", "README.txt"}
    assert meta["labels"] == ["cigarette", "smoking"] and meta["image_size"] == [512, 512]
    assert meta["max_difference_vs_pytorch"] < 1e-3 and meta["license_class"] == "green"
    assert locate(bundle) == ("onnx", bundle)

    # The bundle finds the same things as the PyTorch model (scores differ only by image-resize rounding).
    from PIL import Image

    imgs = [np.asarray(Image.open(p).convert("RGB")) for p in sorted((data / "test").glob("*.jpg"))]
    torch_dets = load_model(run_dir, "cpu").predictor.detect(imgs, threshold=0.0)
    onnx_dets = OnnxDetector(bundle).detect(imgs, threshold=0.0)
    for a, b in zip(torch_dets, onnx_dets):
        assert len(a) == len(b) == meta["top_k"] == 20      # the tiny test model has 20 queries
        assert max(d.score for d in a) == pytest.approx(max(d.score for d in b), abs=0.02)

    video = write_video(tmp_path / "clip.mp4", seconds=2)
    assert main(["predict", str(bundle), "-i", str(video), "-o", str(tmp_path / "pv")]) == 0
    assert (tmp_path / "pv" / "clip-segments.json").exists() and (tmp_path / "pv" / "clip-annotated.mp4").exists()

    # Exporting again replaces the old bundle; a folder that isn't a bundle is never overwritten.
    export_model(run_dir, "onnx", bundle, log=lambda _: None)
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "notes.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError):
        export_model(run_dir, "onnx", tmp_path / "mine", log=lambda _: None)
    assert (tmp_path / "mine" / "notes.txt").exists()


def test_export_of_a_non_green_model_needs_confirmation(tiny_run, tmp_path, capsys):
    run_dir, _ = tiny_run
    copy = tmp_path / "yellow-run"
    shutil.copytree(run_dir, copy, ignore=shutil.ignore_patterns("export", "predictions"))
    info = json.loads((copy / "run.json").read_text(encoding="utf-8"))
    info["license_class"] = "yellow"
    (copy / "run.json").write_text(json.dumps(info), encoding="utf-8")

    with pytest.raises(LicenseConfirmationNeeded, match="yellow"):
        export_model(copy, "onnx", log=lambda _: None)
    assert main(["export", str(copy)]) == 2
    assert "--accept-license" in capsys.readouterr().err
    assert not (copy / "export").exists()

    assert main(["export", str(copy), "--accept-license"]) == 0
    meta = json.loads((copy / "export" / "onnx" / "studio-onnx.json").read_text(encoding="utf-8"))
    assert meta["license_class"] == "yellow" and meta["license_confirmed"] is True


def test_predict_cli_on_a_video_with_a_run(tiny_run, tmp_path, capsys):
    run_dir, _ = tiny_run
    video = write_video(tmp_path / "cam.mp4", seconds=2)
    assert main(["predict", str(run_dir), "-i", str(video), "--alert", "smoking", "--conf", "0.9"]) == 0
    out = capsys.readouterr().out
    assert "Alerts (smoking): 0 segment(s)" in out
    (pred,) = (run_dir / "predictions").glob("cam-*")       # default: inside the run folder
    seg = json.loads((pred / "cam-segments.json").read_text(encoding="utf-8"))
    assert seg["alert_classes"] == ["smoking"] and seg["video"]["frames"] == 20


def test_helpful_errors(tiny_run, tmp_path):
    run_dir, data = tiny_run
    with pytest.raises(ModelNotFound, match="not found"):
        locate(tmp_path / "nope")
    with pytest.raises(ModelNotFound, match="not a run folder"):
        locate(tmp_path)
    model = load_model(run_dir, "cpu")
    with pytest.raises(ValueError, match="alert classes"):
        predict(model, data / "test", tmp_path / "x", alert_classes=["vaping"])
    (tmp_path / "notes.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported file type"):
        predict(model, tmp_path / "notes.txt", tmp_path / "x")
    assert main(["predict", str(tmp_path / "nope"), "-i", "x.mp4"]) == 1
