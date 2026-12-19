"""Step 5b backend: dataset samples and images, mistake analysis, Try it uploads, export info and downloads.
Uses the fake compute adapter from test_backend, so no training happens here."""

import io
import json
import zipfile
from pathlib import Path

import numpy as np

from studio.eval.analysis import analyze, match_image
from studio.inference.base import Detection, Detector
from tests.test_backend import api, fake, run_config, write_run  # noqa: F401  (api is a fixture)


# --------------------------------------------------------------------------- analysis
def test_match_prefers_same_class_then_marks_wrong_class():
    gt = [("cigarette", [0, 0, 10, 10]), ("smoking", [50, 50, 70, 70]), ("smoking", [100, 100, 120, 120])]
    preds = [("smoking", 0.9, [0, 0, 10, 10]),          # right place, wrong class
             ("smoking", 0.8, [51, 51, 70, 70]),        # ok
             ("cigarette", 0.7, [200, 200, 210, 210])]  # nothing there: false alarm
    pred_of_gt, gt_of_pred = match_image(gt, preds)
    assert pred_of_gt == [0, 1, None] and gt_of_pred == [0, 1, None]

    # A same-class prediction wins over a better-overlapping one of another class.
    pred_of_gt, _ = match_image([("smoking", [0, 0, 10, 10])],
                                [("cigarette", 0.9, [0, 0, 10, 10]), ("smoking", 0.6, [1, 1, 10, 10])])
    assert pred_of_gt == [1]


class ScriptedDetector(Detector):
    """Finds the truth in the first image, calls everything 'smoking' in the second, sees nothing after."""

    def __init__(self, truth):
        self.labels = ["cigarette", "smoking"]
        self.source = "scripted"
        self.truth, self.calls = truth, 0

    def detect(self, images, threshold=0.5):
        out = []
        for _ in images:
            i, self.calls = self.calls, self.calls + 1
            if i == 0:
                out.append([Detection(lbl, 0.9, tuple(box)) for lbl, box in self.truth[0]]
                           + [Detection("cigarette", 0.8, (0.0, 0.0, 3.0, 3.0))])   # + one false alarm
            elif i == 1:
                out.append([Detection("smoking", 0.9, tuple(box)) for _, box in self.truth[1]])
            else:
                out.append([])
        return out


def _truth(data_root, split="test"):
    from studio.data.coco import load_split

    s = load_split(data_root, split)
    names = {c["id"]: c["name"] for c in s.categories}
    return [[(names[a["category_id"]], [a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2],
                                        a["bbox"][1] + a["bbox"][3]]) for a in s.annotations.get(img["id"], [])]
            for img in s.images]


def test_analyze_builds_confusion_matrix_and_worst_first_gallery(coco_dataset):
    truth = _truth(coco_dataset)
    result = analyze(ScriptedDetector(truth), coco_dataset, "test", log=lambda _: None)
    assert result["labels"] == ["cigarette", "smoking"]            # Roboflow's empty parent category is left out
    m = result["matrix"]
    assert m["rows"] == ["cigarette", "smoking", "background"] and m["cols"] == ["cigarette", "smoking", "missed"]
    counts = np.array(m["counts"])
    n_boxes = sum(len(t) for t in truth)
    assert counts[:2].sum() == n_boxes                               # every true box is counted once
    assert counts[2].tolist() == [1, 0, 0]                           # the one false alarm
    second = [lbl for lbl, _ in truth[1]]
    assert counts[0, 1] == second.count("cigarette")                 # cigarettes called smoking
    t = result["totals"]
    assert t["images"] == 3 and t["false_alarm"] == 1 and t["boxes"] == n_boxes
    assert t["missed"] == sum(len(x) for x in truth[2:]) and t["wrong_class"] == second.count("cigarette")
    mistakes = [img["mistakes"] for img in result["images"]]
    assert mistakes == sorted(mistakes, reverse=True)                # worst first
    first = next(img for img in result["images"] if img["file"] == "img_000.jpg")
    assert [p["outcome"] for p in first["predicted"]].count("false_alarm") == 1
    assert all(g["outcome"] == "ok" for g in first["truth"])


# --------------------------------------------------------------------------- Data screen
def _dataset_in_home(api, coco_dataset):
    import shutil

    home = api.backend.home
    shutil.copytree(coco_dataset, home / "data" / "smoking")
    return home / "data" / "smoking"


def test_dataset_samples_images_and_folder_check(api, coco_dataset):
    _dataset_in_home(api, coco_dataset)
    s = api.get("/api/datasets/smoking/samples", params={"split": "train", "limit": 2}).json()
    assert s["total"] == 6 and len(s["images"]) == 2 and s["classes"] == ["cigarette", "smoking"]
    box = s["images"][0]["boxes"][0]
    assert set(box) == {"label", "box"} and box["box"][2] > box["box"][0]
    only = api.get("/api/datasets/smoking/samples", params={"label": "cigarette"}).json()
    assert all(any(b["label"] == "cigarette" for b in i["boxes"]) for i in only["images"])

    r = api.get("/api/datasets/smoking/image", params={"split": "train", "file": "img_000.jpg"})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    for bad in ("../test/img_000.jpg", "../../../registry/tasks.json", "nope.jpg"):
        assert api.get("/api/datasets/smoking/image", params={"split": "train", "file": bad}).status_code == 404
    assert api.get("/api/datasets/smoking/image", params={"split": "x", "file": "a.jpg"}).status_code == 422
    assert api.get("/api/datasets/cctv/samples").status_code == 422          # sample entry without files

    ok = api.post("/api/data/check", json={"path": "data/smoking"}).json()
    assert ok["splits"]["train"]["images"] == 6 and set(ok["classes"]) == {"cigarette", "smoking"}
    bad = api.post("/api/data/check", json={"path": "data/missing"})
    assert bad.status_code == 422 and "not found" in bad.json()["detail"]["message"]


# --------------------------------------------------------------------------- Evaluate screen
def _finished_run(api, coco_dataset, name="r1", **info):
    _dataset_in_home(api, coco_dataset)
    folder = write_run(api.backend.home / "runs" / name, **info)
    (folder / "model").mkdir()
    return folder


def test_analysis_job_and_run_images(api, coco_dataset):
    folder = _finished_run(api, coco_dataset)
    r = api.get("/api/runs/r1/analysis")
    assert r.status_code == 404 and r.json()["detail"]["job"] is None

    job = api.post("/api/runs/r1/analysis").json()
    assert job["kind"] == "analyze" and job["status"] == "queued"
    assert api.post("/api/runs/r1/analysis").json()["id"] == job["id"]       # one at a time
    api.backend.worker.tick()
    started = fake().started[-1]
    assert started.command == ["evaluate", str(folder), "--split", "test", "--conf", "0.5"]

    (folder / "analysis.json").write_text(json.dumps({"labels": ["a"], "images": []}), encoding="utf-8")
    assert api.get("/api/runs/r1/analysis").json()["labels"] == ["a"]
    assert api.get("/api/runs/r1/image", params={"split": "test", "file": "img_001.jpg"}).status_code == 200
    assert api.get("/api/runs/r1/image", params={"split": "test", "file": "../train/img_001.jpg"}).status_code == 404

    write_run(api.backend.home / "runs" / "r2", status="running")
    assert api.post("/api/runs/r2/analysis").status_code == 409              # not finished


def test_finished_training_queues_its_mistake_analysis(api, tiny_detector, coco_dataset):
    rid = api.post("/api/runs", json={"config": run_config(tiny_detector, coco_dataset)}).json()["id"]
    api.backend.worker.tick()
    train = fake().started[-1]
    folder = Path(api.get(f"/api/runs/{rid}").json()["folder"])
    write_run(folder, status="finished")
    fake().codes[train.id] = 0
    api.backend.worker.tick()
    kinds = [(j["kind"], j["status"]) for j in api.get(f"/api/runs/{rid}").json()["jobs"]]
    assert ("train", "finished") in kinds and ("analyze", "running") in kinds


# --------------------------------------------------------------------------- Try it screen
def test_predict_upload_runs_next_to_a_training(api, tiny_detector, coco_dataset):
    folder = _finished_run(api, coco_dataset)
    # A long training is busy on this machine...
    api.post("/api/runs", json={"config": run_config(tiny_detector, coco_dataset)})
    api.backend.worker.tick()
    assert fake().started[-1].kind == "train"

    png = io.BytesIO()
    from PIL import Image

    Image.new("RGB", (8, 8)).save(png, "PNG")
    r = api.post("/api/runs/r1/predict", files={"file": ("my photo!.png", png.getvalue(), "image/png")},
                 data={"conf": "0.4"})
    assert r.status_code == 202, r.text
    job = r.json()
    assert job["kind"] == "predict" and job["input"]["media"] == "image" and job["input"]["name"] == "my photo!.png"
    out = Path(job["args"]["out"])
    assert out.parent == folder / "predictions" and (out / "input" / "my-photo.png").is_file()

    api.backend.worker.tick()                                               # ...the prediction doesn't wait for it
    started = fake().started[-1]
    assert started.kind == "predict"
    assert started.command[:4] == ["predict", str(folder), "--input", str(out / "input" / "my-photo.png")]
    assert "--no-progress" in started.command and started.command[started.command.index("--conf") + 1] == "0.4"

    # The worker reports the result once the process wrote it.
    (out / "detections.json").write_text(json.dumps({"images": [{"file": str(out / "input" / "my-photo.png"),
                                                                 "annotated": "my-photo.png", "detections": []}]}),
                                         encoding="utf-8")
    (out / "my-photo.png").write_bytes(png.getvalue())
    fake().codes[started.id] = 0
    api.backend.worker.tick()
    done = api.get(f"/api/jobs/{job['id']}").json()
    assert done["status"] == "finished" and done["result"]["what"] == "images"
    assert done["result"]["summary"]["images"][0]["file"] == "my-photo.png"   # no folders from this machine
    assert api.get(f"/api/jobs/{job['id']}/files/my-photo.png").status_code == 200
    assert api.get(f"/api/jobs/{job['id']}/files/input/my-photo.png").status_code == 200
    assert api.get(f"/api/jobs/{job['id']}/files/..%2F..%2Frun.json").status_code == 404
    assert [p["id"] for p in api.get("/api/runs/r1/predictions").json()] == [job["id"]]


def test_long_upload_names_are_shortened(api, coco_dataset):
    """Windows refuses paths over 260 characters; Roboflow file names alone can be 60+."""
    _finished_run(api, coco_dataset)
    long = "notsmoking_0084_jpg.rf.e7b0fa194eaa72880d1d6d728711ae66.jpg"
    job = api.post("/api/runs/r1/predict", files={"file": (long, b"x", "image/jpeg")}).json()
    assert job["input"]["name"] == long and job["input"]["file"] == "input/notsmoking_0084_jpg.rf.e.jpg"
    assert Path(job["args"]["out"]).name.startswith("notsmoking_0084_jpg.rf.e-")


def test_predict_rejects_wrong_files_and_unfinished_runs(api, coco_dataset):
    _finished_run(api, coco_dataset)
    r = api.post("/api/runs/r1/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 422 and "isn't a supported image or video" in r.json()["detail"]["message"]
    write_run(api.backend.home / "runs" / "r2", status="stopped")
    assert api.post("/api/runs/r2/predict", files={"file": ("a.jpg", b"x", "image/jpeg")}).status_code == 409


def test_video_predictions_report_segments(api, coco_dataset):
    _finished_run(api, coco_dataset)
    job = api.post("/api/runs/r1/predict", files={"file": ("cam.mp4", b"not really a video", "video/mp4")}).json()
    assert job["input"]["media"] == "video"
    api.backend.worker.tick()
    out = Path(job["args"]["out"])
    (out / "cam-segments.json").write_text(json.dumps({"input": str(out / "input" / "cam.mp4"),
                                                       "alerts": [{"start": 1.0, "end": 2.0}]}), encoding="utf-8")
    fake().codes[fake().started[-1].id] = 0
    api.backend.worker.tick()
    done = api.get(f"/api/jobs/{job['id']}").json()
    assert done["result"]["what"] == "video" and done["result"]["summary"]["input"] == "cam.mp4"


# --------------------------------------------------------------------------- Export screen
def test_export_info_and_zip_download(api, coco_dataset):
    folder = _finished_run(api, coco_dataset, license_class="yellow")
    (folder / "LICENSE-NOTE.txt").write_text("AGPL model", encoding="utf-8")
    info = api.get("/api/runs/r1/export").json()
    assert info["formats"] == ["onnx"] and info["needs_confirmation"] and info["license_note"] == "AGPL model"
    assert info["cli"]["onnx"] == "studio export runs/r1 --format onnx --accept-license"
    assert api.get("/api/runs/r1/exports/onnx/download").status_code == 404   # not exported yet

    bundle = folder / "export" / "onnx"
    bundle.mkdir(parents=True)
    (bundle / "studio-onnx.json").write_text("{}", encoding="utf-8")
    (bundle / "model.onnx").write_bytes(b"onnx")
    r = api.get("/api/runs/r1/exports/onnx/download")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    names = zipfile.ZipFile(io.BytesIO(r.content)).namelist()
    assert sorted(names) == ["r1-onnx/model.onnx", "r1-onnx/studio-onnx.json"]
    assert api.get("/api/runs/r1/exports/..%2F/download").status_code == 404


def test_compute_entries_keep_adapter_settings(api):
    entry = {"id": "gpu-box", "name": "GPU box", "adapter": "ssh", "gpu": "RTX 3090 24GB", "vram": 24,
             "speed": 0.7, "cost": 0, "config": {"host": "gpu-box.local"}}
    r = api.post("/api/registry/compute", json=entry)
    assert r.status_code == 201, r.text
    c = {x["id"]: x for x in api.get("/api/compute").json()}["gpu-box"]
    assert c["config"] == {"host": "gpu-box.local"} and c["state"] == "unavailable"


# --------------------------------------------------------------------------- classification runs (Step 6)
def test_classification_run_takes_images_only_and_reports_classes(api, folder_dataset):
    folder = write_run(api.backend.home / "runs" / "c1", task="classification",
                       model={"id": "vit", "ref": "google/vit-base-patch16-224", "plugin": "hf"},
                       dataset={"path": str(folder_dataset), "format": "Folder per class"})
    (folder / "model").mkdir()
    assert api.get("/api/runs/c1").json()["try_media"] == ["image"]

    r = api.post("/api/runs/c1/predict", files={"file": ("cam.mp4", b"x", "video/mp4")})
    assert r.status_code == 422 and "image for this classification model" in r.json()["detail"]["message"]

    job = api.post("/api/runs/c1/predict", files={"file": ("a.jpg", b"x", "image/jpeg")}).json()
    api.backend.worker.tick()
    out = Path(job["args"]["out"])
    (out / "classifications.json").write_text(json.dumps({"images": [
        {"file": str(out / "input" / "a.jpg"), "label": "red", "score": 0.9, "top": [{"label": "red", "score": 0.9}]}
    ]}), encoding="utf-8")
    fake().codes[fake().started[-1].id] = 0
    api.backend.worker.tick()
    done = api.get(f"/api/jobs/{job['id']}").json()
    assert done["result"]["what"] == "classes" and done["result"]["summary"]["images"][0]["file"] == "a.jpg"
