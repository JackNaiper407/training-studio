import { describe, expect, it } from "vitest";
import { lossSeries } from "@/components/LossChart";
import { duration } from "./format";
import { buildConfig, coerce, continueFromRun, currentValue, formFromRun, licenseAllowed, overrides, parseSubset, settingsFor, toggleExtra, type TrainForm } from "./settings";
import type { Plugin, RunView, Setting } from "./types";

const epochs: Setting = { k: "epochs", l: "Epochs", t: "number", d: 40, min: 1, max: 500, p: { fast: 15, balanced: 40, accurate: 80 } };
const imgsz: Setting = { k: "imgsz", l: "Image size", t: "select", o: [512, 640, 800], d: 640, tasks: ["detection"] };
const maxlen: Setting = { k: "maxlen", l: "Max length", t: "select", o: [128, 256], d: 256, tasks: ["text"] };
const fp16: Setting = { k: "fp16", l: "Mixed precision", t: "bool", d: true, adv: 1 };
const plugin: Plugin = { id: "hf", name: "HF", license: "Apache-2.0", tasks: ["detection", "text"], settings: [epochs, imgsz, maxlen, fp16], impl: "x:Y" };

describe("settings form", () => {
  it("shows only the settings for the task", () => {
    expect(settingsFor(plugin, "detection").map((s) => s.k)).toEqual(["epochs", "imgsz", "fp16"]);
    expect(settingsFor(plugin, "text").map((s) => s.k)).toEqual(["epochs", "maxlen", "fp16"]);
    expect(settingsFor(undefined, "detection")).toEqual([]);
  });

  it("uses the preset value until the user changes it", () => {
    expect(currentValue(epochs, "fast", {})).toBe(15);
    expect(currentValue(epochs, "accurate", {})).toBe(80);
    expect(currentValue(imgsz, "fast", {})).toBe(640); // no preset values: the default
    expect(currentValue(epochs, "fast", { epochs: 3 })).toBe(3);
  });

  it("puts only real changes into the config", () => {
    const fields = settingsFor(plugin, "detection");
    expect(overrides(fields, "fast", { epochs: 15, imgsz: 512, maxlen: 128 })).toEqual({ imgsz: 512 });
  });

  it("turns typed text into the setting's type", () => {
    expect(coerce(epochs, "12")).toBe(12);
    expect(coerce(imgsz, "800")).toBe(800);
    expect(coerce(fp16, false)).toBe(false);
    expect(coerce(epochs, "")).toBe(""); // left for the backend to report
  });

  it("reads subset as a count, a fraction or a percentage", () => {
    expect(parseSubset("")).toBeUndefined();
    expect(parseSubset(" 300 ")).toBe(300);
    expect(parseSubset("0.25")).toBe(0.25);
    expect(parseSubset("25%")).toBe(0.25);
    expect(parseSubset("lots")).toBe("lots");
  });

  it("builds a run config like the example files", () => {
    const form: TrainForm = {
      name: " quick ",
      project: "p1",
      task: "detection",
      dataset: "smoking",
      model: "rtdetr18",
      compute: "local",
      preset: "fast",
      values: { epochs: 10, imgsz: 640 },
      subset: "300",
    };
    expect(buildConfig(form, settingsFor(plugin, "detection"))).toEqual({
      name: "quick",
      project: "p1",
      task: "detection",
      model: "rtdetr18",
      dataset: "smoking",
      compute: "local",
      preset: "fast",
      settings: { epochs: 10 },
      subset: 300,
    });
  });

  it("adds the hard negatives as extra training images when ticked", () => {
    const form: TrainForm = {
      name: "", project: null, task: "detection", dataset: "smoking", model: "rtdetr18", compute: "local", preset: "fast",
      values: {}, subset: "",
      extraTrain: [{ path: "data/hard-negatives/smoking", license: "Own frames", lic: "grey" }],
    };
    expect(buildConfig(form, settingsFor(plugin, "detection")).extra_train).toEqual([
      { path: "data/hard-negatives/smoking", license: "Own frames", lic: "grey" },
    ]);
    expect(buildConfig({ ...form, extraTrain: [] }, settingsFor(plugin, "detection"))).not.toHaveProperty("extra_train");
  });

  it("trains only the chosen classes, and Duplicate keeps them", () => {
    const form: TrainForm = {
      name: "", project: null, task: "detection", dataset: "smoking", model: "rtdetr18", compute: "local", preset: "fast",
      values: {}, subset: "", classes: ["cigarette", "smoking"],
    };
    expect(buildConfig(form, settingsFor(plugin, "detection")).classes).toEqual(["cigarette", "smoking"]);
    expect(buildConfig({ ...form, classes: undefined }, settingsFor(plugin, "detection"))).not.toHaveProperty("classes");
    const run = { task: "detection", classes: ["smoking"], extra_train: [{ path: "data/hard-negatives/smoking", lic: "grey" }] } as unknown as RunView;
    expect(formFromRun(run, null)).toMatchObject({ classes: ["smoking"], extraTrain: [{ path: "data/hard-negatives/smoking", license: "Unknown", lic: "grey" }] });
  });

  it("mixes in extra datasets one by one, by path", () => {
    const hn = { path: "data/hard-negatives/smoking", license: "Own", lic: "grey" };
    const other = { path: "data/more-smoking", name: "More smoking", license: "CC BY 4.0", lic: "green" };
    let list = toggleExtra(undefined, hn, true);
    list = toggleExtra(list, other, true);
    expect(list.map((x) => x.path)).toEqual([hn.path, other.path]);
    expect(toggleExtra(list, hn, false)).toEqual([other]);         // unticking one keeps the other
    expect(toggleExtra(list, other, true)).toHaveLength(2);         // no duplicates
  });

  it("trains more from a run: its weights, data and classes, a shorter gentler training", () => {
    const run = { name: "full", path: "/home/runs/full-1", task: "detection", model: { id: "rtdetr18" }, dataset: { id: "smoking" }, compute: "kaggle",
                  preset: "balanced", settings: { batch: 4, epochs: 40 }, classes: ["smoking"], subset: null } as unknown as RunView;
    const fields = settingsFor(plugin, "detection");
    const form = continueFromRun(run, "p1", fields);
    expect(form).toMatchObject({ startFrom: "/home/runs/full-1", compute: "local", model: "rtdetr18", classes: ["smoking"], name: "full-more" });
    expect(form.values?.epochs).toBe(15);                          // shorter than the first training
    expect(form.values?.batch).toBe(4);                            // the rest stays as it was
    expect(buildConfig({ ...(form as TrainForm), task: "detection", dataset: "smoking", preset: "balanced", subset: "" }, fields).start_from).toBe("/home/runs/full-1");
  });

  it("copies an earlier run for Duplicate", () => {
    const run = { name: "quick", task: "detection", model: { id: "rtdetr18" }, dataset: { id: "smoking" }, compute: "local", preset: "fast", settings: { epochs: 10 }, subset: 300 } as unknown as RunView;
    expect(formFromRun(run, "p1")).toMatchObject({ name: "quick-copy", model: "rtdetr18", dataset: "smoking", preset: "fast", values: { epochs: 10 }, subset: "300" });
  });

  it("filters models by license", () => {
    expect(licenseAllowed({ lic: "yellow" }, "any")).toBe(true);
    expect(licenseAllowed({ lic: "grey" }, "commercial")).toBe(false);
    expect(licenseAllowed({ lic: "grey" }, "no-restrictive")).toBe(true);
    expect(licenseAllowed({ lic: "red" }, "no-restrictive")).toBe(false);
  });
});

describe("display helpers", () => {
  it("formats durations", () => {
    expect(duration(42)).toBe("42 s");
    expect(duration(75)).toBe("1 min 15 s");
    expect(duration(7318)).toBe("2 h 01 min");
    expect(duration(200000)).toBe("2 days 7 h");
    expect(duration(null)).toBe("–");
  });

  it("splits metric rows into training and validation loss", () => {
    const { train, val } = lossSeries([
      { step: 20, loss: 262 },
      { step: 75, eval_loss: 36.7 },
      { step: 80, loss: 30, learning_rate: 1e-5 },
    ]);
    expect(train).toEqual([
      [20, 262],
      [80, 30],
    ]);
    expect(val).toEqual([[75, 36.7]]);
  });
});
