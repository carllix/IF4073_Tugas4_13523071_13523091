import argparse
import json
import time
from pathlib import Path

import cv2
import pandas as pd

from src.core.base import Prediction
from src.core.dataset import SPLITS, TASKS, data_yaml, load_classes, load_folder, load_split
from src.core.metrics import compute_metrics, plot_confusion_matrix
from src.recognizers import METHODS, MODELS_DIR, VARIANTS, load_recognizer

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def run(recognizer, samples) -> pd.DataFrame:
    recognizer.save_steps = False
    recognizer.predict(samples[0].load_image())  # warm-up

    rows = []
    for s in samples:
        image = s.load_image()
        start = time.perf_counter()
        try:
            pred = recognizer.predict(image)
        except Exception as e:
            print(f"{s.image_path.name}: {e}")
            pred = Prediction(time_ms=(time.perf_counter() - start) * 1000)

        rows.append({
            "image": s.image_path.name,
            "true": s.label,
            "pred": pred.label,
            "confidence": pred.confidence,
            "time_ms": pred.time_ms,
            "correct": pred.label == s.label,
        })
    return pd.DataFrame(rows)


def draw(image, s, pred, correct: bool):
    image = image.copy()
    t = max(2, round(max(image.shape[:2]) / 300))
    if s.box is not None:
        x1, y1, x2, y2 = s.bbox(image.shape[1], image.shape[0])
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), t)
    if pred.bbox is not None:
        x1, y1, x2, y2 = pred.bbox
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 200, 0) if correct else (0, 0, 255), t)

    conf = f" {pred.confidence:.2f}" if pred.confidence is not None else ""
    text = f"pred {pred.label or 'none'}{conf} | true {s.label}"
    scale = t * 0.4
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, t)
    cv2.rectangle(image, (0, 0), (w + 2 * t, h + 4 * t), (0, 0, 0), -1)
    cv2.putText(image, text, (t, h + 2 * t), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), t)
    return image


def save_samples(recognizer, samples, df, out_dir: Path, n: int):
    recognizer.save_steps = True
    by_name = {s.image_path.name: s for s in samples}
    for group, rows in (("correct", df[df["correct"]]), ("wrong", df[~df["correct"]])):
        folder = out_dir / "samples" / group
        folder.mkdir(parents=True, exist_ok=True)
        for name in rows.sample(min(n, len(rows)), random_state=0)["image"]:
            s = by_name[name]
            image = s.load_image()
            pred = recognizer.predict(image)
            stem = s.image_path.stem
            cv2.imwrite(str(folder / f"{stem}.jpg"), draw(image, s, pred, group == "correct"))
            for i, (step, img) in enumerate(pred.steps.items()):
                step = step.replace(" ", "_").replace("/", "-")
                cv2.imwrite(str(folder / f"{stem}_{i + 1}_{step}.jpg"), img)


def sweep(recognizer, samples, classes, confs, ious) -> pd.DataFrame:
    recognizer.save_steps = False
    y_true = [s.label for s in samples]
    rows = []
    for conf in confs:
        for iou in ious:
            recognizer.conf, recognizer.iou = conf, iou
            y_pred, boxes = [], 0
            for s in samples:
                y_pred.append(recognizer.predict(s.load_image()).label)
                boxes += recognizer.num_detections
            m = compute_metrics(y_true, y_pred, classes)
            rows.append({
                "conf": conf,
                "iou": iou,
                "accuracy": round(m["accuracy"], 4),
                "macro_f1": round(m["macro_f1"], 4),
                "failed": m["failed"],
                "boxes_per_image": round(boxes / len(samples), 2),
            })
            print(rows[-1])
    return pd.DataFrame(rows)


def yolo_map(model, task: str, split: str, out_dir: Path) -> dict:
    split = "val" if split == "valid" else split
    metrics = model.val(data=str(data_yaml(task)), split=split, project=str(out_dir), name="map", exist_ok=True, verbose=False)
    return {"map50": metrics.box.map50, "map50_95": metrics.box.map}


def main():
    parser = argparse.ArgumentParser(description="Evaluate a recognizer on one split")
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--variant", choices=sorted({v for vs in VARIANTS.values() for v in vs}), help="classical variant, rps only")
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--conf", type=float, nargs="+", help="YOLO confidence threshold(s)")
    parser.add_argument("--iou", type=float, nargs="+", help="YOLO NMS IoU threshold(s)")
    parser.add_argument("--weights", type=Path, help="YOLO weights, default models/yolo_<task>.pt")
    parser.add_argument("--folder", type=Path, help="self-collected images instead of a split, label from file name prefix")
    parser.add_argument("--samples", type=int, default=4, help="correct and wrong example images to save, 0 to skip")
    args = parser.parse_args()

    kwargs = {}
    if args.conf and len(args.conf) == 1:
        kwargs["conf"] = args.conf[0]
    if args.iou and len(args.iou) == 1:
        kwargs["iou"] = args.iou[0]
    if args.weights:
        kwargs["weights"] = args.weights
    recognizer = load_recognizer(args.task, args.method, args.variant, **kwargs)
    classes = load_classes(args.task)
    samples = load_folder(args.task, args.folder) if args.folder else load_split(args.task, args.split)
    source = args.folder.name if args.folder else args.split

    name = f"{args.task}_{args.method}_{args.variant}" if args.variant else f"{args.task}_{args.method}"
    out_dir = RESULTS_DIR / f"{name}_{source}"
    if args.weights:
        # runs/<name>/weights/best.pt -> <name>
        tag = args.weights.parent.parent.name if args.weights.parent.name == "weights" else args.weights.stem
        out_dir = out_dir.with_name(f"{out_dir.name}_{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.method == "yolo" and (len(args.conf or []) > 1 or len(args.iou or []) > 1):
        df = sweep(recognizer, samples, classes, args.conf or [recognizer.conf], args.iou or [recognizer.iou])
        df.to_csv(out_dir / "sweep.csv", index=False)
        print(df.sort_values(["macro_f1", "boxes_per_image"], ascending=[False, True]).to_string(index=False))
        return

    df = run(recognizer, samples)
    m = compute_metrics(df["true"].tolist(), df["pred"].tolist(), classes)
    if args.folder:
        # rock_dark_1.jpg -> dark
        df["condition"] = [(Path(n).stem.split("_") + [""])[1] for n in df["image"]]
    df.to_csv(out_dir / "predictions.csv", index=False)
    title = f"{args.task} {args.method} ({source}, acc {m['accuracy']:.3f})"
    plot_confusion_matrix(m["confusion_matrix"], classes, title, out_dir / "confusion_matrix.png")

    summary = {
        "task": args.task,
        "method": args.method,
        "variant": args.variant,
        "split": source,
        "images": len(df),
        "accuracy": round(m["accuracy"], 4),
        "macro_f1": round(m["macro_f1"], 4),
        "failed": m["failed"],
        "mean_time_ms": round(df["time_ms"].mean(), 2),
    }
    if args.method == "yolo":
        summary["conf"] = recognizer.conf
        summary["iou"] = recognizer.iou
        weights = args.weights or MODELS_DIR / f"yolo_{args.task}.pt"
        summary["weights"] = str(Path(weights).resolve().relative_to(RESULTS_DIR.parent))
        if not args.folder:
            summary.update({k: round(v, 4) for k, v in yolo_map(recognizer.model, args.task, args.split, out_dir).items()})
    if args.folder:
        summary["by_condition"] = {
            c: {"images": len(g), "correct": int(g["correct"].sum())} for c, g in df.groupby("condition")
        }
    if args.samples:
        save_samples(recognizer, samples, df, out_dir, args.samples)

    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    for k, v in summary.items():
        print(f"{k:>14}: {v}")


if __name__ == "__main__":
    main()
