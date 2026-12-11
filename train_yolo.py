import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

from src.core.dataset import TASKS, data_yaml
from src.recognizers import MODELS_DIR

RUNS_DIR = Path(__file__).resolve().parent / "runs"
# mirrored rank/suit glyphs never appear on a real card
AUGMENT = {"rps": {}, "cards": {"fliplr": 0.0}}


def default_device() -> str:
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained YOLO model on one task")
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--model", default="yolo11n.pt", help="general pretrained weights (COCO)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--name", help="run folder in runs/, default <task>_<model>")
    parser.add_argument("--save", action="store_true", help="copy best.pt to models/yolo_<task>.pt")
    args = parser.parse_args()
    name = args.name or f"{args.task}_{Path(args.model).stem}"

    model = YOLO(args.model)
    model.train(
        data=str(data_yaml(args.task)),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=args.device,
        project=str(RUNS_DIR),
        name=name,
        exist_ok=True,
        seed=0,
        **AUGMENT[args.task],
    )

    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if args.save:
        out = MODELS_DIR / f"yolo_{args.task}.pt"
        shutil.copy(best, out)
        print(f"saved {out}")
    else:
        print(f"best weights: {best}")


if __name__ == "__main__":
    main()
