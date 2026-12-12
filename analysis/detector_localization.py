import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.core.dataset import load_split
from src.recognizers import load_recognizer
from src.rps.detector import box_iou, find_face, resize

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def main():
    parser = argparse.ArgumentParser(description="Check where the RPS detector errors come from")
    parser.add_argument("--split", default="test", choices=["valid", "test"])
    args = parser.parse_args()

    detector = load_recognizer("rps", "classic", "detector")
    detector.save_steps = False

    rows = []
    for s in load_split("rps", args.split):
        image = s.load_image()
        h, w = image.shape[:2]
        pred = detector.predict(image)
        face = find_face(cv2.cvtColor(resize(image), cv2.COLOR_BGR2GRAY))
        iou = box_iou(np.array([pred.bbox]), s.bbox(w, h))[0]
        rows.append({
            "image": s.image_path.name,
            "iou": round(float(iou), 3),
            "hand_found": iou >= 0.5,
            "face_found": face is not None,
            "correct": pred.label == s.label,
        })
    df = pd.DataFrame(rows)

    def group(mask):
        return {"images": int(mask.sum()), "correct": int((mask & df.correct).sum())}

    summary = {
        "images": len(df),
        "hand_found": group(df.hand_found),
        "hand_missed": group(~df.hand_found),
        "face_found": group(df.face_found),
        "face_missed": {**group(~df.face_found), "hand_found": int((~df.face_found & df.hand_found).sum())},
    }

    out = RESULTS_DIR / f"rps_classic_detector_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "localization.csv", index=False)
    (out / "localization.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
