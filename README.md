<div align="center">
    <h1>ParaLens</h1>
    <p><em>A Python object recognition app for rock-paper-scissors gestures and playing cards, using classical methods and YOLO</em></p>
    <p>
        <img src="https://img.shields.io/badge/Python-3.12-3776AB" alt="Python 3.12"/>
        <img src="https://img.shields.io/badge/uv-package%20manager-DE5FE9" alt="uv"/>
        <img src="https://img.shields.io/badge/OpenCV-5.1-5C3EE8" alt="OpenCV 5.1"/>
        <img src="https://img.shields.io/badge/Ultralytics-YOLO-111F68" alt="Ultralytics YOLO"/>
        <img src="https://img.shields.io/badge/PySide6-GUI-41CD52" alt="PySide6"/>
    </p>
    <img src="assets/gui.png" width="1000" alt="ParaLens app"/>
</div>

---

## Description

ParaLens recognizes two kinds of objects in one Python GUI:

1. **Rock-paper-scissors**: classifies a hand gesture into `rock`, `paper` or `scissors`.
2. **Playing cards**: recognizes the full identity of a card out of 52 classes (13 ranks × 4 suits, no Joker), for example `AH` for the ace of hearts and `KS` for the king of spades.

Each problem is solved with two approaches so they can be compared on the same test set:

- **Classical**: hand-crafted image processing and features (HOG, contours, perspective correction, colour) with classical classifiers (SVM). No deep learning.
- **Deep learning**: a general-purpose pretrained YOLO model fine-tuned on the train split of each dataset.

The GUI takes an input image, lets you pick the problem and the method, and shows the intermediate results, the predicted label and the processing time.

---

## Features

**Rock-paper-scissors**

| Method | Pipeline |
| --- | --- |
| Classical, global HOG | Grayscale, resize to 160×96, HOG over the whole image, SVM (RBF kernel) |
| Classical, HOG detector | Viola-Jones face detection, sliding-window HOG + linear SVM to propose hand windows, face-based size and position filter, RBF SVM to rescore them, label of the best window |
| YOLO | YOLO11n (COCO pretrained) fine-tuned on the train split, highest-confidence box is the prediction |

**Playing cards**

| Method | Pipeline |
| --- | --- |
| Classical | HSV mask of the white, flat card face, morphology, largest card-shaped contour, perspective warp to 200×300, HOG + ink colour of both rank/suit corners and a coarse HOG of the whole card, PCA + RBF SVM, the two corners vote |
| YOLO | YOLO11n (COCO pretrained) fine-tuned on the train split without horizontal flips, one box for the whole card with one of 52 labels |

**Real-time (bonus)**

With YOLO selected, the Webcam source runs detection on every camera frame and shows the boxes, the label, the confidence and the frame rate. The thresholds can be changed while the camera is running.

---

## Project Structure

```
.
├── main.py              # GUI entry point
├── train_yolo.py        # YOLO fine-tuning
├── train_classic.py     # classical model training
├── evaluate.py          # evaluation on a dataset split
├── pyproject.toml       # dependencies
├── uv.lock              # locked versions
├── assets/              # GUI artwork, icons/ holds the resized copies the app loads
├── src/
│   ├── core/            # base class, dataset loader, metrics
│   ├── rps/             # classical rock-paper-scissors recognizer
│   ├── cards/           # classical playing card recognizer
│   ├── gui/             # PySide6 window, controller, stylesheet
│   ├── yolo.py          # YOLO recognizer for both problems
│   └── recognizers.py   # picks the recognizer for a problem and method
├── models/              # trained YOLO weights, classifiers and templates
├── dataset/             # official dataset (not in git)
├── results/             # metrics, confusion matrices and sample predictions
├── test_images/         # extra images for additional testing
└── docs/                # report
```

---

## Dependencies

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- Libraries (exact versions in `uv.lock`):

| Library | Version | Used for |
| --- | --- | --- |
| `opencv-contrib-python` | 5.1 | Image processing, HOG, Haar cascade |
| `numpy` | 2.5 | Array operations |
| `scikit-image` | 0.26 | Feature extraction |
| `scikit-learn` | 1.9 | Classical classifiers and metrics |
| `ultralytics` | 8.4 | YOLO training and inference |
| `torch` | 2.15 | Backend for YOLO |
| `pyside6-essentials` | 6.12 | GUI |
| `matplotlib`, `pandas` | | Plots and result tables |

- Models:

| Model | Base | File |
| --- | --- | --- |
| YOLO rock-paper-scissors | YOLO11n, COCO pretrained | `models/yolo_rps.pt` |
| YOLO playing cards | YOLO11n, COCO pretrained | `models/yolo_cards.pt` |
| Classical rock-paper-scissors, global HOG | HOG + SVM (scikit-learn) | `models/rps_classic.joblib` |
| Classical rock-paper-scissors, HOG detector | HOG + linear SVM, PCA + RBF SVM (scikit-learn) | `models/rps_detector.joblib` |
| Classical playing cards | HOG + PCA + RBF SVM (scikit-learn) | `models/cards_classic.joblib` |

All trained models are included, so the app runs without retraining.

---

## Dataset

Both problems use the official dataset archive `IF4073-Tugas4-Dataset.zip` provided by the course assistants. It is not included in this repo. Extract it into `dataset/` so the folder looks like this:

```
dataset/
├── rock-paper-scissors/
└── playing-cards/
```

Each dataset is already split 70/20/10 into `train`, `valid` and `test`, with YOLO TXT labels, `manifest.csv` and `data.yaml`.

| Dataset | Classes | Train | Valid | Test | Source |
| --- | --- | --- | --- | --- | --- |
| Rock-paper-scissors | 3 | 483 | 138 | 69 | Roboflow Rock Paper Scissors SXSW v1 |
| Playing cards | 52 | 3,640 | 1,040 | 520 | Synthetic, made with playing-card-concept-generator |

The split is used as is. The train set is used to train models and build templates, the validation set only to choose methods and parameters, and the test set only for the final evaluation.

---

## How to Run

### GUI

1. Clone the repository

   ```bash
   git clone https://github.com/carllix/IF4073_Tugas4_13523071_13523091.git
   cd IF4073_Tugas4_13523071_13523091
   ```

2. Install the dependencies. uv creates the virtual environment and installs the versions locked in `uv.lock`.

   ```bash
   uv sync
   ```

3. Run the app

   ```bash
   uv run main.py
   ```

4. In the app:
   1. Pick a method in the **Methods** panel: rock-paper-scissors (classical global HOG, classical HOG detector, YOLO), playing cards (classical, YOLO) or real-time webcam (YOLO for either problem).
   2. Adjust the parameters in the middle panel if needed: confidence and IoU thresholds for YOLO, card mask settings for classical cards, camera index for the webcam. **Load Preset** restores the values chosen on the validation split.
   3. Click **Upload from Files** and select an image. It appears under **Before**.
   4. Click **Apply**. **Result** shows the intermediate steps (classical) or the detection (YOLO), the label, the confidence and the processing time. In webcam mode the button becomes **Start Camera** / **Stop Camera**.
   5. **Save** writes the input, every intermediate step (or the current webcam frame) and a short result file to a folder. **Reset** clears the image and the result and restores the preset.

### Training

The trained models are already in `models/`, so this is only needed to reproduce them.

```bash
uv run train_yolo.py --task rps                    # or --task cards
uv run train_yolo.py --task rps --model yolo11n.pt # try another pretrained model
uv run train_yolo.py --task rps --save             # copy best.pt to models/yolo_rps.pt
```

Each run is saved to `runs/<task>_<model>/`. The train split updates the weights and the valid split is only used to pick the best checkpoint. Other options: `--epochs`, `--imgsz`, `--batch`, `--patience`, `--device`, `--name`.

```bash
uv run train_classic.py --task rps                      # global HOG, saves models/rps_classic.joblib
uv run train_classic.py --task rps --C 3                # another SVM regularization
uv run train_classic.py --task rps --variant detector   # HOG detector, saves models/rps_detector.joblib (~12 min)
uv run train_classic.py --task cards                    # cards, saves models/cards_classic.joblib (~5 min)
uv run train_classic.py --task cards --C 10 --pca 200   # another SVM regularization / PCA size
```

The models are fitted on the train split only (horizontal flips and, for the detector, shifted hand boxes as augmentation, plus hard negative mining; for cards, both index corners of every card). The scaler and PCA are fitted on train too. The valid accuracy is printed to compare settings.

For cards, `train_yolo.py` turns off horizontal flips, since a mirrored card shows mirrored rank and suit glyphs that never appear on a real card.

### Evaluation

```bash
uv run evaluate.py --task rps --method classic                 # test split
uv run evaluate.py --task rps --method classic --variant detector
uv run evaluate.py --task rps --method yolo
uv run evaluate.py --task rps --method yolo --split valid --weights runs/rps_yolo26n/weights/best.pt
uv run evaluate.py --task rps --method yolo --split valid --conf 0.1 0.25 0.4 0.5 --iou 0.5 0.7
uv run evaluate.py --task cards --method classic
uv run evaluate.py --task cards --method yolo
```

`--task` is `rps` or `cards`, `--method` is `classic` or `yolo`, and `--variant` (`global` or `detector`) picks the classical rock-paper-scissors variant. The script reports accuracy, macro F1 over all classes, the number of failed recognitions (counted as wrong) and the mean processing time per image. For YOLO it also reports mAP50 and mAP50-95. Results are saved to `results/<task>_<method>[_<variant>]_<split>/` (`predictions.csv`, `confusion_matrix.png`, `metrics.json`).

Passing several `--conf` or `--iou` values tries every combination and saves the table to `sweep.csv`. The chosen YOLO thresholds are stored per task in `models/config.json`, which the app and the evaluation read by default.

---

## Authors

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/adndax">
        <img src="https://avatars.githubusercontent.com/adndax" width="100" style="border-radius: 50%;" /><br />
        <span><b>Adinda Putri</b></span><br/>
        <p>13523071</p>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/carllix">
        <img src="https://avatars.githubusercontent.com/carllix" width="100" style="border-radius: 50%;" /><br />
        <span><b>Carlo Angkisan</b></span><br/>
        <p>13523091</p>
      </a>
    </td>
  </tr>
</table>
