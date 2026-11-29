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
    <img src="docs/gui.png" width="1000" alt="ParaLens app"/>
</div>

---

## Description

ParaLens recognizes two kinds of objects in one Python GUI:

1. **Rock-paper-scissors**: classifies a hand gesture into `rock`, `paper` or `scissors`.
2. **Playing cards**: recognizes the full identity of a card out of 52 classes (13 ranks × 4 suits, no Joker), for example `AH` for the ace of hearts and `KS` for the king of spades.

Each problem is solved with two approaches so they can be compared on the same test set:

- **Classical**: lorem ipsum dolor sit amet, consectetur adipiscing elit.
- **Deep learning**: a general-purpose pretrained YOLO model fine-tuned on the train split of each dataset.

The GUI takes an input image, lets you pick the problem and the method, and shows the intermediate results, the predicted label and the processing time.

---

## Features

**Rock-paper-scissors**

| Method | Pipeline |
| --- | --- |
| Classical | Lorem ipsum dolor sit amet |
| YOLO | Lorem ipsum dolor sit amet |

**Playing cards**

| Method | Pipeline |
| --- | --- |
| Classical | Lorem ipsum dolor sit amet |
| YOLO | Lorem ipsum dolor sit amet |

**Real-time (bonus)**

Lorem ipsum dolor sit amet, consectetur adipiscing elit.

---

## Project Structure

```
.
├── main.py              # GUI entry point
├── pyproject.toml       # dependencies
├── uv.lock              # locked versions
├── assets/              # GUI icons and images
├── src/
│   ├── core/            # base class, dataset loader, metrics
│   ├── rps/             # classical rock-paper-scissors recognizer
│   ├── cards/           # classical playing card recognizer
│   └── gui/             # PySide6 window, webcam view, stylesheet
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
| `opencv-python` | 5.1 | Image processing |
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
| YOLO rock-paper-scissors | Lorem ipsum | `models/lorem.pt` |
| YOLO playing cards | Lorem ipsum | `models/lorem.pt` |
| Classical rock-paper-scissors | Lorem ipsum | `models/lorem` |
| Classical playing cards | Lorem ipsum | `models/lorem` |

All trained models are included, so the app runs without retraining.

---

## Dataset

Both problems use the official dataset archive `IF4073-Tugas4-Dataset.zip` provided by the course assistants. It is not included in this repo. Extract it into `dataset/` so the folder looks like this:

```
dataset/
├── rock-paper-scissors/
└── playing-cards/
```

Each dataset is already split 70/20/10 into `train`, `valid` and `test`, with YOLO TXT labels, `annotations.csv` and `data.yaml`.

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
   1. Lorem ipsum dolor sit amet.
   2. Lorem ipsum dolor sit amet.
   3. Lorem ipsum dolor sit amet.

### Training

```bash
uv run lorem.py
```

Lorem ipsum dolor sit amet, consectetur adipiscing elit.

### Evaluation

```bash
uv run lorem.py
```

Results are saved to `results/`.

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
