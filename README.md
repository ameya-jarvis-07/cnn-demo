# Face Analysis CNN

A local-first, student-level computer vision demo for face detection, opt-in identity matching, approximate age estimation, and seven-way facial-expression classification. The Streamlit UI supports a WebRTC webcam, uploaded-image analysis, identity enrollment, analytics, and measured model reports.

> **Limitations and responsible use:** Age is only an approximate model estimate. Expression outputs are visual classifications, not evidence of a person's internal emotional state. SFace similarity is not proof of identity; false matches and misses are possible. Performance can vary with lighting, pose, image quality, and demographic representation. Obtain informed consent before registering anyone, use this only for low-risk demonstrations, and do not use it for decisions about people. Face embeddings are sensitive biometric data. Embeddings and event metadata are stored locally in SQLite; webcam frames and uploaded photos are not persisted by the app. You are responsible for dataset/model licenses and local privacy requirements.

## What is included

- YuNet face detection and OpenCV Zoo SFace embeddings, loaded from ONNX weights (downloaded separately).
- Separate TensorFlow/Keras CNNs for normalized age regression and FER-2013's seven expressions.
- Cosine similarity identity matching with a configurable threshold; identities with no match are labeled **Unknown**.
- SQLite persistence for identities, embeddings, model metadata schema, and event-only history; deleting an identity cascades its embeddings.
- Streamlit pages: Dashboard, Live Detection, Face Registration, Image Analysis, Analytics, and Model Performance.
- Dataset loaders, FER official partitions or stratified fallback/class weighting, UTKFace filename parsing and splits, training and held-out evaluation scripts.
- Measured age MAE, expression classification report/confusion matrix, face verification precision/FAR/FRR, and inference timing. Reports are generated only when you run against local data and models.

## Install (Windows PowerShell)

Use Python 3.11 (64-bit) and a webcam driver. TensorFlow and OpenCV are CPU-capable; a CUDA-capable TensorFlow setup is optional and depends on the platform/version.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts\download_models.py
streamlit run app.py
```

Open the local Streamlit URL in a supported browser and grant camera access on **Live Detection**. If the browser does not allow camera access, use **Image Analysis**. Live webcam access generally works on localhost; remote deployments require HTTPS and suitable WebRTC networking. Do not expose this demo publicly without adding authentication, access controls, and a privacy review.

macOS/Linux: create/activate a virtual environment, install `requirements.txt`, run `python scripts/download_models.py`, then `streamlit run app.py`.

## Data and training

Obtain each dataset from its official provider or an authorized academic mirror, and review its license/terms before use. Dataset files are intentionally excluded from Git.

1. **FER-2013:** download the data from the [Kaggle FER-2013 challenge](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data) (Kaggle account/terms may apply). Use the CSV with `emotion`, `pixels`, and preferably `Usage` columns. Put it at `datasets/fer2013.csv` (or pass `--csv`). Run:

   ```bash
   python -m training.train_emotion --csv datasets/fer2013.csv --epochs 40
   ```

   The standard label order is Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral. Training uses the standard train/public-test/private-test partitions when present and class weights computed from the training partition.
2. **UTKFace:** request/download the images from the [UTKFace project page](https://susanqq.github.io/UTKFace/) and follow its terms. Extract them under `datasets/UTKFace/`. Filenames must follow the dataset's age-first `age_gender_race_date.jpg` convention. Run:

   ```bash
   python -m training.train_age --data datasets/UTKFace --epochs 40
   ```

3. **Face verification evaluation:** prepare a labeled CSV with `image_a,image_b,same` columns, relative to the CSV's directory, where `same` is 1/0. Use a properly licensed, consented dataset that has identity labels; the demo does not bundle VGGFace2 or any face images. Run:

   ```bash
   python -m training.evaluate_face_recognition --pairs datasets/verification_pairs.csv
   ```

The age and expression training scripts save the best Keras model under `trained_models/`, training logs, and a JSON report. After training, evaluate held-out data and generate plots/reports:

```bash
python -m training.evaluate --fer-csv datasets/fer2013.csv --utkface datasets/UTKFace
python -m unittest discover -s tests -v
```

Evaluation produces JSON reports and (for expressions) a confusion matrix and training/validation curves in `trained_models/`. Reports identify results as measured and refer to the specific local data used. Do not interpret these dataset-specific scores as real-world accuracy. The repository does not include pretrained age/emotion weights, datasets, benchmark outputs, or fabricated screenshots; train/evaluate locally before presenting performance numbers.

## Identity enrollment and configuration

The first launch creates `face_analysis.sqlite3` in the project directory. Register one or more clear images per consenting person. Each registration image must contain exactly one detectable face. Registering the same name adds another embedding to that identity; names are case-insensitive. Delete a registered identity from the **Face Registration** page to remove its embeddings. Detection history stores timestamp, identity label, similarity, age estimate, and expression metadata, never image bytes.

Change settings via environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `FACE_ANALYSIS_DB` | `face_analysis.sqlite3` | SQLite database location |
| `FACE_MATCH_THRESHOLD` | `0.363` | Minimum SFace cosine similarity to accept an identity |
| `AGE_MODEL_PATH` | `trained_models/age_model.keras` | Age CNN |
| `EMOTION_MODEL_PATH` | `trained_models/emotion_model.keras` | Expression CNN |
| `YUNET_MODEL_PATH` | `trained_models/face_detection_yunet_2023mar.onnx` | YuNet detector |
| `SFACE_MODEL_PATH` | `trained_models/face_recognition_sface_2021dec.onnx` | SFace embedder |

YuNet/SFace files are downloaded from [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models). Check the upstream model cards and licenses. If either is missing, detection/recognition pages show an actionable error. If age/expression weights are absent, those outputs are explicitly marked unavailable; no random or placeholder predictions are produced.

## Project layout

```text
app.py
config.py
models/             # age CNN, expression CNN, SFace wrapper
detection/          # YuNet, preprocessing, inference
database/           # SQLite persistence
training/           # dataset loaders, training and evaluation
scripts/            # OpenCV Zoo model download helper
utils/              # metrics and plotting
tests/
datasets/           # local datasets (ignored by Git)
trained_models/     # local weights/reports (ignored by Git)
```