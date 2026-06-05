# 🤟 Edge AI — Indian Sign Language (ISL) Translator

Real-time ISL recognition with MediaPipe hand landmarks + a TensorFlow
classifier, served by Flask, with a sentence builder and offline
text-to-speech (pyttsx3). Optimized for laptops and Raspberry Pi (Edge AI).

## Project structure
```
app.py                  # Flask server + live prediction
collect_dataset.py      # Webcam dataset collector (per label)
train_model.py          # Trains TF model from dataset/*.csv
model/
  isl_model.h5          # Trained Keras model (created by train_model.py)
  labels.txt            # One label per line (created by train_model.py)
dataset/
  <LABEL>.csv           # 63-dim landmark rows per gesture
templates/index.html
static/css/style.css
static/js/script.js
requirements.txt
README.md
```

## 1. Install
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> On Raspberry Pi, install `tflite-runtime` instead of full `tensorflow`
> and swap `tf.keras.models.load_model` with a TFLite interpreter for
> best performance.

## 2. Collect a dataset
Repeat for every sign you want to recognize (A–Z, space, del, common words):
```bash
python collect_dataset.py --label A --samples 250
python collect_dataset.py --label B --samples 250
python collect_dataset.py --label HELLO --samples 250
python collect_dataset.py --label space --samples 200
python collect_dataset.py --label del --samples 200
```
Keys inside the window: `c` capture · `a` auto-capture · `s` stop · `q` quit.

## 3. Train
```bash
python train_model.py
```
Creates `model/isl_model.h5` and `model/labels.txt`.

## 4. Run the app
```bash
python app.py
```
Open http://localhost:5000.

## UI controls
- **Start / Stop Camera** — toggle the webcam.
- **Add Sign** — append the currently detected sign immediately.
- **Delete** — remove the last character.
- **Clear** — empty the sentence.
- **Speak** — read the sentence aloud via pyttsx3 (offline).
- Hold any sign steady for ~1 second to auto-append it.
- Special labels: `space` inserts a space, `del` deletes the last char.

## Notes
- The app runs fully offline once the model is trained.
- Confidence threshold and smoothing are tunable at the top of `app.py`.
- pyttsx3 requires a system TTS engine (SAPI5 on Windows, NSSpeechSynthesizer
  on macOS, espeak on Linux: `sudo apt install espeak`).
