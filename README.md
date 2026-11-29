# ISL Connect

**Bi-Directional Continuous Indian Sign Language Recognition and Communication System**
*Breaking Communication Barriers Through AI*

ISL Connect lets a Deaf or hard-of-hearing signer and a hearing person talk to each other:

| Mode | Flow |
|---|---|
| **Sign → Speech** | Webcam → MediaPipe Holistic landmarks → our own LSTM/GRU/Transformer or BiGRU-CTC model → continuous gloss sequence → NLP → English text + speech |
| **Speech → Sign** | Text or microphone → NLP → ISL gloss sequence → sign animation library → animated avatar (skeletal) or video clips |

Everything runs locally. There are no paid APIs and no pretrained ISL classifiers. MediaPipe is used only to extract landmarks.

---

## 1. Quick start

**Requirements:** Python 3.10 (MediaPipe supports 3.9–3.12), Node 18+, and a webcam. Use Chrome or Edge for speech input.

```bash
# backend
cd backend
pip install -r requirements.txt          # for CPU torch: pip install torch --index-url https://download.pytorch.org/whl/cpu
python run.py                            # http://127.0.0.1:8000

# frontend (dev, hot reload) - in a second terminal
cd frontend
npm install
npm run dev                              # http://localhost:5173  (proxies /api and /ws to :8000)
```

**Single-server mode:** run `npm run build` once in `frontend/`. After that, `python run.py` also serves the
built UI at **http://127.0.0.1:8000**. On Windows, **`start.bat`** does both and opens the browser.

> The browser only allows the camera on `localhost` or HTTPS, so open the app through `localhost`, not a LAN IP.

### First run workflow

1. **Dataset** page: record samples. Aim for 20–40 per class, using more than one signer if you can.
   * *Alphabet A–Z*: pick a letter and press **Space** to record.
   * *Words*: type a label (`HELLO`, `THANK-YOU`, …).
   * *Continuous*: type the gloss order (`HELLO YOU NAME WHAT`) and sign it in one go.
   * *Background*: `_IDLE` samples of resting or random movement. These help the model ignore non-signs.
2. **System** page: **Train a model**. Choose *Isolated* (LSTM, GRU or Transformer) first, and *Continuous (CTC)* once you
   have continuous data. The model reloads automatically when training finishes.
   **Quick fine-tune (minutes):** once the full models exist, record 5–10 of your own takes per sign (plus a few
   *background* clips) and press **Fine-tune words** / **Fine-tune fingerspelling** on the System page. It starts from
   the trained model, trains on your recordings plus a small replay sample of the public data (so other signs are not
   forgotten), adds new signs automatically, reports accuracy on your held-out takes before/after, and backs up the
   previous model to `ml/checkpoints/experiments/<name>_before_finetune.pt`.
   CLI: `python -m ml.train --task isolated --finetune` (alphabet: add `--categories alphabet --name alphabet`).
   The public dataset is not in the repository, so on a fresh install the replay sample comes from
   `backend/ml/replay_pack.npz` (4 public recordings per sign, landmarks only, about 13 MB; rebuild it with
   `python tools/build_replay_pack.py`).
   **Share on the local network (same Wi-Fi):** run `python run.py --lan` in `backend`. It serves HTTPS on port
   8443 (browsers only allow the camera on HTTPS pages) with a self-signed certificate, and prints the address for
   other computers plus two codes. Signers enter the **access code** once at `/login`; deleting data, training and
   model or sign-library changes also need the **admin code**. The computer running the server never needs a code.
   Each browser shows a one-time certificate warning (Advanced → Continue). Windows must treat the Wi-Fi as a
   *Private* network and allow Python through the firewall. Everyone's recordings go into one shared dataset, so
   they all improve the same model. Up to 4 cameras at once by default (`ISL_MAX_STREAMS`). New codes:
   `python run.py --lan --new-codes`. Codes and certificate live in `backend/data/` and are not committed.
   **Share on the internet:** `python run.py --internet` does the same and also opens a free Cloudflare quick
   tunnel (cloudflared is downloaded once to `backend/data/bin/`). It prints a public
   `https://….trycloudflare.com` link that works from any network with no certificate warning; the link changes
   on every restart. Requests through the tunnel are never treated as this computer, so visitors always need the
   access code (and the admin code for admin actions). Wrong codes are rate-limited per visitor and overall.
   **Instant personal signs:** your own word recordings are matched directly against live signing as soon as they are
   saved, with no training. Signs that are not in the vocabulary can be added this way too.
   **Automatic fine-tune:** the server fine-tunes the word model every 24 hours (configurable on the System page) when
   you have recorded new signs since the last fine-tune, and waits while the camera is in use. Each computer that runs
   the server does this with its own recordings; recordings and models are not shared between computers.
3. **Sign to Speech**: start the camera and sign.
4. **Speech to Sign**: type or speak. To add avatar animations, record a sign on the Dataset page and click 🎬, or upload
   video/skeletal assets on the System page. See [assets/signs/README.md](assets/signs/README.md).

---

## 2. Project structure

```
isl/
├── backend/
│   ├── run.py                    start the API server
│   ├── app/
│   │   ├── main.py               FastAPI app, static files, SPA fallback
│   │   ├── api/rest.py           REST: status, dataset, NLP, signs, training
│   │   ├── api/stream.py         WebSocket /ws/stream (frames in → landmarks + recognition out)
│   │   ├── vision/landmarks.py   MediaPipe Holistic extractor (OpenCV decode)
│   │   ├── recognition/engine.py continuous recognition engine (segmentation, smoothing, dedup)
│   │   └── services/             model registry, sign library, background training jobs
│   ├── ml/                       ── our own recognition models ──
│   │   ├── features.py           258-value raw layout, body-normalised features, augmentation
│   │   ├── data_store.py         landmark dataset on disk (.npz per sample)
│   │   ├── dataset.py            PyTorch datasets (isolated + continuous/CTC)
│   │   ├── models.py             SequenceEncoder (LSTM/GRU/Transformer), SignClassifier, CTCSignRecognizer
│   │   ├── ctc_decode.py         greedy + prefix-beam CTC decoding, edit distance
│   │   ├── train.py              training CLI
│   │   ├── evaluate.py           accuracy, precision, recall, F1, confusion matrix, WER
│   │   ├── predict.py            inference classes + OpenCV webcam demo
│   │   ├── import_dataset.py     import public video datasets / MP_Data .npy keypoints
│   │   ├── checkpoints/          isolated.pt, ctc.pt (+ history/)
│   │   └── reports/              evaluation JSON + confusion-matrix PNGs
│   ├── nlp/                      ── pluggable NLP ── (see nlp/README.md)
│   │   ├── interface.py          GlossToTextTranslator / TextToGlossTranslator contracts
│   │   ├── registry.py           provider selection (env / config.json / fallback)
│   │   └── fallback/             rule-based baseline + lexicon.json
│   ├── data/dataset/             collected landmark samples
│   ├── tools/                    helper scripts
│   └── tests/test_pipeline.py    end-to-end smoke test on synthetic data
├── frontend/                     React + TypeScript + Vite
│   └── src/
│       ├── pages/                Home, SignToSpeech, SpeechToSign, Dataset, Status
│       ├── components/           AvatarPlayer, AvatarCanvas, CameraView, ui
│       ├── hooks/                camera, landmark stream (WebSocket), speech synthesis/recognition
│       └── lib/                  API client, types, landmark & avatar drawing
└── assets/signs/                 sign animation library (manifest.json, video/, skeletal/)
```

---

## 3. Recognition pipeline

### Landmarks

Each frame is turned into **258 values** by MediaPipe Holistic:

* pose: 33 landmarks × (x, y, z, visibility)
* left hand: 21 × (x, y, z)
* right hand: 21 × (x, y, z)

The face mesh is not used. This is the same layout many public MediaPipe sign datasets use. Raw values are stored,
and `ml/features.py` converts them into **262 body-normalised features** per frame:

* upper-body pose relative to the shoulder centre and shoulder width
* each hand's **shape**, relative to its wrist and scaled by hand size
* each hand's **location** relative to the body
* hand-presence flags

As a result, recognition does not depend on where the person stands or how far they are from the camera.

### Models (trained from scratch: `ml/models.py`)

| Model | Use | Architecture |
|---|---|---|
| `SignClassifier` | alphabet + isolated words | input projection → **BiLSTM / BiGRU / Transformer** encoder → attention pooling → MLP |
| `CTCSignRecognizer` | continuous multi-sign sequences | stride-2 temporal conv (halves sequence length, about 2× faster on CPU) → **BiLSTM / BiGRU / Transformer** → per-step gloss posteriors, trained with **CTC loss** |

**Training** (`ml/train.py`) includes:

* a stratified train/validation split
* augmentation: rotation, scale, jitter, temporal speed change and cropping
* label smoothing, AdamW with a OneCycle schedule, and early stopping
* checkpoints with the label map and the held-out sample IDs

For CTC, real continuous recordings are mixed with **synthetic sequences** made by joining real isolated recordings.
This is an explicit augmentation that bootstraps training while continuous data is scarce. It only approximates
co-articulation, so record real continuous samples too.

```bash
cd backend
python -m ml.train --task isolated --arch lstm --epochs 80                    # or gru / transformer
python -m ml.train --task isolated --categories alphabet --arch transformer
python -m ml.train --task ctc --arch gru --synthetic 3000
python -m ml.evaluate --task isolated     # accuracy, macro/weighted P/R/F1, per-class, confusion matrix
python -m ml.evaluate --task ctc          # gloss error rate (WER), sentence accuracy
python -m ml.predict --webcam             # OpenCV live demo (q quit, c clear)
python -m ml.predict --sample data/dataset/word/HELLO/<id>.npz
python -m ml.import_dataset videos D:/datasets/isl_words --category word      # one folder per label
python -m ml.import_dataset npy D:/MP_Data --category alphabet                # 258 / 1662-value keypoint frames
```

### Continuous recognition engine (`app/recognition/engine.py`)

The engine never appends a label per frame. It works in stages:

1. **Segmentation.** A segment starts when a hand appears and ends after *N* frames without hands.
2. **Isolated mode.** A sliding window (about 1.6 s) is classified every 2 frames:
   * probability **smoothing** over the last *k* predictions
   * a **confidence threshold**
   * a **stability** check: the same top label for several consecutive predictions
   * **duplicate suppression**: a committed sign is blocked until a different sign is seen, the hands drop, or a cooldown passes

   Several signs can be committed in one segment when the signer moves continuously. If nothing was committed, the
   whole segment is classified once when it ends.
3. **CTC mode.** The whole segment is decoded by the CTC model. A live partial hypothesis is shown while signing,
   and the decoded glosses are committed when the segment ends.
4. Background labels (`_IDLE`, …) are never committed.

Threshold, stability and pause length can be adjusted live on the Sign to Speech page. The user can also undo
or remove a sign, add one manually, or clear everything.

---

## 4. NLP

See **[backend/nlp/README.md](backend/nlp/README.md)**. Both translation directions sit behind abstract interfaces.
The included implementation is a clearly labelled **rule-based fallback**:

* reordering heuristics, a lexicon, copula and auxiliary insertion
* fingerspelling of unknown words
* non-manual markers

The UI marks every fallback result. To switch to a real model, change one environment variable or `nlp/config.json`.

## 5. Animated sign output

* `AvatarPlayer` plays a playlist of **video clips** and **skeletal JSON animations** (`isl-skeletal-v1`, MediaPipe
  topology) in order. It supports:
  * transitions between signs
  * play, pause, replay, previous and next
  * speeds from 0.5× to 1.5×
  * a per-sign progress bar
  * eyebrow cues for non-manual markers
* **No invented gestures.** A gloss without an asset shows *"Animation not available for this sign yet."* and is
  marked in the gloss list. Assets show **Verified** or **Unverified** badges.
* Skeletal animations can be **captured from a real signer**: record on the Dataset page, then click 🎬. The CG team
  can also export them from Blender or Unity. The format is documented in [assets/signs/README.md](assets/signs/README.md).
* **Built-in library from public data:** `python tools/build_sign_library.py` creates one animation per sign in the
  landmark dataset. All are *real recorded performances*, marked **Unverified** with the dataset as author:
  * **Words (262):** the best-tracked INCLUDE recording of each sign. Idle frames are trimmed, short tracking gaps of
    3 frames or fewer are interpolated, and a 3-frame smoothing is applied.
  * **Letters and digits (36):** the real hand shape from the fingerspelling photo datasets, shown on a chest-level body
    pose taken from an INCLUDE recording. The photos contain no body.

  The script never overwrites verified or manually added assets. Use `--force` to rebuild its own assets.
* **Fingerspelling fallback** (Speech to Sign toggle, on by default): a word with no sign animation is spelled letter by
  letter. Signers do the same for words without a known sign. Each such word is marked *FS* and listed as
  "fingerspelled (no sign animation yet)". With the toggle off, the player shows the "not available" message.
* `_DEMO_FORMAT` is a synthetic motion used only to test the player. It is labelled as *not an ISL sign*.

## 6. REST / WebSocket API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/status` | backend, MediaPipe, models, vocabulary, NLP, assets, dataset, training |
| WS | `/ws/stream` | binary JPEG frames in → landmarks, live prediction, commits out |
| GET/POST/DELETE | `/api/dataset/samples[/{id}]` | list / save / delete landmark samples |
| POST | `/api/nlp/gloss-to-text`, `/api/nlp/text-to-gloss` | translation (text→gloss also returns the resolved animation playlist) |
| GET/POST | `/api/signs`, `/api/signs/upload`, `/api/signs/from-sample`, `/api/signs/{gloss}/verify` | sign library |
| POST/GET | `/api/training/start`, `/api/training/status`, `/api/training/stop` | background training |
| POST | `/api/models/reload`, `/api/nlp/reload` | hot reload |

Interactive docs: http://127.0.0.1:8000/docs

## 7. Testing

```bash
cd backend
python tests/test_pipeline.py
```

This runs synthetic data through every step: dataset → features → train (all three architectures) → evaluate →
predict → CTC → engine, plus the NLP fallback.

## 8. Honest limitations

* Recognition quality depends entirely on the data you collect. No model ships with the project.
* The NLP fallback is a heuristic baseline. It does not implement full ISL grammar (classifiers, spatial reference,
  non-manual grammar).
* The avatar is a 2-D stylised renderer of landmark motion. Facial expressions are limited to eyebrow cues.
* Browser speech recognition (Chrome/Edge) may need an internet connection. Text input always works.
