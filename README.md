# Real or Made: Forgery Detector

One web app with three checks for things that can be faked:

| Check | Question it answers | Model |
|---|---|---|
| **Voice** | Is this a real person or an AI-cloned voice? | WavLM-large with a small classifier head |
| **Face** | Is this a real photo or an AI-generated face? | EfficientNet-B0 |
| **Signature** | Does this signature match the genuine one? | Siamese ResNet18 |

Each check gives a **verdict**, a **percentage** and a **stamp** (Flagged, Clear or Inconclusive). Everything you check can be filed into a **case file** and downloaded as a **PDF report**.

**Live app:** _add your Streamlit link here_

## What you can do in the app

- **Voice:** upload a WAV, MP3, FLAC or OGG clip (at least 1 second).
- **Face:** upload a clear, front-facing photo. The app finds the face, crops it the way the model was trained, and shows you exactly what the model looked at.
- **Signature:** upload 1 to 3 genuine signatures and one signature to test. For a signature on a document, use the sliders to box in just the signature.
- **Case file:** all results in one table with a combined verdict.
- **PDF report:** every file checked is recorded with its SHA-256 fingerprint, so you can show later which exact file was examined.
- **Robustness lab:** re-checks the same evidence after everyday damage (compression, noise, blur, phone-quality audio, rotation) to see whether the verdict holds.
- **Limits tab:** plain-language notes on what each check can and cannot do.

## How it was built (and kept honest)

The aim was a detector whose results can be trusted, not just one that scores well on its own test set. So:

- **No leakage between train and test.** Data was split by group (never by file), exact duplicates were found by hash and removed, and near-duplicate look-alike pictures were removed from the validation and test sets.
- **A locked test set.** Cut-offs and calibration were chosen on validation data only. The test set was scored once.
- **Shortcut checks.** A model that only sees file metadata (such as file size) was tried, to make sure the real model was not just reading hidden clues.
- **Testing outside the training data.** The face detector was also tried on a different dataset, found weaker there, and was recalibrated on half of that dataset and then measured on the other half.
- **An "uncertain" zone.** When the model is too close to its cut-off, the app says *Inconclusive* instead of guessing.
- **Robustness tests.** Compression, blur, noise, lower resolution and phone-quality audio are tried on the same evidence.

## Known limits

- The face detector knows StyleGAN-style fakes. Newer generators (diffusion models, face swaps) may be missed.
- Voice results can change with a different microphone or a phone recording.
- Signature checks were built on a clean signature dataset. Photos of signatures on real documents are harder.
- These are statistical tools. A clear result does not prove a file is genuine, and a flag does not prove it is forged. Treat the output as one piece of evidence.

## Run it yourself

```bash
git clone https://github.com/ShrutiBhatt06/Forgery-Detector.git
cd Forgery-Detector
pip install -r requirements.txt
streamlit run app.py
```

The three model files are not stored in this repository because they are large. On first use the app downloads them automatically from the Hugging Face model repo `ShrutiBhatt06/forgery-detector-models`. The voice model is the biggest, so the first voice check takes longer.

## Project files

| File | What it is |
|---|---|
| `app.py` | The whole Streamlit app: models, checks, report and page design |
| `requirements.txt` | Python packages the app needs |
| `README.md` | This page |

## Datasets used for training

- Voice: Fake-or-Real (FoR)
- Face: 140k Real and Fake Faces (real FFHQ photos vs StyleGAN faces)
- Signature: CEDAR signature dataset

## Tech stack

Python, PyTorch, timm, Hugging Face Transformers, OpenCV, Streamlit, ReportLab, Three.js and GSAP (for the animated header). Hosted on Streamlit Community Cloud, with model files on Hugging Face.

## Author

Shruti Bhatt
