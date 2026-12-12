"""Forgery Detector: voice, AI-face and signature checks in one Streamlit app."""
import io, os, json, hashlib, datetime, gc, html
from math import gcd
import numpy as np
import cv2
import torch, torch.nn as nn
import timm
import streamlit as st
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
HF_REPO = "ShrutiBhatt06/forgery-detector-models"        # the free Hugging Face MODEL repo that stores the big model files
def sigmoid(z): return float(1.0 / (1.0 + np.exp(-z)))
def sha256(b): return hashlib.sha256(b).hexdigest()

@st.cache_resource(show_spinner="Downloading model files (first time only)...")
def model_file(name):
    local = os.path.join(HERE, name)                     # a copy next to app.py wins (handy for testing)
    if os.path.exists(local): return local
    from huggingface_hub import hf_hub_download
    return hf_hub_download(HF_REPO, name)
def jload(name, default):
    try: return {**default, **json.load(open(model_file(name)))}
    except Exception: return dict(default)

LIMITS = {
    "Voice": "Trained on the Fake-or-Real dataset. After calibration it was about 90% accurate on voices it never saw "
             "(95.5% on the 70% of clips it was sure about). A different microphone or a phone recording can cause false "
             "alarms. Only the most speech-filled 1 second of the first 2 seconds is analysed; clips under 1 second are rejected.",
    "Face": "Trained on the 140k Real and Fake Faces dataset (real FFHQ photos vs StyleGAN faces). 99.8% accurate on its own "
            "cleaned test set (look-alike pictures removed). On a different dataset (StyleGAN2 faces, other real photos) it "
            "ranked fakes above real faces about 95% of the time (AUC 0.95), and after re-setting its cut-off on half of that "
            "dataset it was 89% accurate on the other half. It only knows StyleGAN-style fakes. Newer generators (Midjourney, "
            "Stable Diffusion, face swaps) are likely to be missed. It needs a clear, front-facing face.",
    "Signature": "Trained on the CEDAR signature set. About 95.7% accurate on writers it never saw, in that dataset. Phone photos "
                 "of signatures on documents were not tested. The match score is not a calibrated probability.",
}

# ---------------------------------------------------------------- models (only ONE is kept in memory at a time)
VOICE_DEFAULT = dict(window_samples=16000, window_step=800, threshold_logit=-3.027,
                     platt_a=13.424, platt_b=39.639, uncertain_half_width=0.10)
FACE_DEFAULT = dict(arch="efficientnet_b0", size=256, mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375])
FACE_CAL = dict(threshold_logit=-14.367969512939453, platt_a=0.24369287317075494,   # cut-off picked on half of an independent dataset
                platt_b=3.7955012461910154, uncertain_half_width=2.424623489379883)
SIG_DEFAULT = dict(threshold=0.06)
SIG_W, SIG_H = 256, 192

class Siamese(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model("resnet18", pretrained=False, in_chans=1, num_classes=0)
        self.proj = nn.Linear(512, 128)
        self.head = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))
    def embed(self, x): return self.proj(self.backbone((x - 0.5) / 0.5))
    def compare(self, ea, eb): return self.head(torch.cat([(ea - eb).abs(), ea * eb], dim=1)).squeeze(1)

def load_state(path):
    try: return torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except Exception: return torch.load(path, map_location="cpu", weights_only=True)

@st.cache_resource(max_entries=1, show_spinner="Loading the model...")
def load_model(kind):
    gc.collect()
    if kind == "voice":
        from transformers import WavLMModel, WavLMConfig
        class Detector(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = WavLMModel(WavLMConfig.from_pretrained("microsoft/wavlm-large"))
                self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(1024, 1))
            def forward(self, x): return self.head(self.backbone(x).last_hidden_state.mean(1)).squeeze(1)
        m = Detector(); sd = load_state(model_file("voice_wavlm.pt")); m.load_state_dict(sd); del sd
        return m.eval()
    if kind == "face":
        cfg = jload("face_detector_config.json", FACE_DEFAULT); cfg.update(FACE_CAL)
        m = timm.create_model(cfg["arch"], pretrained=False, num_classes=1)
        m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in load_state(model_file("face_detector.pt")).items()})
        return m.eval(), cfg
    m = Siamese(); m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in load_state(model_file("signature_model.pt")).items()})
    return m.eval(), jload("signature_config.json", SIG_DEFAULT)

# ---------------------------------------------------------------- voice
def read_audio(raw):
    import soundfile as sf
    from scipy.signal import resample_poly
    data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    x = data.mean(1)
    if sr != 16000:
        g = gcd(int(sr), 16000); x = resample_poly(x, 16000 // g, int(sr) // g).astype(np.float32)
    return x

def voice_check_array(x):
    cfg = jload("voice_wavlm_config.json", VOICE_DEFAULT); W = int(cfg["window_samples"])
    if len(x) < W: return dict(module="Voice", error="The audio is shorter than 1 second. Please upload a clip of at least 1 second.")
    if len(x) > 2 * W: s = (len(x) - 2 * W) // 2; x = x[s:s + 2 * W]          # centre 2 seconds, as in training
    starts = np.arange(0, len(x) - W + 1, int(cfg["window_step"]))
    c = np.concatenate([[0.0], np.cumsum(np.abs(x))]); e = c[starts + W] - c[starts]
    s0 = int(starts[int(np.argmax(e))])                                         # the most speech-filled 1 second
    w = x[s0:s0 + W].astype(np.float32); w = (w - w.mean()) / (w.std() + 1e-5)
    with torch.no_grad(): logit = float(load_model("voice")(torch.from_numpy(w)[None]).item())
    thr, half = cfg["threshold_logit"], cfg["uncertain_half_width"]; p = sigmoid(cfg["platt_a"] * logit + cfg["platt_b"])
    if abs(logit - thr) <= half: flag, label = "uncertain", "Uncertain"
    elif logit > thr: flag, label = "flagged", "Likely AI-cloned (fake) voice"
    else: flag, label = "clear", "Likely a real voice"
    return dict(module="Voice", flag=flag, label=label, pct=100 * p, pct_text=f"{100 * p:.0f}% likely fake",
                detail=f"model score {logit:.2f} (cut-off {thr:.2f}, uncertain band +/-{half:.2f})")

# ---------------------------------------------------------------- face (AI-generated?)
_CASCADE = None
def prepare_face(raw):
    """Find the largest face, cut a square around it (like the training photos) and resize to 256x256."""
    global _CASCADE
    im = np.array(ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB"))
    h, w = im.shape[:2]; sc = 1.0
    if max(h, w) > 1600: sc = 1600.0 / max(h, w); im = cv2.resize(im, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA); h, w = im.shape[:2]
    if _CASCADE is None:
        try: _CASCADE = cv2.CascadeClassifier(os.path.join(getattr(getattr(cv2, "data", None), "haarcascades", ""), "haarcascade_frontalface_default.xml"))
        except Exception: _CASCADE = cv2.CascadeClassifier()
    faces = [] if _CASCADE.empty() else _CASCADE.detectMultiScale(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), 1.1, 5, minSize=(max(40, min(h, w) // 10),) * 2)
    note = None
    if len(faces):
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3]); side = int(max(fw, fh) * 1.8); cx, cy = x + fw // 2, y + fh // 2
        if len(faces) > 1: note = "More than one face found: the largest one was checked."
    else:
        side = min(h, w); cx, cy = w // 2, h // 2
        note = "No face was found, so the centre of the picture was used. The result is unreliable."
    pad = side
    big = cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    x0, y0 = cx + pad - side // 2, cy + pad - side // 2
    crop = big[y0:y0 + side, x0:x0 + side]
    return cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA), note

def face_check_array(crop):
    model, cfg = load_model("face")
    x = ((crop.astype(np.float32) - np.array(cfg["mean"], np.float32)) / np.array(cfg["std"], np.float32)).transpose(2, 0, 1)
    with torch.no_grad(): logit = float(model(torch.from_numpy(x.copy())[None]).item())
    thr, half = cfg["threshold_logit"], cfg["uncertain_half_width"]; p = sigmoid(cfg["platt_a"] * logit + cfg["platt_b"])
    if abs(logit - thr) <= half: flag, label = "uncertain", "Uncertain"
    elif logit > thr: flag, label = "flagged", "Likely an AI-generated face"
    else: flag, label = "clear", "Likely a real face"
    return dict(module="Face", flag=flag, label=label, pct=100 * p, pct_text=f"{100 * p:.0f}% likely AI-generated",
                detail=f"model score {logit:.2f} (cut-off {thr:.2f}, uncertain band +/-{half:.2f})")

# ---------------------------------------------------------------- signature
def prep_signature(im, box=None, autocrop=True):
    g = np.array(im.convert("L"))
    if box:
        h, w = g.shape; l, t, r, b = box
        g = g[int(t * h):max(int(b * h), int(t * h) + 8), int(l * w):max(int(r * w), int(l * w) + 8)]
    if np.median(g) < 100: g = 255 - g
    if autocrop:
        _, th = cv2.threshold(cv2.GaussianBlur(g, (5, 5), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ys, xs = np.nonzero(th)
        if len(ys) > 50:
            pad = int(0.05 * max(ys.max() - ys.min(), xs.max() - xs.min(), 1))
            g = g[max(ys.min() - pad, 0):min(ys.max() + pad + 1, g.shape[0]), max(xs.min() - pad, 0):min(xs.max() + pad + 1, g.shape[1])]
    h, w = g.shape; target = SIG_W / SIG_H; bg = int(np.median(g))
    if w / h < target:
        nw = int(round(h * target)); left = (nw - w) // 2; g = cv2.copyMakeBorder(g, 0, 0, left, nw - w - left, cv2.BORDER_CONSTANT, value=bg)
    else:
        nh = int(round(w / target)); top = (nh - h) // 2; g = cv2.copyMakeBorder(g, top, nh - h - top, 0, 0, cv2.BORDER_CONSTANT, value=bg)
    return cv2.resize(g, (SIG_W, SIG_H), interpolation=cv2.INTER_AREA)

def signature_check_arrays(refs, q):
    model, cfg = load_model("sig")
    t = lambda a: torch.from_numpy(a.astype(np.float32) / 255.0)[None, None]
    with torch.no_grad():
        eq = model.embed(t(q)); probs = [float(torch.sigmoid(model.compare(model.embed(t(r)), eq)).item()) for r in refs]
    score = float(np.mean(probs)); thr = float(cfg["threshold"])
    if thr / 2 <= score <= thr * 2: flag, label = "uncertain", "Uncertain"
    elif score > thr * 2: flag, label = "clear", "Matches the genuine signature(s)"
    else: flag, label = "flagged", "Does not match: possible forgery"
    z = np.log(max(score, 1e-6) / thr) / np.log(2.0); pct = 100.0 * sigmoid(-2.0 * z)
    return dict(module="Signature", flag=flag, label=label, pct=pct, pct_text=f"forgery suspicion {pct:.0f}/100",
                detail=f"match score {score:.3f} from {len(refs)} reference(s) (accept above {thr:.2f}; uncertain band {thr/2:.2f} to {thr*2:.2f})")

# ---------------------------------------------------------------- report
def case_verdict(results):
    flags = [r["flag"] for r in results.values()]
    if not flags: return "none", "No checks have been run yet."
    if "flagged" in flags: return "flagged", "FLAGGED: at least one check found signs of manipulation."
    if "uncertain" in flags: return "uncertain", "INCONCLUSIVE: at least one check could not decide."
    return "clear", "NO MANIPULATION DETECTED by the checks that were run. This is not proof that the file is genuine."

def build_pdf(results):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
    buf = io.BytesIO(); doc = SimpleDocTemplate(buf, pagesize=A4, title="Forgery check report")
    ss = getSampleStyleSheet(); small = ss["BodyText"].clone("small"); small.fontSize = 8; small.leading = 10
    story = [Paragraph("Forgery Check Report", ss["Title"]),
             Paragraph("Generated: " + datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), ss["BodyText"]), Spacer(1, 10)]
    _, text = case_verdict(results)
    story += [Paragraph("Case verdict", ss["Heading2"]), Paragraph(text, ss["BodyText"]), Spacer(1, 8)]
    rows = [["Check", "File and SHA-256 fingerprint", "Result"]]
    for r in results.values():
        rows.append([r["module"], Paragraph(f"{r.get('file', '-')}<br/>{r.get('sha', '-')}", small),
                     Paragraph(f"{r['label']}<br/>{r['pct_text']}<br/>{r['detail']}", small)])
    tbl = Table(rows, colWidths=[60, 220, 220])
    tbl.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [tbl, Spacer(1, 10)]
    for r in results.values():
        if r.get("picture_png"):
            story += [Paragraph("Face check: the face picture that the model analysed", ss["Heading3"]),
                      RLImage(io.BytesIO(r["picture_png"]), width=200, height=200), Spacer(1, 8)]
    story += [Paragraph("Limits of these checks", ss["Heading2"])]
    for m in results: story.append(Paragraph(f"<b>{m}:</b> {LIMITS[m]}", small))
    story += [Spacer(1, 6), Paragraph("The SHA-256 value is a fingerprint of the exact file that was checked. If even one byte of the file "
                                      "changes, the fingerprint changes. These results are evidence, not legal proof.", small)]
    doc.build(story); return buf.getvalue()

# ---------------------------------------------------------------- robustness tests
def face_variants(arr):
    rg = np.random.default_rng(0)
    ok, enc = cv2.imencode(".jpg", np.ascontiguousarray(arr[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 50])
    small = cv2.resize(arr, (128, 128), interpolation=cv2.INTER_AREA)
    return [("Original", arr), ("JPEG quality 50", np.ascontiguousarray(cv2.imdecode(enc, 1)[..., ::-1])),
            ("Half resolution", cv2.resize(small, (256, 256), interpolation=cv2.INTER_LINEAR)),
            ("Blurred", cv2.GaussianBlur(arr, (0, 0), 1.5)),
            ("Added noise", np.clip(arr + rg.normal(0, 6, arr.shape), 0, 255).astype(np.uint8))]

def voice_variants(x):
    from scipy.signal import resample_poly
    rg = np.random.default_rng(0); pw = float(np.mean(x ** 2)) + 1e-12
    return [("Original", x), ("Background noise (20 dB)", x + rg.normal(0, np.sqrt(pw / 100), len(x)).astype(np.float32)),
            ("Much quieter (x0.3)", x * 0.3),
            ("Phone quality (8 kHz)", resample_poly(resample_poly(x, 1, 2), 2, 1).astype(np.float32)[:len(x)])]

def signature_variants(q):
    rg = np.random.default_rng(0); M = cv2.getRotationMatrix2D((SIG_W / 2, SIG_H / 2), 4, 1.0)
    return [("Original", q), ("Blurred", cv2.GaussianBlur(q, (0, 0), 1.2)),
            ("Rotated 4 degrees", cv2.warpAffine(q, M, (SIG_W, SIG_H), borderValue=int(np.median(q)))),
            ("Added noise", np.clip(q + rg.normal(0, 8, q.shape), 0, 255).astype(np.uint8))]

# ---------------------------------------------------------------- look and feel
THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=DM+Sans:wght@400;500;600&display=swap');
:root{--paper:#F4F0E6;--ink:#101010;--blue:#1F3BFF;--yellow:#FFD84D;--red:#FF4B2B}
html,body,[data-testid="stApp"],[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--paper)!important;color:var(--ink);font-family:'DM Sans',sans-serif}
header[data-testid="stHeader"],#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none!important}
.block-container{max-width:100%!important;padding:0 0 4rem!important}
[data-testid="stImage"] img{border-radius:0!important;border:3px solid var(--ink)}
h1,h2,h3,h4{font-family:'Syne',sans-serif!important;font-weight:800!important;color:var(--ink)!important}
p,li,label,span,div{font-family:'DM Sans',sans-serif}
[data-testid="stTabs"]{padding:0 56px}
[data-baseweb="tab-list"]{gap:2rem;border-bottom:3px solid var(--ink)!important}
button[data-baseweb="tab"]{background:transparent!important;padding:.9rem 0!important}
button[data-baseweb="tab"] p{font-family:'Syne',sans-serif;font-weight:700;font-size:.95rem;text-transform:uppercase;letter-spacing:.06em}
[data-baseweb="tab-highlight"]{background:var(--red)!important;height:5px!important}
[data-baseweb="tab-border"]{display:none}
.stButton>button,.stDownloadButton>button{background:var(--yellow)!important;color:var(--ink)!important;border:3px solid var(--ink)!important;border-radius:0!important;box-shadow:5px 5px 0 var(--ink);padding:.7rem 1.4rem;transition:transform .08s,box-shadow .08s}
.stButton>button p,.stDownloadButton>button p{font-family:'Syne',sans-serif;font-weight:800;text-transform:uppercase;letter-spacing:.04em;color:var(--ink)!important}
.stButton>button:hover,.stDownloadButton>button:hover{transform:translate(2px,2px);box-shadow:3px 3px 0 var(--ink);background:var(--yellow)!important;border-color:var(--ink)!important}
[data-testid="stFileUploaderDropzone"]{background:#fff9ec!important;border:3px dashed var(--ink)!important;border-radius:0!important}
[data-testid="stFileUploaderDropzone"] button{background:var(--paper)!important;border:3px solid var(--ink)!important;border-radius:0!important;box-shadow:none}
[data-testid="stFileUploaderDropzone"] button p{color:var(--ink)!important}
[data-testid="stAlert"]{border-radius:0!important;border:3px solid var(--ink)}
[data-testid="stSlider"] [role="slider"]{background:var(--red)!important;border:2px solid var(--ink)}
[data-testid="stTable"] table{font-size:.92rem}
[data-testid="stTable"] th{font-family:'Syne',sans-serif;font-weight:800;border-bottom:3px solid var(--ink)!important}
.strip{display:grid;grid-template-columns:repeat(3,1fr);border-bottom:3px solid var(--ink);margin:-1rem 0 1.5rem}
.tile{padding:1.4rem 56px 1.3rem;border-right:3px solid var(--ink)}.tile:last-child{border-right:0}
.tile.hot{background:var(--red);color:var(--paper)}
.tile .k{font-family:'Syne',sans-serif;font-weight:700;font-size:.8rem;letter-spacing:.12em;text-transform:uppercase}
.tile .n{font-family:'Syne',sans-serif;font-weight:800;font-size:2rem;line-height:1.1;letter-spacing:-.01em;margin-top:.4rem}
.tile .d{font-size:.9rem}
.step{font-family:'Syne',sans-serif;font-weight:700;font-size:.8rem;letter-spacing:.12em;text-transform:uppercase;margin:1.4rem 0 .4rem}
.hint{opacity:.75;font-size:.98rem}
.verdict{position:relative;background:#fffaf0;border:3px solid var(--ink);box-shadow:8px 8px 0 var(--ink);padding:1.4rem 1.5rem 1.2rem;margin:1.4rem 8px 1.6rem 0}
.verdict .vlabel{font-family:'Syne',sans-serif;font-weight:700;font-size:.85rem;letter-spacing:.1em;text-transform:uppercase}
.verdict .vnum{font-family:'DM Sans',sans-serif;font-weight:600;font-size:5.2rem;line-height:1;letter-spacing:-.02em;margin:.7rem 0 0;font-variant-numeric:tabular-nums}
.verdict .vnum span{font-size:2.1rem;font-weight:400}
.verdict .vwhat{font-size:1.05rem;margin:.3rem 0 .9rem}
.verdict .meter{height:16px;border:3px solid var(--ink);background:var(--paper)}
.verdict .meter i{display:block;height:10px;background:var(--red)}
.verdict .vtext{font-family:'Syne',sans-serif;font-weight:700;font-size:1.25rem;margin-top:1rem}
.verdict .vdetail{font-size:.84rem;opacity:.75;margin-top:.6rem}
.verdict.blue .meter i{background:var(--blue)}.verdict.yellow .meter i{background:var(--yellow)}
.stamp{position:absolute;right:1.1rem;top:1.1rem;transform:rotate(-6deg);border:3px solid currentColor;padding:.2rem .7rem;font-family:'Syne',sans-serif;font-weight:800;font-size:1.25rem;letter-spacing:.08em;text-transform:uppercase;animation:stampin .5s cubic-bezier(.2,1.5,.4,1) both;background:#fffaf0}
.stamp.red{color:var(--red)}.stamp.blue{color:var(--blue)}.stamp.yellow{color:var(--ink);background:var(--yellow);border-color:var(--ink)}
@keyframes stampin{0%{transform:rotate(-20deg) scale(2.2);opacity:0}60%{opacity:1}100%{transform:rotate(-6deg) scale(1);opacity:1}}
@media (prefers-reduced-motion:reduce){.stamp{animation:none}}
@media (max-width:700px){[data-testid="stTabs"]{padding:0 18px}.tile{padding:1rem 18px}.tile .n{font-size:1.15rem}.tile .d{display:none}.verdict .vnum{font-size:4rem}.stamp{position:static;display:inline-block;margin-bottom:.6rem}}
</style>
"""

HERO_HTML = """
<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=DM+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0}
html,body{height:100%;background:#F4F0E6;color:#101010;font-family:'DM Sans',sans-serif;overflow:hidden}
.page{display:flex;flex-direction:column;height:100%}
nav{display:flex;justify-content:space-between;align-items:center;padding:0 56px;height:68px;border-bottom:3px solid #101010;flex:none}
.logo{font-family:'Syne',sans-serif;font-weight:800;font-size:1.5rem;letter-spacing:-.01em}
.nav-r{font-weight:600;font-size:.95rem}
.hero{display:grid;grid-template-columns:1.15fr .85fr;flex:1;min-height:0}
.l{background:#1F3BFF;color:#F4F0E6;padding:36px 56px;border-right:3px solid #101010;display:flex;flex-direction:column;justify-content:center}
h1{font-family:'Syne',sans-serif;font-weight:800;font-size:clamp(3rem,8.4vw,6.4rem);line-height:.92;letter-spacing:-.03em}
h1 em{font-style:normal;color:#FFD84D}
.sub{font-size:1.2rem;line-height:1.5;max-width:30ch;margin-top:1.4rem;color:#dfe3ff}
.btn{align-self:flex-start;margin-top:1.6rem;background:#FFD84D;color:#101010;font-family:'Syne',sans-serif;font-weight:800;text-transform:uppercase;letter-spacing:.04em;padding:.95rem 1.5rem;border:3px solid #101010;box-shadow:6px 6px 0 #101010;cursor:pointer;font-size:1rem;transition:transform .08s,box-shadow .08s}
.btn:hover{transform:translate(3px,3px);box-shadow:3px 3px 0 #101010}
.r{background:#FFD84D;position:relative;min-height:0}
#c{position:absolute;inset:0}
canvas{display:block;width:100%;height:100%}
@media (max-width:700px){nav{padding:0 18px;height:54px}.nav-r{display:none}.hero{grid-template-columns:1fr;grid-template-rows:auto 1fr}.l{padding:22px 18px;border-right:0;border-bottom:3px solid #101010}h1{font-size:3.3rem}.sub{font-size:1rem;margin-top:.8rem}.btn{margin-top:1rem;padding:.7rem 1.1rem;font-size:.9rem}}
</style></head><body>
<div class="page">
<nav><div class="logo">REAL OR MADE</div><div class="nav-r">Voice &middot; Face &middot; Signature</div></nav>
<div class="hero">
  <div class="l">
    <h1 data-r>Real,<br>or <em>made?</em></h1>
    <p class="sub" data-r>Drop in a voice, a face or a signature. Get a verdict, a percentage and a report you can keep.</p>
    <button class="btn" data-r id="go">Check something &rarr;</button>
  </div>
  <div class="r"><div id="c"></div></div>
</div></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/gsap/3.12.5/gsap.min.js"></script>
<script>
(function(){
  document.getElementById('go').addEventListener('click', function(){
    try { var t = window.parent.document.querySelector('[data-testid="stTabs"]'); if (t) t.scrollIntoView({behavior:'smooth', block:'start'}); } catch (e) {}
  });
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var box = document.getElementById('c');
  if (typeof THREE === 'undefined' || typeof gsap === 'undefined') { return; }
  if (!reduce) gsap.from('[data-r]', {y:24, opacity:0, duration:.8, stagger:.12, ease:'power3.out'});

  var renderer = new THREE.WebGLRenderer({antialias:true, alpha:true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio||1, 2));
  box.appendChild(renderer.domElement);
  var scene = new THREE.Scene();
  var camera = new THREE.PerspectiveCamera(32, 1, .1, 50); camera.position.set(0, 0, 11);
  scene.add(new THREE.AmbientLight(0xffffff, 1.0));

  function sheetTexture(kind, n){
    var c = document.createElement('canvas'); c.width = 512; c.height = 672; var g = c.getContext('2d');
    g.fillStyle = '#F4F0E6'; g.fillRect(0, 0, 512, 672);
    g.strokeStyle = '#101010'; g.fillStyle = '#101010'; g.lineWidth = 8; g.strokeRect(4, 4, 504, 664);
    g.fillStyle = '#FF4B2B'; g.fillRect(4, 4, 504, 74);
    g.fillStyle = '#101010'; g.font = '800 30px Arial Black, Arial, sans-serif'; g.fillText('FILE 0' + n, 34, 54);
    g.font = '800 58px Arial Black, Arial, sans-serif'; g.fillText(kind, 34, 170);
    g.lineWidth = 6;
    if (kind === 'VOICE'){ for (var i = 0; i < 24; i++){ var h = 16 + 110 * Math.abs(Math.sin(i * .55) * Math.cos(i * .21)); g.fillRect(40 + i * 18, 360 - h / 2, 10, h); } }
    else if (kind === 'FACE'){ g.beginPath(); g.ellipse(256, 360, 96, 128, 0, 0, 6.283); g.stroke(); g.beginPath(); g.moveTo(256, 200); g.lineTo(256, 520); g.moveTo(96, 360); g.lineTo(416, 360); g.stroke(); }
    else if (kind === 'SIGNATURE'){ g.lineWidth = 8; g.beginPath(); g.moveTo(60, 380); g.bezierCurveTo(120, 260, 170, 480, 210, 350); g.bezierCurveTo(250, 240, 290, 460, 330, 360); g.bezierCurveTo(360, 300, 400, 390, 450, 320); g.stroke(); }
    else { for (var j = 0; j < 6; j++){ g.fillRect(40, 250 + j * 46, 300 + (j * 37) % 120, 8); } }
    g.fillStyle = '#101010'; g.fillRect(40, 590, 432, 6);
    var t = new THREE.CanvasTexture(c); t.anisotropy = 4; return t;
  }
  var base = 1, kinds = ['', 'VOICE', 'FACE', 'SIGNATURE', ''], group = new THREE.Group(), sheets = [];
  var W = 3.0, H = 3.94, shadowMat = new THREE.MeshBasicMaterial({color: 0x101010});
  kinds.forEach(function(k, i){
    var holder = new THREE.Group();
    var sh = new THREE.Mesh(new THREE.PlaneGeometry(W, H), shadowMat); sh.position.set(.14, -.14, -.02); holder.add(sh);
    var m = new THREE.Mesh(new THREE.PlaneGeometry(W, H), new THREE.MeshBasicMaterial({map: sheetTexture(k || 'NOTES', i + 1), side: THREE.DoubleSide}));
    holder.add(m); holder.position.z = i * .08; group.add(holder); sheets.push(holder);
  });
  scene.add(group);

  var st = {p: 0, mx: 0, my: 0, intro: reduce ? 1 : 0}, target = reduce ? .55 : 0;
  if (!reduce) gsap.to(st, {intro: 1, duration: 1.4, ease: 'power3.out', delay: .2});
  window.addEventListener('pointermove', function(e){ st.mx = e.clientX / innerWidth * 2 - 1; st.my = e.clientY / innerHeight * 2 - 1; });

  function resize(){ var w = box.clientWidth, h = box.clientHeight; if (!w || !h) return; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
    var fit = Math.min(w / (h * 1.0), 1.0); base = Math.max(.55, Math.min(1.05, fit * 1.0 + (w < 520 ? .0 : .0))); group.scale.setScalar(base); }
  new ResizeObserver(resize).observe(box); resize();

  function readScroll(){
    try { var fe = window.frameElement; if (!fe) return null; var r = fe.getBoundingClientRect();
          return Math.min(1, Math.max(0, -r.top / (r.height * .6))); } catch (e) { return null; }
  }
  var t0 = performance.now();
  function frame(now){
    if (!reduce){
      var sp = readScroll();
      var want = (sp === null) ? .18 + .12 * Math.sin((now - t0) / 1800) : sp;
      if (Math.abs(want - target) > .002){ target = want; gsap.to(st, {p: target, duration: .8, ease: 'power2.out', overwrite: 'auto'}); }
    } else { st.p = target; }
    var t = (now - t0) / 1000, p = st.p, e = st.intro;
    sheets.forEach(function(m, i){
      var o = i - 2;
      m.position.x = o * 1.1 * p; m.position.y = (-Math.abs(o) * .12 * p) + (1 - e) * 4 * (1 + i * .15);
      m.rotation.z = (o * .2 * p) + Math.sin(i * 1.7) * .03;
      m.position.z = i * .08 + (p * Math.abs(o) * -.1);
    });
    group.scale.setScalar(base * (1 - .2 * p));
    group.rotation.y = reduce ? -.25 : (Math.sin(t * .45) * .18 + st.mx * .35 - .2);
    group.rotation.x = reduce ? .1 : (.12 + st.my * .18);
    renderer.render(scene, camera);
    if (!reduce) requestAnimationFrame(frame);
  }
  if (reduce){ frame(performance.now()); } else { requestAnimationFrame(frame); }
})();
</script></body></html>
"""

# ---------------------------------------------------------------- user interface
STAMPS = {"flagged": ("Flagged", "red"), "clear": ("Clear", "blue"), "uncertain": ("Inconclusive", "yellow")}
WHAT = {"Voice": "chance the voice is AI-cloned", "Face": "chance the face is AI-generated", "Signature": "forgery suspicion, out of 100"}
def esc(x): return html.escape(str(x))

def verdict_html(res):
    word, col = STAMPS[res["flag"]]; pct = int(round(min(max(res["pct"], 0), 100)))
    return (f'<div class="verdict {col}"><div class="stamp {col}">{word}</div>'
            f'<div class="vlabel">{esc(res["module"])} check</div>'
            f'<div class="vnum">{pct}<span>%</span></div>'
            f'<div class="vwhat">{esc(WHAT[res["module"]])}</div>'
            f'<div class="meter"><i style="width:{pct}%"></i></div>'
            f'<div class="vtext">{esc(res["label"])}</div>'
            f'<div class="vdetail">{esc(res["detail"])}</div></div>')

def show(res):
    if "error" in res: st.error(res["error"]); return
    st.markdown(verdict_html(res), unsafe_allow_html=True)

def waiting(text="The verdict will appear here."):
    st.markdown(f'<div class="verdict" style="opacity:.6;box-shadow:none;border-style:dashed"><div class="vlabel">Result</div><div class="vtext">{esc(text)}</div></div>', unsafe_allow_html=True)

def keep(module, res, raw, name):
    res = dict(res); res["file"] = name; res["sha"] = sha256(raw); st.session_state.results[module] = res

def saved(module, raw_sha):
    r = st.session_state.results.get(module)
    return r if r and r.get("sha") == raw_sha else None

def step(n, text): st.markdown(f'<div class="step">{n} &middot; {esc(text)}</div>', unsafe_allow_html=True)

def embed_hero():
    """Show the animated 3D header. Newer Streamlit uses st.iframe; older versions use components.html."""
    if hasattr(st, "iframe"): st.iframe(HERO_HTML, height=640)
    else:
        import streamlit.components.v1 as components
        components.html(HERO_HTML, height=640)

def main():
    st.set_page_config(page_title="Forgery Detector", page_icon="🔍", layout="wide")
    st.markdown(THEME_CSS, unsafe_allow_html=True)
    embed_hero()
    st.markdown('<div class="strip"><div class="tile"><div class="k">Voice</div><div class="n">Real or cloned?</div><div class="d">Is the speaker a real person or an AI-cloned voice?</div></div>'
                '<div class="tile hot"><div class="k">Face</div><div class="n">Real or generated?</div><div class="d">Is the face a real photo or AI-generated?</div></div>'
                '<div class="tile"><div class="k">Signature</div><div class="n">Genuine or forged?</div><div class="d">Does it match the genuine signature?</div></div></div>', unsafe_allow_html=True)
    if "results" not in st.session_state: st.session_state.results = {}
    if "inputs" not in st.session_state: st.session_state.inputs = {}
    tabs = st.tabs(["Voice", "Face", "Signature", "Case file", "Robustness lab", "Limits"])

    with tabs[0]:
        L, R = st.columns([5, 6], gap="large")
        with L:
            step(1, "Evidence"); st.markdown('<p class="hint">A voice clip: WAV, MP3, FLAC or OGG, at least 1 second.</p>', unsafe_allow_html=True)
            f = st.file_uploader("Voice clip", type=["wav", "mp3", "flac", "ogg"], key="voice_up", label_visibility="collapsed")
            go = False
            if f: raw = f.getvalue(); st.audio(raw); step(2, "Examine"); go = st.button("Check this voice", key="voice_go")
        with R:
            if f and go:
                try:
                    x = read_audio(raw); res = voice_check_array(x)
                    if "error" not in res: keep("Voice", res, raw, f.name); st.session_state.inputs["Voice"] = x
                    show(res)
                except Exception as e: st.error(f"Could not read or check this audio file: {e}")
            elif f and saved("Voice", sha256(raw)): show(saved("Voice", sha256(raw)))
            else: waiting()

    with tabs[1]:
        L, R = st.columns([5, 6], gap="large")
        with L:
            step(1, "Evidence"); st.markdown('<p class="hint">A clear, front-facing photo of one person.</p>', unsafe_allow_html=True)
            f = st.file_uploader("Face photo", type=["jpg", "jpeg", "png", "bmp", "webp"], key="face_up", label_visibility="collapsed")
            go = False
            if f: raw = f.getvalue(); step(2, "Examine"); go = st.button("Check this face", key="face_go")
        with R:
            if f and go:
                try:
                    crop, note = prepare_face(raw); res = face_check_array(crop)
                    ok, png = cv2.imencode(".png", np.ascontiguousarray(crop[..., ::-1])); res["picture_png"] = png.tobytes()
                    keep("Face", res, raw, f.name); st.session_state.inputs["Face"] = crop
                    show(res)
                    if note: st.warning(note)
                    st.image(crop, caption="The face picture the model analysed", width=220)
                except Exception as e: st.error(f"Could not check this photo: {e}")
            elif f and saved("Face", sha256(raw)): show(saved("Face", sha256(raw)))
            else: waiting()

    with tabs[2]:
        L, R = st.columns([5, 6], gap="large")
        with L:
            step(1, "Genuine signatures"); st.markdown('<p class="hint">Upload 1 to 3 signatures you know are real.</p>', unsafe_allow_html=True)
            refs_up = st.file_uploader("Genuine reference signature(s)", type=["png", "jpg", "jpeg", "bmp", "webp"], accept_multiple_files=True, key="sig_ref", label_visibility="collapsed")
            step(2, "Signature to test"); st.markdown('<p class="hint">For a signature on a document, upload the photo and use the sliders to box in just the signature.</p>', unsafe_allow_html=True)
            q_up = st.file_uploader("Signature to check", type=["png", "jpg", "jpeg", "bmp", "webp"], key="sig_q", label_visibility="collapsed")
            go = False
            if q_up:
                qim = ImageOps.exif_transpose(Image.open(io.BytesIO(q_up.getvalue()))); c = st.columns(4)
                l = c[0].slider("Left %", 0, 90, 0); r = c[1].slider("Right %", 10, 100, 100)
                t = c[2].slider("Top %", 0, 90, 0); b = c[3].slider("Bottom %", 10, 100, 100)
                box = (l / 100, t / 100, max(r, l + 5) / 100, max(b, t + 5) / 100)
                qarr = prep_signature(qim, box); st.image(qarr, caption="What the model will see", width=280)
                go = st.button("Check this signature", key="sig_go")
        with R:
            if q_up and go:
                if not refs_up: st.warning("Please upload at least one genuine reference signature.")
                else:
                    try:
                        refs = [prep_signature(ImageOps.exif_transpose(Image.open(io.BytesIO(x.getvalue())))) for x in refs_up[:3]]
                        res = signature_check_arrays(refs, qarr); keep("Signature", res, q_up.getvalue(), q_up.name)
                        st.session_state.inputs["Signature"] = (refs, qarr); show(res)
                    except Exception as e: st.error(f"Could not check this signature: {e}")
            elif q_up and saved("Signature", sha256(q_up.getvalue())): show(saved("Signature", sha256(q_up.getvalue())))
            else: waiting()

    with tabs[3]:
        res = st.session_state.results; kind, text = case_verdict(res)
        word, col = {"flagged": ("Flagged", "red"), "clear": ("Clear", "blue"), "uncertain": ("Inconclusive", "yellow"), "none": ("Empty", "yellow")}[kind]
        st.markdown(f'<div class="verdict {col}"><div class="stamp {col}">{word}</div><div class="vlabel">Case verdict</div>'
                    f'<div class="vtext" style="max-width:34ch">{esc(text)}</div></div>', unsafe_allow_html=True)
        if res:
            st.table([{"Check": r["module"], "File": r.get("file", "-"), "Result": r["label"], "Score": r["pct_text"],
                       "SHA-256 (first 16)": r.get("sha", "-")[:16]} for r in res.values()])
            try: st.download_button("Download PDF report", data=build_pdf(res), file_name="forgery_report.pdf", mime="application/pdf")
            except Exception as e: st.error(f"Could not build the PDF: {e}")
            if st.button("Clear case file"): st.session_state.results = {}; st.session_state.inputs = {}; st.rerun()
        else: st.markdown('<p class="hint">Run a check in the Voice, Face or Signature tab and it will be filed here.</p>', unsafe_allow_html=True)

    with tabs[4]:
        st.markdown('<p class="hint">Re-checks the same evidence after everyday damage (compression, noise, blur) to show whether the verdict holds.</p>', unsafe_allow_html=True)
        inp = st.session_state.inputs
        if not inp: st.markdown('<p class="hint">Run a check first, then come back here.</p>', unsafe_allow_html=True)
        for module in ("Voice", "Face", "Signature"):
            if module in inp and st.button(f"Stress-test the {module.lower()} result", key=f"rob_{module}"):
                with st.spinner("Running the tests..."):
                    rows = []
                    if module == "Voice": variants = voice_variants(inp["Voice"]); fn = voice_check_array
                    elif module == "Face": variants = face_variants(inp["Face"]); fn = face_check_array
                    else:
                        refs, q = inp["Signature"]; variants = signature_variants(q); fn = lambda v, refs=refs: signature_check_arrays(refs, v)
                    for name, v in variants:
                        rr = fn(v); rows.append({"Test": name, "Result": rr.get("label", rr.get("error")), "Score": rr.get("pct_text", "-")})
                    st.table(rows); same = sum(r["Result"] == rows[0]["Result"] for r in rows)
                    st.write(f"The result stayed the same in **{same} of {len(rows)}** tests.")

    with tabs[5]:
        for m, t in LIMITS.items(): st.markdown(f"**{m}.** {t}")
        st.markdown("**Overall.** These are statistical detectors. A clear result does not prove a file is genuine, and a flag "
                    "does not prove it is forged. Use the percentages as one piece of evidence.")

if __name__ == "__main__":
    main()
