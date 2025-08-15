from fastapi import FastAPI, File, UploadFile
from fastapi.responses import Response, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import io
from PIL import Image
import numpy as np
import onnxruntime as ort

app = FastAPI(title="BG Remover (U^2-Net - ONNX)")

# Allow local dev front-ends
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load ONNX model once on startup (expects a U2Net-style salient object model)
# Place your model at ./models/u2net.onnx
session = None
input_name = None
input_size = (320, 320)

def load_model():
    global session, input_name
    model_path = "models/u2net.onnx"
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    try:
        session = ort.InferenceSession(model_path, providers=providers)
    except Exception:
        # Fallback to CPU only if CUDA not available
        session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

def preprocess(img: Image.Image):
    # Convert to RGB, resize to model input, normalize to [0,1], CHW
    img = img.convert("RGB")
    arr = np.array(img)
    h0, w0 = arr.shape[:2]
    img_resized = Image.fromarray(arr).resize(input_size, Image.BILINEAR)
    arr_resized = np.array(img_resized).astype(np.float32) / 255.0
    # Normalize per-channel (optional: ImageNet-style). U2Net typically fine with [0,1].
    chw = np.transpose(arr_resized, (2, 0, 1))[np.newaxis, ...]  # NCHW
    return chw, (w0, h0)

def postprocess(mask_small: np.ndarray, orig_size):
    # mask_small: (1,1,H,W) or (1,H,W)
    if mask_small.ndim == 4:
        mask_small = mask_small[0,0,:,:]
    elif mask_small.ndim == 3:
        mask_small = mask_small[0,:,:]
    mask_small = (mask_small - mask_small.min()) / (mask_small.max() - mask_small.min() + 1e-8)
    mask_img = Image.fromarray((mask_small * 255).astype(np.uint8)).resize(orig_size, Image.BILINEAR)
    return mask_img

@app.on_event("startup")
def _startup():
    load_model()

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
      <head><title>BG Remover</title></head>
      <body style="font-family: system-ui; max-width: 720px; margin: 2rem auto;">
        <h1>Background Remover (U<sup>2</sup>-Net • ONNX)</h1>
        <p>POST an image to <code>/remove-bg</code> as <code>file</code> (multipart/form-data). Returns a PNG with transparency.</p>
        <form id="f">
            <input type="file" name="file" accept="image/*" />
            <button type="submit">Remove Background</button>
        </form>
        <div id="out" style="margin-top: 1rem;"></div>
        <script>
        const f = document.getElementById('f');
        const out = document.getElementById('out');
        f.addEventListener('submit', async (e) => {
            e.preventDefault();
            const formData = new FormData(f);
            const res = await fetch('/remove-bg', { method: 'POST', body: formData });
            if (!res.ok) { out.textContent = 'Error: ' + res.statusText; return; }
            const blob = await res.blob();
            const url = URL.createObjectURL(blob);
            out.innerHTML = '<img style="max-width: 100%;" src="'+url+'" />';
        });
        </script>
      </body>
    </html>
    """

@app.post("/remove-bg")
async def remove_bg(file: UploadFile = File(...)):
    # Read image
    data = await file.read()
    img = Image.open(io.BytesIO(data))
    x, orig_size = preprocess(img)

    # Run inference
    pred = session.run(None, {input_name: x})[0]  # take first output
    mask = postprocess(pred, orig_size)  # PIL L-mode

    # Compose RGBA: keep subject (mask) and make background transparent
    img_rgba = img.convert("RGBA")
    alpha = np.array(mask)
    # Optional: threshold or keep soft alpha
    # soft alpha works better for hair/edges
    img_arr = np.array(img_rgba)
    img_arr[:, :, 3] = alpha  # set alpha channel
    out_img = Image.fromarray(img_arr, mode="RGBA")

    # Return as PNG
    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")
