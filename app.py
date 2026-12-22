import cv2
import numpy as np, torch, streamlit as st, torchxrayvision as xrv
import matplotlib.pyplot as plt
from PIL import Image

IMG = 512


def crop_black(img):
    foreground = np.any(img > 15, axis=2)
    rows, cols = np.where(foreground)
    if not rows.size:
        return img
    return img[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def vessel_map(img):
    img = crop_black(img)
    rgb = cv2.resize(img, (IMG * 2, IMG * 2))
    g = rgb[:, :, 1]
    fov = (rgb.max(axis=2) > 15).astype(np.uint8)
    fov = cv2.erode(fov, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    g = cv2.GaussianBlur(g, (5, 5), 0)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    bh = cv2.morphologyEx(
        g,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
    )
    bh = bh * fov
    vals = bh[fov > 0]
    t = np.percentile(vals, 88) if vals.size else 12
    _, m = cv2.threshold(bh, max(t, 8), 255, cv2.THRESH_BINARY)
    _, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.where(stats[:, cv2.CC_STAT_AREA] >= 120)[0]
    keep = keep[keep != 0]
    return np.isin(lab, keep).astype(np.uint8) * 255


@st.cache_resource
def load():
    return xrv.baseline_models.chestx_det.PSPNet().eval()

st.title("Cardiothoracic Ratio from Chest X-Ray")
st.caption("College project demo, not for medical diagnosis.")
file = st.file_uploader("Upload a PA chest X-ray", type=["jpg", "jpeg", "png"])

if file:
    source_img = np.array(Image.open(file).convert("RGB"))
    vessels = vessel_map(source_img)
    img = np.array(Image.fromarray(source_img).convert("L"))
    h, w = img.shape
    s = max(h, w)
    img = np.pad(img, (((s-h)//2, s-h-(s-h)//2), ((s-w)//2, s-w-(s-w)//2)))
    x = xrv.datasets.normalize(img, 255)[None]
    x = torch.from_numpy(xrv.datasets.XRayResizer(512)(x)).float()

    model = load()
    with torch.no_grad():
        out = torch.sigmoid(model(x[None]))[0]

    def mask(n): return out[model.targets.index(n)].numpy() > 0.5
    def width(m):
        c = np.where(m.any(axis=0))[0]
        return c.max() - c.min()

    heart = mask("Heart")
    lungs = mask("Left Lung") | mask("Right Lung")
    if not heart.any() or not lungs.any():
        st.error("Heart or lungs not found. Try a clearer front-view X-ray.")
        st.stop()

    ctr = float(width(heart) / width(lungs))
    st.metric("CTR", f"{ctr:.2f}")
    st.write("Possible cardiomegaly" if ctr > 0.5 else "Normal range")

    from skimage.morphology import convex_hull_image
    thorax = convex_hull_image(heart | lungs)
    st.metric("Heart area / chest area (approx.)", f"{heart.sum() / thorax.sum():.2f}")

    
    fig, ax = plt.subplots()
    ax.imshow(x[0], cmap="gray")
    ax.contour(heart, colors="red")
    ax.contour(lungs, colors="cyan")
    ax.axis("off")
    st.pyplot(fig)
    st.image(vessels, caption="Estimated vessel map", clamp=True)
