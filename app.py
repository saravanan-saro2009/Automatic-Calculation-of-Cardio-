import numpy as np, torch, streamlit as st, torchxrayvision as xrv
import matplotlib.pyplot as plt
from PIL import Image

@st.cache_resource
def load():
    return xrv.baseline_models.chestx_det.PSPNet().eval()

st.title("Cardiothoracic Ratio from Chest X-Ray")
st.caption("College project demo, not for medical diagnosis.")
file = st.file_uploader("Upload a PA chest X-ray", type=["jpg", "jpeg", "png"])

if file:
    img = np.array(Image.open(file).convert("L"))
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
