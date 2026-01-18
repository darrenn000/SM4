import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

import gradio as gr
from sklearn.metrics.pairwise import cosine_similarity
import clip

# paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(BASE_DIR, "sm4_artifacts")
SINGINK_IMG_DIR = os.path.join(BASE_DIR, "singink-images", "images")

# load artifacts
device = "cuda" if torch.cuda.is_available() else "cpu"

with open(os.path.join(ARTIFACT_DIR, "label_map.json"), "r", encoding="utf-8") as f:
    meta = json.load(f)
clip_classes = meta["clip_classes"]

ft_model, preprocess = clip.load("ViT-B/32", device=device)
ft_model.load_state_dict(torch.load(os.path.join(ARTIFACT_DIR, "clip_vitb32_ft_model.pt"), map_location=device))
ft_model.eval()

clip_head = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(ft_model.visual.output_dim, len(clip_classes))
).to(device)
clip_head.load_state_dict(torch.load(os.path.join(ARTIFACT_DIR, "clip_vitb32_ft_head.pt"), map_location=device))
clip_head.eval()

catalog_df = pd.read_csv(os.path.join(ARTIFACT_DIR, "singink_catalog_index.csv"))
catalog_embs = np.load(os.path.join(ARTIFACT_DIR, "singink_catalog_embeddings.npy"))

# Rebuild catalog image paths to local folder
def local_img_path(p):
    fname = os.path.basename(str(p))
    return os.path.join(SINGINK_IMG_DIR, fname)

catalog_df["image_path"] = catalog_df["image_path"].apply(local_img_path)

# functions for images
def encode_single_image_pil(img: Image.Image):
    img = img.convert("RGB")
    x = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = ft_model.encode_image(x).float()
        emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.cpu().numpy().flatten()

def classify_pil(img: Image.Image):
    img = img.convert("RGB")
    x = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = clip_head(ft_model.encode_image(x))
    return clip_classes[int(torch.argmax(logits).item())]

def search_topk(img: Image.Image, top_k=5):
    q_emb = encode_single_image_pil(img)
    scores = cosine_similarity(q_emb.reshape(1, -1), catalog_embs)[0]
    ranked = np.argsort(scores)[::-1][:top_k]

    rows = catalog_df.iloc[ranked].copy()
    rows["similarity_score"] = scores[ranked]
    return rows

# gradio handler
def run_search(img):
    if img is None:
        return None, "No image", []

    pred = classify_pil(img)
    results = search_topk(img, top_k=5)

    cards = []
    for _, r in results.iterrows():
        p = r["image_path"]
        title = str(r.get("Product_Title", ""))
        score = float(r["similarity_score"])

        # use the product image if exists, else show blank
        if os.path.exists(p):
            prod_img = Image.open(p).convert("RGB")
        else:
            prod_img = Image.new("RGB", (256, 256), (30, 30, 30))

        cards.append((prod_img, f"{title}\nScore: {score:.3f}"))

    return img, f"Predicted Category: {pred}", cards

# gradio UI
demo = gr.Interface(
    fn=run_search,
    inputs=gr.Image(type="pil", label="Upload / Paste an image"),
    outputs=[
        gr.Image(label="Query Image"),
        gr.Textbox(label="Prediction"),
        gr.Gallery(label="Top-5 Similar Singink Products", columns=5, height=260),
    ],
    title="Singink SM4 — Visual Similarity Search (Fine-tuned CLIP)",
    description="Upload/paste an image → predict category → retrieve top-5 similar Singink products using CLIP embeddings."
)

if __name__ == "__main__":
    demo.launch()
