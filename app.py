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

# GenAI (Gemini)
def genai_enabled() -> bool:
    return bool(os.getenv("GEMINI_API_KEY", "").strip())

def genai_explain(pred_label: str, results_df: pd.DataFrame) -> str:
    """
    Turns Top-5 similarity results into a customer-friendly explanation + recommendation.
    If GEMINI_API_KEY is not set, returns a safe fallback message.
    """
    if not genai_enabled():
        return "*(GenAI disabled — no `GEMINI_API_KEY` set in Space Secrets.)*"

    try:
        from google import genai
    except Exception as e:
        return f"*(GenAI disabled — google-genai not available: {type(e).__name__})*"

    api_key = os.getenv("GEMINI_API_KEY").strip()
    client = genai.Client(api_key=api_key)

    # Build compact Top-5 lines (Gemini reads text better than raw JSON)
    lines = []
    for i, (_, r) in enumerate(results_df.iterrows(), start=1):
        title = str(r.get("Product_Title", "") or "")
        brand = str(r.get("Brand", "UNKNOWN") or "UNKNOWN")
        score = float(r.get("similarity_score", 0.0))
        lines.append(f"{i}. Title={title} | Brand={brand} | Score={score:.3f}")
    top5_lines = "\n".join(lines)

    prompt = f"""
You are an AI shopping assistant for Singink.

Context:
- The user uploaded a product image.
- Our visual model predicted the category: {pred_label}.
- We retrieved Top-5 visually similar Singink items with similarity scores (0 to 1).

Rules:
- Do NOT guess brand if Brand is UNKNOWN.
- Keep titles short (max 60 chars).
- Output MUST be clean markdown.

Top-5 results:
{top5_lines}

Write:
1) 1-2 sentences explaining what the results mean.
2) Recommend the best 1 item and why (use score + title clues).
3) Ask up to 2 follow-up questions to confirm compatibility.
4) Add 1 caution note about verifying model compatibility.
"""

    try:
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        text = (resp.text or "").strip()
        return text if text else "*(GenAI returned empty response.)*"
    except Exception as e:
        return f"*(GenAI error: {type(e).__name__}: {e})*"

# load artifacts
device = "cuda" if torch.cuda.is_available() else "cpu"

# label_map.json expected format (current):
# { "clip_classes": ["Printer", "Ink", "Toner"] }
label_map_path = os.path.join(ARTIFACT_DIR, "label_map.json")
if not os.path.exists(label_map_path):
    raise FileNotFoundError(f"Missing: {label_map_path}")

with open(label_map_path, "r", encoding="utf-8") as f:
    meta = json.load(f)

if "clip_classes" not in meta:
    raise ValueError("label_map.json must contain key: 'clip_classes'")

clip_classes = meta["clip_classes"]
if not isinstance(clip_classes, list) or len(clip_classes) < 2:
    raise ValueError("label_map.json 'clip_classes' must be a list with >=2 classes")

# load fine-tuned CLIP model
ft_model, preprocess = clip.load("ViT-B/32", device=device)
ft_model_path = os.path.join(ARTIFACT_DIR, "clip_vitb32_ft_model.pt")
if not os.path.exists(ft_model_path):
    raise FileNotFoundError(f"Missing: {ft_model_path}")

ft_model.load_state_dict(torch.load(ft_model_path, map_location=device))
ft_model.eval()

# load classification head
head_path = os.path.join(ARTIFACT_DIR, "clip_vitb32_ft_head.pt")
if not os.path.exists(head_path):
    raise FileNotFoundError(f"Missing: {head_path}")

clip_head = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(ft_model.visual.output_dim, len(clip_classes))
).to(device)

clip_head.load_state_dict(torch.load(head_path, map_location=device))
clip_head.eval()

# load catalog embeddings + index
index_path = os.path.join(ARTIFACT_DIR, "singink_catalog_index.csv")
emb_path = os.path.join(ARTIFACT_DIR, "singink_catalog_embeddings.npy")

if not os.path.exists(index_path):
    raise FileNotFoundError(f"Missing: {index_path}")
if not os.path.exists(emb_path):
    raise FileNotFoundError(f"Missing: {emb_path}")

catalog_df = pd.read_csv(index_path)
catalog_embs = np.load(emb_path)

if len(catalog_df) != len(catalog_embs):
    raise ValueError(
        f"Catalog mismatch: index rows={len(catalog_df)} vs embeddings={len(catalog_embs)}"
    )

# rebuild catalog image paths to local folder
def local_img_path(p):
    fname = os.path.basename(str(p))
    return os.path.join(SINGINK_IMG_DIR, fname)

if "image_path" in catalog_df.columns:
    catalog_df["image_path"] = catalog_df["image_path"].apply(local_img_path)
else:
    # if your CSV uses different column name, change here
    raise ValueError("singink_catalog_index.csv must contain an 'image_path' column")

# infering functions
def encode_single_image_pil(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB")
    x = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = ft_model.encode_image(x).float()
        emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.cpu().numpy().flatten()

def classify_pil(img: Image.Image) -> str:
    img = img.convert("RGB")
    x = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        feats = ft_model.encode_image(x).float()
        logits = clip_head(feats)
        pred_id = int(torch.argmax(logits, dim=1).item())
    return clip_classes[pred_id]

def search_topk(img: Image.Image, top_k: int = 5) -> pd.DataFrame:
    q_emb = encode_single_image_pil(img)
    scores = cosine_similarity(q_emb.reshape(1, -1), catalog_embs)[0]
    ranked = np.argsort(scores)[::-1][:top_k]
    rows = catalog_df.iloc[ranked].copy()
    rows["similarity_score"] = scores[ranked]
    return rows

# gradio handler
def run_search(img: Image.Image):
    if img is None:
        return None, "No image uploaded.", [], "*(No GenAI output.)*"

    pred = classify_pil(img)
    results = search_topk(img, top_k=5)

    cards = []
    for _, r in results.iterrows():
        p = str(r.get("image_path", ""))
        title = str(r.get("Product_Title", ""))
        score = float(r.get("similarity_score", 0.0))

        # use product image if exists, else placeholder
        if p and os.path.exists(p):
            prod_img = Image.open(p).convert("RGB")
        else:
            prod_img = Image.new("RGB", (256, 256), (30, 30, 30))

        cards.append((prod_img, f"{title}\nScore: {score:.3f}"))

    ai_text = genai_explain(pred, results)
    return img, f"Predicted Category: {pred}", cards, ai_text

# gradio ui
demo = gr.Interface(
    fn=run_search,
    inputs=gr.Image(type="pil", label="Upload / Paste an image"),
    outputs=[
        gr.Image(label="Query Image"),
        gr.Textbox(label="Prediction"),
        gr.Gallery(label="Top-5 Similar Singink Products", columns=5, height=260),
        gr.Markdown(label="GenAI Explanation / Recommendation"),
    ],
    title="Singink SM4 — Visual Similarity Search (Fine-tuned CLIP) + GenAI",
    description=(
        "Upload/paste an image → predict category → retrieve Top-5 similar Singink products using CLIP embeddings. "
        "If `GEMINI_API_KEY` is set in Space Secrets, GenAI will generate an explanation + recommendation."
    ),
    allow_flagging="never",
)

if __name__ == "__main__":
    demo.launch()
