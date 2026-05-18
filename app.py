import os
import io
import re
import gc
import json
import base64
import pathlib
import gradio as gr
from PIL import Image
from huggingface_hub import InferenceClient

# ==============================================================================
# SECURITY, AUTHENTICATION & API INITIALIZATION
# ==============================================================================
# Hugging Face Spaces automatically exposes secrets added in Settings as env variables
HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    print("WARNING: HF_TOKEN env variable not found. Serverless API calls might be rate-limited.")

# Initialize the free serverless client targeting Gemma 4
#client = InferenceClient("google/gemma-4-e4b-it", token=HF_TOKEN)
client = InferenceClient("meta-llama/Llama-3.2-11B-Vision-Instruct", token=HF_TOKEN)
# ==============================================================================
# ENVIRONMENT DATA PATH CONFIGURATIONS
# ==============================================================================
# On Hugging Face, your images will live in the root or a local subfolder asset directory 
# instead of /kaggle/input/datasets/...
DATASET_BASE_PATH = "assets" 

GALLERY = [
    {
        "title": "Lady Lilith",
        "artist": "Dante Gabriel Rossetti & Henry Treffry Dunn",
        "local_path": os.path.join(DATASET_BASE_PATH, "lady_lilith.jpg"),
        "source": "The Metropolitan Museum of Art (CC0)"
    },
    {
        "title": "The Lake of Zug",
        "artist": "J.M.W. Turner",
        "local_path": os.path.join(DATASET_BASE_PATH, "lake_of_zug.jpg"),
        "source": "The Metropolitan Museum of Art (CC0)"
    },
    {
        "title": "A Tulip, a Butterfly, and a Beetle",
        "artist": "Barbara Regina Dietzsch",
        "local_path": os.path.join(DATASET_BASE_PATH, "tulip_beetle.jpg"),
        "source": "The Metropolitan Museum of Art (CC0)"
    },
    {
        "title": "Wheat Field with Cypresses",
        "artist": "Vincent van Gogh", "local_path": os.path.join(DATASET_BASE_PATH, "wheat_field.jpg"),
        "source": "The Metropolitan Museum of Art (CC0)"
    },
    {
        "title": "Starry Night",
        "artist": "Vincent van Gogh",
        "local_path": os.path.join(DATASET_BASE_PATH, "starry_night.jpg"),
        "source": "The Metropolitan Museum of Art (CC0)"
    }
]

# ==============================================================================
# PIPELINE UTILITIES & PARSERS
# ==============================================================================
def clean_and_parse_json(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {"error": "No JSON object found in output", "raw_output": text}
    json_str = match.group(0)
    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        try:
            sanitized = re.sub(r',\s*\}', '}', json_str) 
            return json.loads(sanitized)
        except:
            return {"error": f"Invalid JSON syntax: {str(e)}", "raw_output": json_str}

def encode_image_to_base64_url(image_path):
    """Encodes a local image file to a data URL format for the API."""
    with open(image_path, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
        return f"data:image/jpeg;base64,{encoded_string}"

def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

def render_met_grid(gallery_items):
    html = "<div class='met-grid'>"
    for index, item in enumerate(gallery_items):
        img_path = pathlib.Path(item["local_path"]).resolve()
        if img_path.exists():
            img_b64 = encode_image(img_path)
            html += f"""
            <div class='met-card' data-index='{index}'>
                <img src="data:image/jpeg;base64,{img_b64}" />
                <div class='met-overlay'>
                    <div class='met-overlay-title'>{item.get("title", "")}</div>
                    <div class='met-overlay-artist'>{item.get("artist", "")}</div>
                </div>
            </div>
            """
        else:
            html += f"""
            <div class='met-card' data-index='{index}'>
                <div style='display:flex;align-items:center;justify-content:center;height:100%;color:white;font-size:10px;'>Image Missing</div>
            </div>
            """
    html += "</div>"
    return html

# ==============================================================================
# CORE SERVERLESS ANALYSIS PIPELINE
# ==============================================================================
def analyze_artwork_multimodal(item):
    """Executes multi-modal inference using Hugging Face Serverless API."""
    try:
        # Convert local image to base64 Data URL for the Inference Client API
        image_data_url = encode_image_to_base64_url(item["local_path"])
    except Exception as e:
        return json.dumps({"error": f"Failed to process image: {str(e)}"}, indent=2)
    
    prompt_text = (
        "Analyze the provided image as an expert art historian. Determine if you confidently recognize this specific artwork.\n\n"
        "Generate a strictly valid JSON response containing the following keys:\n"
        "1. 'recognized': boolean (true if you confidently recognize the specific painting, false otherwise).\n"
        "2. 'painting_title': string (the exact title of the painting if recognized, otherwise 'I am not sure').\n"
        "3. 'artist': string (the name of the artist if recognized, otherwise 'I am not sure').\n"
        "4. 'visual_interpretation_and_color_composition': string (a deep visual analysis covering composition, lighting, style, brushwork, and color theory used).\n"
        "5. 'possible_emotional_impact': string (the mood, physiological or psychological reaction, and emotive qualities of the piece).\n"
        "6. 'historical_context': string (the relevant art movement, historical era, artistic evolution, and backstory of the creation).\n"
        "7. 'cultural_significance': string (any lasting cultural legacy, modern references, or philosophical value, if any; otherwise 'N/A').\n"
        "Ensure your output is strictly valid JSON only. Do not wrap the JSON block in markdown backticks or include any pre/post commentary."
    )

    try:
        # Perform serverless chat completion request
        response = client.chat_completion(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                        {"type": "text", "text": prompt_text}
                    ]
                }
            ],
            max_tokens=1024,
            temperature=0.7
        )
        result_text = response.choices[0].message.content.strip()
        parsed_result = clean_and_parse_json(result_text)
        return json.dumps(parsed_result, indent=2)
    except Exception as e:
        return json.dumps({"error": f"Inference API Error: {str(e)}"}, indent=2)

def process_and_analyze(image_input, progress=gr.Progress()):
    if image_input is None:
        return ("⚠️ Upload an image first", "N/A", "N/A", "N/A", "N/A", "N/A", "N/A")

    selected_item = None
    for item in GALLERY:
        if item["local_path"] == image_input:
            selected_item = item
            break

    if not selected_item:
        selected_item = {
            "title": "Custom Artwork",
            "artist": "Unknown",
            "local_path": image_input
        }
        
    progress(0.4, "Analyzing artwork via Gemma 4 API...")

    raw = analyze_artwork_multimodal(selected_item)
    data = json.loads(raw)

    # --- Check for API Execution Errors ---
    if "error" in data:
        return (
            "🔴 API Error", 
            data["error"], 
            "Check Space Secrets for HF_TOKEN permissions.", 
            data["error"], 
            "N/A", "N/A", "N/A"
        )

    # --- Standard Successful Output Return ---
    return (
        "🟢 Recognized" if data.get("recognized") else "⚪ Unknown",
        data.get("painting_title", "N/A"),
        data.get("artist", "N/A"),
        data.get("visual_interpretation_and_color_composition", "N/A"),
        data.get("possible_emotional_impact", "N/A"),
        data.get("historical_context", "N/A"),
        data.get("cultural_significance", "N/A"),
    )

# ==============================================================================
# ART MUSEUM COMPANION CHATBOT RULE ROUTER
# ==============================================================================
def art_chatbot_response(message, history):
    msg = message.lower().strip()
    if any(keyword in msg for keyword in ["where can i find", "website", "online gallery", "more artworks like"]):
        return (
            "If you love exploring classical masterpieces online, I highly recommend checking out these open platforms:\n\n"
            "1. **Google Arts & Culture** (https://artsandculture.google.com) - Provides immersive virtual museum walks and high-res imaging.\n"
            "2. **The Met Collection** (https://www.metmuseum.org/art/collection) - Contains immense collections of open-access public domain treasures."
        )
    elif "near me" in msg or "visit art galleries" in msg:
        return (
            "To pinpoint public art galleries right in your neighborhood, your quickest method is checking localized maps indexes. "
            "I recommend checking **Google Maps** or specialized curation tools like **Artsy's Gallery Explorer** to track current active regional exhibitions."
        )
    elif "nokshi katha" in msg or "nakshi kantha" in msg:
        return (
            "**Nakshi Kantha** is a beautiful, centuries-old Bengali folk art tradition of embroidered quilting native to Bangladesh and West Bengal. "
            "Historically made from old repurposed saris, its structural patterns and intricate running stitches depict deeply personal narratives of rural life, folklore, and local ecosystem motifs. It gracefully elevates functional household bedding into striking narrative craft."
        )
    elif any(keyword in msg for keyword in ["recommend", "artist like", "art style", "who painted"]):
        return (
            "If you enjoy Van Gogh's intense texture and color theory, you are looking into **Post-Impressionism**!\n\n"
            "I highly recommend exploring the works of **Paul Gauguin**, **Georges Seurat** (for pointillism), or the highly emotional landscapes of **Edvard Munch**."
        )
    else:
        return (
            "Hello! I am your Art Companion. 🎨 Feel free to ask me for digital gallery links, information about regional crafts like Bangladeshi Nakshi Kantha, style explanations, or alternative artist recommendations!"
        )

# ==============================================================================
# UI INTERFACE STYLING SYSTEM (CSS)
# ==============================================================================
css = """
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght=400;500;600;700&display=swap');
.gradio-container, .gradio-container * { font-family: "Playfair Display", serif !important; }
.gradio-container > div { max-width: 1200px; margin: auto; }
.panel { backdrop-filter: blur(18px); border-radius: 24px !important; padding: 24px !important; transition: all 0.25s ease; }
.panel:hover { transform: translateY(-2px); }
h1 { font-size: 38px !important; font-weight: 700 !important; letter-spacing: 0.4px; }
h2 { font-size: 24px !important; font-weight: 600 !important; }
h3 { font-size: 20px !important; }
label, span, p { font-size: 16px !important; }
textarea, input { border-radius: 16px !important; font-size: 16px !important; line-height: 1.8 !important; }
.gr-button { border-radius: 16px !important; font-size: 16px !important; font-weight: 600 !important; padding: 12px 22px !important; transition: all 0.25s ease !important; }
.gr-button:hover { transform: translateY(-2px); }
button[role="tab"] { border-radius: 14px !important; margin-right: 6px !important; transition: all 0.2s ease; }
button[role="tab"][aria-selected="true"] { transform: translateY(-1px); }
.met-grid { display: flex; flex-wrap: nowrap; gap: 10px; overflow-x: auto; padding-bottom: 8px; margin-top: 10px; }
.met-grid::-webkit-scrollbar { height: 6px; }
.met-card { position: relative; flex: 0 0 auto; width: 150px; height: 120px; overflow: hidden; border-radius: 14px; cursor: pointer; transition: all 0.25s ease; }
.met-card:hover { transform: translateY(-3px); }
.met-card img { width: 100%; height: 100%; object-fit: cover; transition: transform 0.35s ease; }
.met-card:hover img { transform: scale(1.08); }
.met-overlay { position: absolute; bottom: 0; width: 100%; padding: 6px; background: linear-gradient(to top, rgba(0,0,0,0.72), transparent); opacity: 0; transition: 0.25s ease; }
.met-card:hover .met-overlay { opacity: 1; }
.met-overlay-title { font-size: 12px; font-weight: 600; color: white; }
.met-overlay-artist { font-size: 10px; color: rgba(255,255,255,0.85); }
.gr-box, .gr-form, .gr-group { border: none !important; }
textarea[readonly] { backdrop-filter: blur(10px); }
.gradio-container .gr-column { min-width: 0px !important; }
textarea { max-width: 100% !important; }
button svg { opacity: 1 !important; }
button svg path { fill: currentColor !important; }
.gr-image button { border-radius: 12px !important; }
.fixed-canvas { height: 300px !important; min-height: 300px !important; max-height: 300px !important; }
.fixed-canvas img { height: 100% !important; width: 100% !important; object-fit: contain !important; }
"""

# ==============================================================================
# UI BLOCK INTERFACE BUILDER
# ==============================================================================
theme = gr.Theme.from_hub("hmb/wii")

with gr.Blocks(title="Gemma 4 Art Intelligence") as demo:
    gr.Markdown("# 🎨 Gemma 4 Art Intelligence\n### An interactive tool for searching, analyzing, and exploring art")
    selected_art_idx = gr.State(None)

    with gr.Row():
        with gr.Column(scale=1, elem_classes="panel"):
            gr.Markdown("## 📤 Upload Artwork")
            image_input = gr.Image(type="filepath", width=400, height=300, elem_classes="fixed-canvas")
            gr.Markdown("## 🖼 Featured Collection")
            gallery_view = gr.HTML(render_met_grid(GALLERY))
            with gr.Row():
                analyze_btn = gr.Button("✨ Analyze", variant="primary")
                clear_btn = gr.Button("🧹 Clear")

        with gr.Column(scale=1, elem_classes="panel"):
            with gr.Tabs():
                with gr.TabItem("🖌️ Visual Analysis"):
                    visual_box = gr.Textbox(label="Composition, Brushwork & Color Theory", lines=10, interactive=False)
                with gr.TabItem("💟 Emotional Impact"):
                    emotional_box = gr.Textbox(label="Mood & Psychological Interpretation", lines=10, interactive=False)
                with gr.TabItem("📜 Historical Context"):
                    history_box = gr.Textbox(label="Origins, Art Movement & Backstory", lines=10, interactive=False)
                with gr.TabItem("🌍 Cultural Legacy"):
                    cultural_box = gr.Textbox(label="Influence & Cultural Significance", lines=10, interactive=False)
                with gr.TabItem("💬 Art Companion"):
                    gr.Markdown("### 🏛️ Talk Art with the Museum Guide")
                    gr.ChatInterface(
                        fn=art_chatbot_response,
                        examples=[
                            "Where can I find more artworks like Van Gogh's Almond Blossom?",
                            "What is the story behind Bangladeshi Nokshi Katha?",
                            "Recommend me more artists like Van Gogh.",
                            "I want to visit art galleries near me"
                        ]
                    )

            gr.Markdown("### ✨ AI Analysis Results")
            status_box = gr.Textbox(label="Recognition Status", value="⚪ Awaiting analysis...", interactive=False)
            with gr.Row():
                title_box = gr.Textbox(label="Painting Title", interactive=False)
                artist_box = gr.Textbox(label="Artist", interactive=False)

    # Runtime Connections
    gallery_view.click(
        fn=None, inputs=None, outputs=selected_art_idx,
        js="(e) => { const card = e.target.closest('.met-card'); return card ? parseInt(card.getAttribute('data-index')) : null; }"
    )

    def load_path_to_canvas(idx):
        if idx is not None and 0 <= idx < len(GALLERY):
            return GALLERY[idx]["local_path"]
        return None

    selected_art_idx.change(fn=load_path_to_canvas, inputs=selected_art_idx, outputs=image_input)

    analyze_btn.click(
        process_and_analyze,
        inputs=image_input,
        outputs=[status_box, title_box, artist_box, visual_box, emotional_box, history_box, cultural_box]
    )

    def reset():
        return (None, None, "⚪ Awaiting analysis...", "", "", "", "", "", "")

    clear_btn.click(
        reset,
        outputs=[image_input, selected_art_idx, status_box, title_box, artist_box, visual_box, emotional_box, history_box, cultural_box]
    )

# ==============================================================================
# WEB APPLICATION INITIALIZATION ENGINE
# ==============================================================================
if __name__ == "__main__":
    demo.queue().launch(theme=theme, css=css)