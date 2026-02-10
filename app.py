import os
import streamlit as st
import torch
import timm
from PIL import Image
import torchvision.transforms as transforms
# ---- Disease Info Database ----
disease_info = {
    "Tomato_bacterial_spot": {
        "crop": "Tomato",
        "disease": "Bacterial Spot",
        "cause": [
            "Bacterial spot is caused by several species of gram-negative bacteria in the genus Xanthomonas.",
            "In culture, these bacteria produce yellow, mucoid colonies. A 'mass' of bacteria can be observed oozing from a lesion by making a cross-sectional cut through a leaf lesion, placing the tissue in a droplet of water, placing a cover-slip over the sample, and examining it with a microscope (~200X)."
        ],
        "treatment": [
            "The primary management strategy of bacterial spot begins with use of certified pathogen-free seed and disease-free transplants.",
            "The bacteria do not survive well once host material has decayed, so crop rotation is recommended. Once the bacteria are introduced into a field or greenhouse, the disease is very difficult to control.",
            "Plants are routinely sprayed with copper-containing bactericides to maintain a 'protective' cover on the foliage and fruit."
        ]
    },
    "Tomato_early_blight": {
        "crop": "Tomato",
        "disease": "Early Blight",
        "cause": [
            "Early blight is caused by the fungus Alternaria solani.",
            "The fungus overwinters in infected plant debris and soil, and can be transmitted by wind, water, and insects."
        ],
        "treatment": [
            "Use resistant tomato varieties if available.",
            "Rotate crops and avoid planting tomatoes in the same soil for at least two years.",
            "Apply fungicides such as chlorothalonil or copper-based sprays."
        ]
    },
    "Tomato_late_blight": {
         "crop": "Tomato",
         "disease": "Late Blight",
         "cause": [
             "Late blight is caused by the oomycete pathogen Phytophthora infestans.",
             "It thrives in cool, wet weather and can spread rapidly, destroying entire crops if left unchecked."
         ],
         "treatment": [
             "Plant resistant varieties.",
             "Destroy infected plants immediately to prevent spread.",
             "Apply fungicides like mancozeb or chlorothalonil, especially during cool, wet weather."
         ]
    },
    "Apple_scab": {
        "crop": "Apple",
        "disease": "Apple Scab",
        "cause": [
            "Caused by the fungus Venturia inaequalis.",
            "The fungus overwinters in fallen leaves and releases spores in the spring during wet weather."
        ],
        "treatment": [
            "Plant resistant apple varieties.",
            "Rake and destroy fallen leaves to reduce the source of infection.",
            "Apply fungicides such as captan or myclobutanil at the first sign of disease."
        ]
    },
    "Apple_black_rot": {
        "crop": "Apple",
        "disease": "Black Rot",
        "cause": [
            "Caused by the fungus Botryosphaeria obtusa.",
            "The pathogen infects fruit, leaves, and bark, often entering through wounds."
        ],
        "treatment": [
            "Prune out dead or diseased wood.",
            "Remove and destroy mummified fruit from the tree and ground.",
            "Apply fungicides during the growing season."
        ]
    },
     "Apple_rust": {
        "crop": "Apple",
        "disease": "Cedar Apple Rust",
        "cause": [
            "Caused by the fungus Gymnosporangium juniperi-virginianae.",
            "Requires two hosts: apple trees and Eastern red cedar (or junipers) to complete its life cycle."
        ],
        "treatment": [
            "Remove nearby cedar or juniper trees if possible.",
            "Plant resistant apple varieties.",
            "Apply fungicides like immunox or sulfur during the spring."
        ]
    },
    "Corn_common_rust": {
        "crop": "Corn",
        "disease": "Common Rust",
        "cause": [
            "Caused by the fungus Puccinia sorghi.",
            "Spores are windblown and can travel long distances to infect corn plants."
        ],
        "treatment": [
            "Plant resistant corn hybrids.",
            "Fungicides may be necessary in severe cases or for sweet corn."
        ]
    },
    "Potato_early_blight": {
        "crop": "Potato",
        "disease": "Early Blight",
        "cause": [
            "Caused by the fungus Alternaria solani.",
            "Similar to tomato early blight, it survives in plant debris and soil."
        ],
        "treatment": [
             "Plant resistant potato varieties.",
             "Practice crop rotation.",
             "Apply fungicides preventatively."
        ]
    },
    "Potato_late_blight": {
        "crop": "Potato",
        "disease": "Late Blight",
        "cause": [
             "Caused by Phytophthora infestans.",
             "This is the same pathogen that caused the Irish Potato Famine."
        ],
        "treatment": [
             "Plant certified disease-free seed potatoes.",
             "Eliminate cull piles and volunteer potatoes.",
             "Apply fungicides regularly during the growing season."
        ]
    }
}

def get_disease_info(class_name):
    if class_name in disease_info:
        return disease_info[class_name]
    
    # Generic fallback
    parts = class_name.split("_")
    crop = parts[0]
    disease = " ".join(parts[1:])
    return {
        "crop": crop,
        "disease": disease.title(),
        "cause": [
            f"The specific cause for this {disease} on {crop} is currently being researched.",
            "It may be caused by fungal, bacterial, or viral pathogens common to this crop."
        ],
        "treatment": [
            "Isolate the affected plant to prevent spread.",
            "Remove infected leaves or parts.",
            "Consult a local agricultural extension expert for specific chemical or organic treatments."
        ]
    }

# ---- Page Configuration ----
st.set_page_config(
    page_title="Plant Detection App",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# DEBUG: Check if app is running
st.write("Debug: App initialized successfully")

# ---- Custom CSS ----
st.markdown("""
    <style>
    /* Global Styles */
    /* html {
        scroll-behavior: smooth;
    } */
    .stApp {
        background-color: #f0fdf4; /* Light green background */
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
    }
    
    /* Navbar Styles */
    .navbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background-color: white;
        padding: 1rem 2rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        z-index: 99999;
    }
    .navbar-brand {
        font-size: 1.5rem;
        font-weight: bold;
        color: #1b4332;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .navbar-links {
        display: flex;
        gap: 2rem;
    }
    .navbar-links a {
        color: #4b5563;
        text-decoration: none;
        font-weight: 500;
        transition: color 0.3s;
    }
    .navbar-links a:hover, .navbar-links a.active {
        color: #2ecc71;
    }
    .navbar-links a.active {
        border-bottom: 2px solid #2ecc71;
        padding-bottom: 2px;
    }
    .btn-get-started {
        background-color: #2ecc71;
        color: white;
        padding: 0.5rem 1.5rem;
        border-radius: 9999px;
        text-decoration: none;
        font-weight: bold;
        transition: background-color 0.3s;
        border: none;
        cursor: pointer;
    }
    .btn-get-started:hover {
        background-color: #27ae60;
    }
    
    /* Adjust main content padding because of fixed navbar */
    .block-container {
        padding-top: 6rem !important;
    }

    /* Headings */
    h1, h2, h3 {
        color: #1b4332; /* Dark green for text */
    }
    
    /* Buttons */
    .stButton>button {
        background-color: #2ecc71;
        color: white;
        border-radius: 12px;
        padding: 10px 24px;
        font-weight: bold;
        border: none;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #27ae60;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        transform: translateY(-2px);
    }
    
    /* Cards */
    .card {
        background-color: white;
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        margin-bottom: 20px;
        border: 1px solid #e9ecef;
    }
    
    /* Custom Classes */
    .highlight {
        color: #2ecc71;
        font-weight: bold;
    }
    
    /* Hide Streamlit components */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;} /* Hide default streamlit header */
    </style>
    
    <div class="navbar">
        <div class="navbar-brand">
            🌿 Plant Detection App
        </div>
        <div class="navbar-links">
            <a href="#home">Home</a>
            <a href="#about">About</a>
            <a href="#" class="active">Services</a>
            <a href="#">Contact</a>
        </div>
        <button class="btn-get-started">🚀 Get Started</button>
    </div>
""", unsafe_allow_html=True)

# ---- Model Logic (Cached) ----
@st.cache_resource
def load_model(model_name):
    # Using the same logic as before but wrapped for the new UI
    try:
        if model_name == "vit":
            model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=38)
            model.load_state_dict(torch.load("checkpoints/best_model_vit.pth", map_location="cpu"))
        else:
            model = timm.create_model("swin_base_patch4_window7_224", pretrained=False, num_classes=38)
            model.load_state_dict(torch.load("checkpoints/best_model_swin.pth", map_location="cpu"))
        model.eval()
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# ---- Constants ----
CLASS_NAMES = [
    "Apple_scab","Apple_black_rot","Apple_rust","Apple_healthy",
    "Corn_gray_leaf_spot","Corn_common_rust","Corn_healthy",
    "Potato_early_blight","Potato_late_blight","Potato_healthy",
    "Tomato_bacterial_spot","Tomato_early_blight","Tomato_late_blight",
    "Tomato_leaf_mold","Tomato_septoria_leaf_spot","Tomato_spider_mites",
    "Tomato_target_spot","Tomato_mosaic_virus","Tomato_healthy"
]

# ---- Main Application (Detection Only) ----
def main():
    st.markdown("<h1 id='home' style='text-align: center; margin-bottom: 2rem; scroll-margin-top: 100px;'>Plant Disease Detection</h1>", unsafe_allow_html=True)

    # Main Content Layout
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown("""
        <div class="card">
            <h3 style="text-align: center;">Upload Plant Image</h3>
            <div style="text-align: center; margin-bottom: 10px;">
                <span style="background:#e8f5e9; padding: 4px 8px; border-radius: 4px; font-size: 12px; color: #2ecc71;">JPG</span>
                <span style="background:#e8f5e9; padding: 4px 8px; border-radius: 4px; font-size: 12px; color: #2ecc71;">PNG</span>
                <span style="background:#e8f5e9; padding: 4px 8px; border-radius: 4px; font-size: 12px; color: #2ecc71;">JPEG</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg","png","jpeg"], label_visibility="collapsed")
        
        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Model Selection
            model_options = {"vit": "Vision Transformer (ViT)", "swin": "Swin Transformer"}
            model_choice = st.selectbox("Select Model Architecture", list(model_options.keys()), format_func=lambda x: model_options[x])
            
            # Check if selected model exists
            model_path = f"checkpoints/best_model_{model_choice}.pth"
            if not os.path.exists(model_path):
                st.warning(f"⚠️ The {model_options[model_choice]} model has not been trained yet. Please run `python train.py --model {model_choice}` in your terminal.")
                # Disable analysis button if model missing
                st.button("🔍 Analyze Plant Disease", disabled=True, use_container_width=True)
            else:
                if st.button("🔍 Analyze Plant Disease", use_container_width=True):
                    with st.spinner("Analyzing..."):
                        model = load_model(model_choice)
                    if model:
                        transform = transforms.Compose([
                            transforms.Resize((224,224)),
                            transforms.ToTensor(),
                            transforms.Normalize([0.5]*3,[0.5]*3)
                        ])
                        img_tensor = transform(image).unsqueeze(0)
                        
                        with torch.no_grad():
                            outputs = model(img_tensor)
                            _, pred = torch.max(outputs, 1)
                        
                        prediction_name = CLASS_NAMES[pred.item()]
                        st.balloons()
                        st.success(f"**Diagnosis:** {prediction_name}")
                        
                        # Display guidelines based on result (Mockup data)
                        # Get detailed info
                        info = get_disease_info(prediction_name)
                        
                        # Display Analysis Result Card (Yellow)
                        st.markdown(f"""
<div class="card" style="background-color: #fff9c4; border: 1px solid #fbc02d; color: #333;">
    <h4 style="color: #f57f17; display: flex; align-items: center; gap: 10px; margin-top: 0;">
        📋 Analysis Result:
    </h4>
    <p><strong>Crop:</strong> {info['crop']}</p>
    <p><strong>Disease:</strong> {info['disease']}</p>
    
    <p style="margin-top: 15px; font-weight: bold;">Cause of disease:</p>
    <ul style="padding-left: 20px;">
        {''.join([f'<li>{cause}</li>' for cause in info['cause']])}
    </ul>
</div>
""", unsafe_allow_html=True)
                        
                        # Display Treatment Recommendations (Green/Clean)
                        st.markdown(f"""
<div style="margin-top: 20px;">
    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 20px;">
        <span style="font-size: 2.5rem; color: #2ecc71;">💊</span>
        <h2 style="margin: 0; color: #1b4332;">Treatment Recommendations</h2>
    </div>
    <p style="color: #666; margin-bottom: 20px;">Get comprehensive treatment plans for identified diseases:</p>
    
    <div class="card" style="border-left: 5px solid #2ecc71;">
        <h4 style="color: #2ecc71; margin-top: 0;">✅ Recommended Actions</h4>
        <ul style="padding-left: 20px; line-height: 1.6;">
            {''.join([f'<li>{treatment}</li>' for treatment in info['treatment']])}
        </ul>
    </div>
    
        <div style="margin-top: 20px;">
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 10px;">
            <span style="color: #2ecc71;">🏥</span>
            <span>Immediate action steps</span>
        </div>
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 10px;">
            <span style="color: #2ecc71;">🧴</span>
            <span>Recommended fungicides</span>
        </div>
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 10px;">
            <span style="color: #2ecc71;">🍃</span>
            <span>Organic treatment options</span>
        </div>
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 10px;">
            <span style="color: #2ecc71;">📅</span>
            <span>Prevention strategies</span>
        </div>
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 10px;">
            <span style="color: #2ecc71;">👨‍⚕️</span>
            <span>Expert consultation advice</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

        # Guidelines Card
        st.markdown("""
<div class="card" style="background-color: #fff8e1; border: 1px solid #ffecb3; margin-top: 20px;">
    <h4 style="color: #f57f17; margin-top: 0;">ℹ️ Photo Guidelines</h4>
    <ul style="color: #5d4037; font-size: 14px; padding-left: 20px;">
        <li>Take clear, well-lit photos of affected leaves</li>
        <li>Ensure disease symptoms are visible</li>
        <li>Avoid blurry or dark images</li>
        <li>Include the entire leaf in the frame</li>
    </ul>
</div>
""", unsafe_allow_html=True)

    with col_right:
        # Info Column
        st.markdown("""
        <div class="card">
            <h3 style="color: #2ecc71;">🧠 AI-Powered Detection</h3>
            <p style="color: #555;">Our advanced computer vision model can identify over 38 different plant diseases with high accuracy.</p>
            <div style="margin-top: 15px;">
                <div style="display: flex; align-items: center; margin-bottom: 10px;">
                    <span style="font-size: 20px; margin-right: 10px;">👁️</span>
                    <span>Image recognition technology</span>
                </div>
                <div style="display: flex; align-items: center; margin-bottom: 10px;">
                    <span style="font-size: 20px; margin-right: 10px;">💾</span>
                    <span>Trained on 87K+ plant images</span>
                </div>
                <div style="display: flex; align-items: center; margin-bottom: 10px;">
                    <span style="font-size: 20px; margin-right: 10px;">⏱️</span>
                    <span>Results in under 3 seconds</span>
                </div>
            </div>
            <div style="margin-top: 20px; text-align: center;">
                <span style="background-color: #2ecc71; color: white; padding: 8px 16px; border-radius: 20px; font-weight: bold;">
                    97.93% Accuracy
                </span>
            </div>
        </div>
        
        <div class="card">
            <h3 style="color: #2ecc71;">🐞 Detectable Diseases</h3>
            <p style="color: #555;">Our system can identify diseases across multiple plant species including:</p>
            <ul style="padding-left: 20px; color: #444;">
                <li><strong>Apple:</strong> Scab, Black rot, Rust</li>
                <li><strong>Tomato:</strong> Blight, Leaf mold, Mosaic virus</li>
                <li><strong>Corn:</strong> Rust, Leaf blight</li>
                <li><strong>Potato:</strong> Early/Late blight</li>
                <li>And many more...</li>
            </ul>
        </div>
        </div>
        """, unsafe_allow_html=True)

    # ---- About Section ----
    st.markdown("""
<div style="margin-top: 5rem; text-align: center;">
    <h2 id="about" style="font-size: 2.5rem; margin-bottom: 1rem; scroll-margin-top: 100px;">About Plant Detection App</h2>
    <p style="color: #666; max-width: 800px; margin: 0 auto 3rem auto; font-size: 1.1rem; line-height: 1.6;">
        We combine the power of artificial intelligence with agricultural expertise to revolutionize crop protection.
        Our platform leverages advanced computer vision algorithms to analyze plant leaves, detect diseases instantly,
        and provide actionable recommendations to ensure specific and healthy harvests.
    </p>
</div>

<div style="display: flex; gap: 2rem; justify-content: center; flex-wrap: wrap;">
    <div class="card" style="flex: 1; min-width: 300px; text-align: center;">
        <div style="font-size: 3rem; margin-bottom: 1rem;">🔬</div>
        <h3 style="margin-bottom: 1rem;">Advanced AI Models</h3>
        <p style="color: #666; line-height: 1.6;">
            Our system uses state-of-the-art architectures like Vision Transformer (ViT) and Swin Transformer
            to decode the visual patterns of plant diseases with unprecedented accuracy.
        </p>
    </div>
    
    <div class="card" style="flex: 1; min-width: 300px; text-align: center;">
        <div style="font-size: 3rem; margin-bottom: 1rem;">🛡️</div>
        <h3 style="margin-bottom: 1rem;">Instant Protection</h3>
        <p style="color: #666; line-height: 1.6;">
            Early detection is key to saving crops. Our tool provides real-time diagnosis, enabling farmers
            to take immediate action to prevent the spread of diseases.
        </p>
    </div>
    
    <div class="card" style="flex: 1; min-width: 300px; text-align: center;">
        <div style="font-size: 3rem; margin-bottom: 1rem;">🌍</div>
        <h3 style="margin-bottom: 1rem;">Extensive Database</h3>
        <p style="color: #666; line-height: 1.6;">
            Trained on a comprehensive dataset of over 87,000 images covering 38 distinct classes,
            our model understands plant health across a wide range of species and conditions.
        </p>
    </div>
</div>
""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
