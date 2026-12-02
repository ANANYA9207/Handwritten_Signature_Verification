import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import io


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Signature Verification Using Siamese Neural Network and ResNet-18",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

# ============================================================
# CUSTOM CSS - FIXED COLORS
# ============================================================

st.markdown("""
<style>

    /* ==============================
       MAIN APP
       ============================== */

    .stApp {
        background-color: #f5f7fb;
        color: #1f2937;
    }


    /* ==============================
       SIDEBAR
       ============================== */

    section[data-testid="stSidebar"] {
        background-color: #171b2e;
    }

    section[data-testid="stSidebar"] * {
        color: #ffffff !important;
    }


    /* ==============================
       MAIN TITLE
       ============================== */

    .main-title {
        font-size: 42px;
        font-weight: 700;
        text-align: center;
        color: #202a55 !important;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #5b6475 !important;
        font-size: 18px;
        margin-bottom: 35px;
    }


    /* ==============================
       CARDS
       ============================== */

    .card {
        background-color: #ffffff !important;
        padding: 25px;
        border-radius: 15px;
        border: 1px solid #e5e7eb;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        margin-bottom: 20px;
        color: #1f2937 !important;
    }

    .card h2,
    .card h3 {
        color: #202a55 !important;
    }

    .card p {
        color: #4b5563 !important;
        font-size: 16px;
        line-height: 1.6;
    }


    /* ==============================
       ALL MAIN TEXT
       ============================== */

    .main .block-container {
        color: #1f2937;
    }

    .main h1,
    .main h2,
    .main h3,
    .main h4 {
        color: #202a55 !important;
    }

    .main p,
    .main li {
        color: #374151 !important;
    }


    /* ==============================
       HOW IT WORKS
       ============================== */

    .main strong {
        color: #202a55 !important;
    }


    /* ==============================
       RESULT - ORIGINAL
       ============================== */

    .result-original {
        background-color: #dcfce7 !important;
        border: 2px solid #22c55e;
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        color: #166534 !important;
        font-size: 30px;
        font-weight: bold;
    }

    .result-original span {
        color: #166534 !important;
    }


    /* ==============================
       RESULT - FORGED
       ============================== */

    .result-forged {
        background-color: #fee2e2 !important;
        border: 2px solid #ef4444;
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        color: #991b1b !important;
        font-size: 30px;
        font-weight: bold;
    }

    .result-forged span {
        color: #991b1b !important;
    }


    /* ==============================
       BUTTON
       ============================== */

    .stButton > button {
        background-color: #423a8e !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 12px 20px !important;
        font-size: 16px !important;
        font-weight: 600 !important;
    }

    .stButton > button:hover {
        background-color: #342d75 !important;
        color: #ffffff !important;
    }


    /* ==============================
       FILE UPLOADER
       ============================== */

    [data-testid="stFileUploader"] {
        background-color: #ffffff !important;
        border: 1px solid #d1d5db;
        border-radius: 12px;
        padding: 10px;
    }

    [data-testid="stFileUploader"] * {
        color: #374151 !important;
    }


    /* ==============================
       METRICS
       ============================== */

    [data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e5e7eb;
        padding: 15px;
        border-radius: 10px;
    }

    [data-testid="stMetricLabel"] {
        color: #6b7280 !important;
    }

    [data-testid="stMetricValue"] {
        color: #202a55 !important;
    }


    /* ==============================
       INFO BOX
       ============================== */

    [data-testid="stAlert"] {
        color: #374151 !important;
    }


    /* ==============================
       CODE BLOCK
       ============================== */

    code {
        color: #202a55;
    }


    /* ==============================
       FOOTER
       ============================== */

    .footer {
        text-align: center;
        color: #6b7280 !important;
        padding: 30px 0 10px 0;
        margin-top: 50px;
        border-top: 1px solid #d1d5db;
    }

    .footer b {
        color: #202a55 !important;
    }
    
</style>
""", unsafe_allow_html=True)

# ============================================================
# MODEL ARCHITECTURE
# ============================================================

class SiameseResNet(nn.Module):

    def __init__(self):

        super().__init__()

        self.backbone = models.resnet18(
            weights=None
        )

        num_features = self.backbone.fc.in_features

        self.backbone.fc = nn.Identity()

        # IMPORTANT:
        # Same architecture used during training
        self.fc_head = nn.Sequential(

            nn.Linear(
                num_features,
                512
            ),

            nn.BatchNorm1d(512),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(
                512,
                128
            )
        )


    def forward_once(self, x):

        features = self.backbone(x)

        embedding = self.fc_head(features)

        embedding = F.normalize(
            embedding,
            p=2,
            dim=1
        )

        return embedding


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = SiameseResNet().to(device)

    checkpoint = torch.load(
        "siamese_resnet_signature_final.pth",
        map_location=device
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint[
            "model_state_dict"
        ]
    else:
        state_dict = checkpoint

    model.load_state_dict(
        state_dict
    )

    model.eval()

    return model, device


# ============================================================
# LOAD MODEL SAFELY
# ============================================================

try:

    model, device = load_model()

    model_loaded = True

except Exception as e:

    model_loaded = False

    st.error(
        "Model could not be loaded. "
        "Make sure 'siamese_resnet_signature_final.pth' "
        "is in the same folder as app.py."
    )


# ============================================================
# IMAGE TRANSFORMATION
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (224, 224)
    ),

    transforms.Grayscale(
        num_output_channels=3
    ),

    transforms.ToTensor(),

    transforms.Normalize(

        mean=[
            0.485,
            0.456,
            0.406
        ],

        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# ============================================================
# GET EMBEDDING
# ============================================================

def get_embedding(
    image,
    model,
    device
):

    image = image.convert(
        "RGB"
    )

    image_tensor = transform(
        image
    )

    image_tensor = image_tensor.unsqueeze(
        0
    )

    image_tensor = image_tensor.to(
        device
    )

    with torch.no_grad():

        embedding = model.forward_once(
            image_tensor
        )

    return embedding


# ============================================================
# COMPARE SIGNATURES
# ============================================================

def compare_signatures(
    image1,
    image2,
    model,
    device
):

    embedding1 = get_embedding(
        image1,
        model,
        device
    )

    embedding2 = get_embedding(
        image2,
        model,
        device
    )

    distance = torch.norm(
        embedding1 - embedding2,
        p=2
    ).item()

    return distance


# ============================================================
# THRESHOLD
# ============================================================

# Temporary threshold from current testing.
# Replace this after calculating the optimal validation threshold.

THRESHOLD = 1.0


# ============================================================
# SIGNATURE VERIFICATION
# ============================================================

st.markdown(
    '<div class="main-title">'
    'Signature Verification Using Siamese Neural Network and ResNet-18'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Upload two signatures to compare them'
    '</div>',
    unsafe_allow_html=True
)


if not model_loaded:
    st.stop()


col1, col2 = st.columns(2)


with col1:

    st.markdown(
        "### 📄 Reference Signature"
    )

    reference_file = st.file_uploader(
        "Upload original/reference signature",
        type=[
            "png",
            "jpg",
            "jpeg",
            "bmp",
            "tif",
            "tiff"
        ],
        key="reference"
    )


with col2:

    st.markdown(
        "### ✍️ Signature to Verify"
    )

    test_file = st.file_uploader(
        "Upload signature to verify",
        type=[
            "png",
            "jpg",
            "jpeg",
            "bmp",
            "tif",
            "tiff"
        ],
        key="test"
    )


if reference_file and test_file:

    reference_image = Image.open(
        reference_file
    )

    test_image = Image.open(
        test_file
    )


    col1, col2 = st.columns(2)


    with col1:

        st.image(
            reference_image,
            caption="Reference Signature"
        )


    with col2:

        st.image(
            test_image,
            caption="Signature to Verify"
        )


    st.markdown("")


    if st.button(
        "🔍 VERIFY SIGNATURE"
    ):

        with st.spinner(
            "Analyzing signatures..."
        ):

            distance = compare_signatures(
                reference_image,
                test_image,
                model,
                device
            )


        if distance <= THRESHOLD:

            st.markdown(
                """
                <div class="result-original">
                ✅ ORIGINAL (O)
                <br>
                <span style="font-size:18px;">
                Signatures are sufficiently similar
                </span>
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                """
                <div class="result-forged">
                ❌ FORGED (F)
                <br>
                <span style="font-size:18px;">
                Signatures are sufficiently different
                </span>
                </div>
                """,
                unsafe_allow_html=True
            )


        st.markdown("")


        col1, col2, col3 = st.columns(3)


        with col1:
            st.metric(
                "Euclidean Distance",
                f"{distance:.4f}"
            )


        with col2:
            st.metric(
                "Threshold",
                f"{THRESHOLD:.4f}"
            )


        with col3:

            if distance <= THRESHOLD:
                st.metric(
                    "Decision",
                    "ORIGINAL"
                )
            else:
                st.metric(
                    "Decision",
                    "FORGED"
                )


        st.info(
            "Note: The current threshold is a "
            "temporary threshold used for demonstration. "
            "For final evaluation, it should be optimized "
            "using validation data."
        )
