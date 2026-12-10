import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import cv2
import os
from PIL import Image, ImageDraw, ImageFont
from datetime import datetime
from ultralytics import YOLO
from io import BytesIO
from xml.sax.saxutils import escape

# PDF report generation
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="WeldVision AI",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CUSTOM PASTEL DESIGN
st.markdown("""
<style>
/* Main page */
.stApp {
    background-color: #FFF9F7;
    color: #514B5E;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #F0EBFA;
    border-right: 1px solid #E2D9F0;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {
    color: #514B5E;
}

/* Titles and text */
h1, h2, h3, h4 {
    color: #62547E !important;
    font-weight: 650 !important;
}

p, label, [data-testid="stMarkdownContainer"] {
    color: #514B5E;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #EAF4FB;
    border: 1px solid #D9E6F2;
    padding: 18px;
    border-radius: 14px;
}

div[data-testid="stMetricValue"] {
    color: #62547E;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background-color: #D8C9EE;
    color: #514268;
    border: 1px solid #C9B7E5;
    border-radius: 10px;
    font-weight: 600;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #C9B7E5;
    color: #3F3455;
    border-color: #B9A4DA;
}

/* File uploader */
div[data-testid="stFileUploader"] {
    background-color: #F0EBFA;
    border: 1px solid #E2D9F0;
    border-radius: 12px;
    padding: 12px;
}

/* Inputs */
.stSelectbox, .stSlider, .stRadio {
    color: #514B5E;
}

/* Dividers */
hr {
    border-color: #E2D9F0;
}

/* Alerts and dataframes */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E2D9F0;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

MODEL_PATH = "best.pt"
RUN_DIR = "/content/runs/segment/train-5"

CLASS_NAMES = [
    "Bad Welding",
    "Crack",
    "Good Welding",
    "Porosity",
    "Reinforcement",
    "Spatters"
]

# ==========================================
# 3. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return YOLO(MODEL_PATH)

model = load_model()

# ==========================================
# 4. SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# ==========================================
# DEFECT SOLUTIONS GUIDE - FRENCH CONTENT
# ==========================================

DEFECT_GUIDE = {
    "Bad Welding": {
        "french_name": "Soudage défectueux",
        "description": (
            "Aspect irrégulier du cordon ou défaut apparent de géométrie/de fusion. "
            "La conformité doit être évaluée selon les critères d’acceptation applicables."
        ),
        "causes": [
            "Paramètres de courant ou de tension inadaptés.",
            "Vitesse de déplacement ou angle de la torche/de l’électrode inapproprié.",
            "Préparation insuffisante de la surface ou du joint."
        ],
        "actions": [
            "Mettre la pièce en attente et demander une évaluation par un contrôleur qualité qualifié.",
            "Vérifier le DMOS/WPS et les paramètres du procédé de soudage.",
            "Corriger la préparation du joint ou la technique de soudage, puis refaire le contrôle."
        ],
        "note": (
            "Toute réparation doit être réalisée conformément à une procédure de réparation "
            "approuvée et validée par le responsable qualité."
        )
    },
    "Crack": {
        "french_name": "Fissure",
        "description": (
            "Discontinuité linéaire dans le métal fondu ou la zone affectée thermiquement. "
            "Une fissure nécessite une évaluation spécifique avant toute décision."
        ),
        "causes": [
            "Contraintes de retrait pendant le refroidissement.",
            "Métal d’apport ou consommables inadaptés, contaminés ou humides.",
            "Fort bridage du joint ou préchauffage insuffisant lorsqu’il est requis."
        ],
        "actions": [
            "Mettre immédiatement la pièce en attente et l’isoler pour évaluation.",
            "Déterminer l’étendue de la fissure à l’aide d’une méthode de contrôle adaptée, sous la responsabilité d’un spécialiste.",
            "N’envisager l’élimination de la fissure et le re-soudage que selon un DMOS de réparation approuvé, puis effectuer les contrôles requis."
        ],
        "note": (
            "Ne pas meuler ni ressouder sans procédure. L’étendue de la fissure et la méthode "
            "de réparation doivent être validées par une personne qualifiée."
        )
    },
    "Good Welding": {
        "french_name": "Soudure d’aspect satisfaisant",
        "description": (
            "Le modèle reconnaît un aspect visuel associé à la classe « Good Welding ». "
            "Cette classification ne prouve pas, à elle seule, la conformité de la soudure."
        ),
        "causes": [],
        "actions": [
            "Poursuivre le contrôle visuel et vérifier les dimensions du cordon.",
            "Réaliser les contrôles complémentaires exigés par le projet et la norme applicable.",
            "Enregistrer le résultat après validation par le contrôleur qualité."
        ],
        "note": (
            "Une prédiction « Good Welding » n’est pas une certification. "
            "La décision finale d’acceptation appartient au processus qualité et à l’inspecteur qualifié."
        )
    },
    "Porosity": {
        "french_name": "Porosité",
        "description": (
            "Présence de petites cavités ou de pores dans le métal fondu ou à sa surface, "
            "souvent liée à un gaz emprisonné pendant la solidification."
        ),
        "causes": [
            "Présence d’humidité, de rouille, d’huile ou d’autres contaminants.",
            "Débit de gaz de protection insuffisant ou perturbé par des courants d’air.",
            "Fuite dans le circuit de gaz ou consommables contaminés."
        ],
        "actions": [
            "Nettoyer et sécher les surfaces ainsi que les consommables avant le soudage.",
            "Vérifier le débit du gaz de protection, les flexibles, les raccords et la buse.",
            "Contrôler les paramètres du procédé et refaire l’inspection après correction."
        ],
        "note": (
            "Si la porosité dépasse les limites d’acceptation, toute réparation doit suivre "
            "la norme applicable et une procédure approuvée."
        )
    },
    "Reinforcement": {
        "french_name": "Surépaisseur du cordon",
        "description": (
            "Excès de métal déposé au-dessus de la surface du métal de base. "
            "La surépaisseur peut être acceptable ou excessive selon la géométrie et les critères applicables."
        ),
        "causes": [
            "Vitesse de soudage trop faible ou quantité de métal déposé trop importante.",
            "Équilibre inadéquat entre courant, tension et vitesse d’alimentation du fil.",
            "Séquence de passes ou technique de soudage inadaptée."
        ],
        "actions": [
            "Mesurer la surépaisseur et comparer la valeur aux limites prévues par la spécification applicable.",
            "Vérifier la vitesse de déplacement, le débit de fil et les paramètres du procédé.",
            "Si la surépaisseur est non conforme, appliquer uniquement une méthode de correction approuvée sans réduire excessivement l’épaisseur du métal de base."
        ],
        "note": (
            "La présence d’une surépaisseur ne constitue pas automatiquement un défaut. "
            "La décision dépend des critères d’acceptation applicables."
        )
    },
    "Spatters": {
        "french_name": "Projections de métal",
        "description": (
            "Petites gouttelettes de métal fondu projetées et adhérant autour du cordon de soudure."
        ),
        "causes": [
            "Mauvais équilibre entre courant, tension et vitesse d’alimentation du fil.",
            "Longueur d’arc inadaptée ou mauvaise connexion de masse.",
            "Surface ou consommables contaminés."
        ],
        "actions": [
            "Vérifier l’équilibre des paramètres, la longueur d’arc et la connexion de masse.",
            "Nettoyer la zone et contrôler l’état de la buse et du fil-électrode.",
            "Retirer les projections avec un outil et une méthode autorisés, sans endommager le métal de base."
        ],
        "note": (
            "Le nettoyage ne doit pas créer d’entaille ni détériorer la surface de la pièce."
        )
    }
}


def make_defect_illustration(defect_name):
    """Génère un schéma pédagogique. Ce visuel n'est pas une photo réelle."""
    image = Image.new("RGB", (900, 420), "#F8F5FC")
    draw = ImageDraw.Draw(image)

    try:
        title_font = ImageFont.truetype("DejaVuSans.ttf", 29)
        note_font = ImageFont.truetype("DejaVuSans.ttf", 19)
    except OSError:
        title_font = ImageFont.load_default()
        note_font = ImageFont.load_default()

    # Plaque métallique et cordon schématiques
    draw.rounded_rectangle(
        (70, 95, 830, 325), radius=24,
        fill="#AAB7C5", outline="#738399", width=5
    )
    draw.rectangle((70, 205, 830, 325), fill="#8999AA")
    draw.line((90, 205, 810, 205), fill="#DCE5ED", width=5)
    draw.rounded_rectangle(
        (180, 165, 720, 245), radius=35,
        fill="#D5DDE5", outline="#64758A", width=5
    )

    if defect_name == "Crack":
        draw.line(
            (430, 165, 405, 190, 435, 205, 410, 235),
            fill="#7A263A", width=11
        )
    elif defect_name == "Porosity":
        for x, y, radius in [
            (340, 195, 10), (405, 211, 8),
            (485, 188, 12), (550, 215, 9)
        ]:
            draw.ellipse(
                (x-radius, y-radius, x+radius, y+radius),
                fill="#48576A", outline="#F8F5FC", width=3
            )
    elif defect_name == "Spatters":
        for x, y, radius in [
            (245, 135, 8), (310, 275, 9),
            (420, 125, 7), (590, 285, 10), (690, 145, 8)
        ]:
            draw.ellipse(
                (x-radius, y-radius, x+radius, y+radius),
                fill="#8A607D"
            )
    elif defect_name == "Reinforcement":
        draw.rounded_rectangle(
            (260, 140, 640, 180), radius=20,
            fill="#E7C9A8", outline="#9C7756", width=4
        )
    elif defect_name == "Bad Welding":
        draw.line(
            (210, 205, 300, 177, 370, 226, 450, 178, 530, 230, 680, 190),
            fill="#8A607D", width=15
        )
    else:  # Good Welding
        draw.line(
            (220, 205, 330, 185, 450, 180, 570, 185, 680, 205),
            fill="#E7C9A8", width=13
        )

    draw.text((35, 25), DEFECT_GUIDE[defect_name]["french_name"],
              fill="#62547E", font=title_font)
    draw.text(
        (35, 365),
        "Schéma illustratif - ne représente pas une photographie réelle",
        fill="#62547E", font=note_font
    )
    return image


# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown("# 🏭 WeldVision AI")
st.sidebar.caption("Intelligent Welding Inspection")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Overview",
        "🔍 AI Detection",
        "📊 Defect Analytics",
        "🧠 Model Performance",
        "📁 Inspection History",
        "🛠️ Guide des solutions"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("### ⚙️ Model Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    0.05, 0.95, 0.25, 0.05
)

st.sidebar.caption("YOLOv8n-Seg")
st.sidebar.caption("6 Welding Classes")

if model is None:
    st.error("Model not found. Please check MODEL_PATH.")
    st.stop()

# ==========================================
# 6. HEADER
# ==========================================

st.markdown(
    "<h1>WeldVision AI</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "AI-Based Welding Defect Detection & Quality Inspection"
)

st.divider()

# ==========================================
# PDF REPORT GENERATOR
# ==========================================

def generate_pdf_report(data):
    """Create a downloadable PDF inspection report from the latest YOLO result."""
    pdf_buffer = BytesIO()

    doc = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "WeldVisionTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#12345A"),
        alignment=TA_CENTER,
        fontSize=22,
        spaceAfter=8
    )

    story = [
        Paragraph("WeldVision AI", title_style),
        Paragraph(
            "Intelligent Welding Inspection Report",
            styles["Heading2"]
        ),
        Spacer(1, 16)
    ]

    # Inspection information
    story.append(Paragraph("1. Inspection Information", styles["Heading2"]))
    info_rows = [
        ["Inspection Date", data.get("inspection_date", "Not available")],
        ["Image Name", data.get("filename", "Not available")],
        ["AI Model", "YOLOv8n-Seg"],
        ["Total Detections", str(data.get("detections", 0))],
        ["Detected Defects", str(data.get("defects", 0))],
        [
            "Average Confidence",
            f'{data.get("average_confidence", 0) * 100:.2f}%'
        ]
    ]

    info_table = Table(info_rows, colWidths=[170, 310])
    info_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#DCE6F1")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))
    story.extend([info_table, Spacer(1, 18)])

    # Original image
    story.append(Paragraph("2. Original Welding Image", styles["Heading2"]))
    original_image = data.get("original_image")
    if original_image is not None:
        original_buffer = BytesIO()
        Image.fromarray(original_image).save(original_buffer, format="PNG")
        original_buffer.seek(0)
        story.append(RLImage(
            original_buffer, width=450, height=270, kind="proportional"
        ))
        story.append(Spacer(1, 15))

    # Segmentation result
    story.append(Paragraph("3. AI Segmentation Result", styles["Heading2"]))
    annotated_image = data.get("image")
    if annotated_image is not None:
        annotated_buffer = BytesIO()
        Image.fromarray(annotated_image).save(annotated_buffer, format="PNG")
        annotated_buffer.seek(0)
        story.append(RLImage(
            annotated_buffer, width=450, height=270, kind="proportional"
        ))
        story.append(Spacer(1, 18))

    # Detection details
    story.append(Paragraph("4. Detection Details", styles["Heading2"]))
    table_rows = [["Welding Class", "Confidence (%)"]]
    for name, score in zip(data.get("names", []), data.get("scores", [])):
        table_rows.append([str(name), f"{float(score) * 100:.2f}%"])

    if not data.get("names"):
        table_rows.append(["No objects detected", "-"])

    detection_table = Table(table_rows, colWidths=[280, 200])
    detection_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#12345A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))
    story.extend([detection_table, Spacer(1, 18)])

    # Corrective recommendations for every class detected in this inspection
    story.append(Paragraph("5. Analyse des défauts et solutions recommandées", styles["Heading2"]))
    detected_classes = list(dict.fromkeys(data.get("names", [])))

    if detected_classes:
        solution_heading = ParagraphStyle(
            "SolutionHeading",
            parent=styles["Heading3"],
            textColor=colors.HexColor("#62547E"),
            spaceBefore=8,
            spaceAfter=5
        )
        solution_body = ParagraphStyle(
            "SolutionBody",
            parent=styles["BodyText"],
            leading=14,
            spaceAfter=5
        )
        for defect_name in detected_classes:
            guide = DEFECT_GUIDE.get(defect_name)
            if not guide:
                continue
            story.append(Paragraph(escape(guide["french_name"]), solution_heading))
            story.append(Paragraph("<b>Description :</b> " + escape(guide["description"]), solution_body))
            if guide.get("causes"):
                story.append(Paragraph("<b>Causes possibles :</b>", solution_body))
                for cause in guide["causes"]:
                    story.append(Paragraph("• " + escape(cause), solution_body))
            story.append(Paragraph("<b>Actions correctives recommandées :</b>", solution_body))
            for action in guide.get("actions", []):
                story.append(Paragraph("• " + escape(action), solution_body))
            story.append(Paragraph("<b>Précaution :</b> " + escape(guide["note"]), solution_body))
            story.append(Spacer(1, 8))
    else:
        story.append(Paragraph(
            "Aucun défaut n'a été détecté. Aucune action corrective spécifique n'est proposée. "
            "Le contrôle visuel et les contrôles complémentaires prévus restent nécessaires.",
            styles["BodyText"]
        ))

    # Conclusion
    story.append(Paragraph("6. Inspection Conclusion", styles["Heading2"]))
    defects = int(data.get("defects", 0))
    detections = int(data.get("detections", 0))

    if defects > 0:
        conclusion = (
            f"{defects} welding defect instance(s) were detected. "
            "Further quality inspection is recommended."
        )
    elif detections > 0:
        conclusion = (
            "Only Good Welding detections were found at the selected "
            "confidence threshold. This AI result should still be checked "
            "by a qualified inspector."
        )
    else:
        conclusion = (
            "No objects were detected at the selected confidence threshold. "
            "This does not prove that the weld is defect-free."
        )

    story.append(Paragraph(conclusion, styles["BodyText"]))
    story.append(Spacer(1, 20))
    story.append(Paragraph(
        "Generated automatically by WeldVision AI",
        styles["Italic"]
    ))

    doc.build(story)
    pdf_buffer.seek(0)
    return pdf_buffer.getvalue()


# ==========================================
# PAGE 1 - OVERVIEW
# ==========================================

if page == "🏠 Overview":

    st.subheader("🏠 Dashboard Overview")

    total_inspections = len(st.session_state.history)

    total_detections = sum(
        item["detections"]
        for item in st.session_state.history
    )

    defect_inspections = sum(
        1 for item in st.session_state.history
        if item["defects"] > 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Inspections",
        total_inspections
    )

    col2.metric(
        "Detected Instances",
        total_detections
    )

    col3.metric(
        "Inspections with Defects",
        defect_inspections
    )

    col4.metric(
        "Welding Classes",
        6
    )

    st.divider()

    st.subheader("System Information")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### 🤖 AI Model")
        st.write("Model: YOLOv8n-Seg")
        st.write("Task: Instance Segmentation")
        st.write("Framework: Ultralytics")
        st.write("Model Status: Loaded")

    with c2:
        st.markdown("### 🔧 Inspection Classes")

        for name in CLASS_NAMES:
            st.markdown(f"• {name}")

    st.divider()

    st.subheader("Recent Inspections")

    if st.session_state.history:
        history_df = pd.DataFrame(
            st.session_state.history
        )
        st.dataframe(
            history_df.tail(10),
            use_container_width=True
        )
    else:
        st.info("No inspections yet. Go to AI Detection to start.")

# PAGE 2 - AI DETECTION
# ==========================================

elif page == "🔍 AI Detection":

    st.subheader("🔍 AI Welding Defect Detection")
    st.write(
        "Upload a welding image to detect and segment welding defects."
    )

    uploaded_file = st.file_uploader(
        "Upload Welding Image",
        type=["jpg", "jpeg", "png"],
        key="welding_image_uploader"
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")
        image_array = np.array(image)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Original Image")
            st.image(image_array, use_container_width=True)

        if st.button(
            "🚀 Analyze Image",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("AI is analyzing the image..."):

                results = model.predict(
                    source=image_array,
                    conf=confidence,
                    verbose=False
                )

                result = results[0]
                annotated = result.plot()
                annotated = cv2.cvtColor(
                    annotated,
                    cv2.COLOR_BGR2RGB
                )

                boxes = result.boxes
                inspection_time = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )

                if boxes is not None and len(boxes) > 0:

                    class_ids = boxes.cls.cpu().numpy().astype(int)
                    scores = boxes.conf.cpu().numpy()

                    names = [
                        result.names[int(class_id)]
                        for class_id in class_ids
                    ]

                    counts = pd.Series(names).value_counts()
                    avg_conf = float(scores.mean())

                    # Good Welding is not counted as a defect.
                    defect_count = sum(
                        int(count)
                        for name, count in counts.items()
                        if name.lower() != "good welding"
                    )

                    st.session_state.last_result = {
                        "image": annotated,
                        "original_image": image_array.copy(),
                        "filename": uploaded_file.name,
                        "inspection_date": inspection_time,
                        "names": names,
                        "scores": scores.tolist(),
                        "counts": counts.to_dict(),
                        "detections": len(class_ids),
                        "defects": defect_count,
                        "average_confidence": avg_conf
                    }

                else:

                    st.session_state.last_result = {
                        "image": annotated,
                        "original_image": image_array.copy(),
                        "filename": uploaded_file.name,
                        "inspection_date": inspection_time,
                        "names": [],
                        "scores": [],
                        "counts": {},
                        "detections": 0,
                        "defects": 0,
                        "average_confidence": 0.0
                    }


                # Store history using consistent lowercase keys.
                st.session_state.history.append({
                    "date": inspection_time,
                    "image": uploaded_file.name,
                    "detections": st.session_state.last_result["detections"],
                    "defects": st.session_state.last_result["defects"],
                    "average_confidence": round(
                        st.session_state.last_result["average_confidence"] * 100,
                        2
                    )
                })

    # Display latest saved result (outside uploaded_file)
    data = st.session_state.get("last_result")

    if data is not None:

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Original Image")
            st.image(
                data["original_image"],
                use_container_width=True
            )

        with col2:
            st.markdown("### Segmentation Result")
            st.image(
                data["image"],
                use_container_width=True
            )

        st.divider()
        st.markdown("### 📊 Inspection Results")

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Detections", data["detections"])
        c2.metric("Detected Defects", data["defects"])
        c3.metric(
            "Average Confidence",
            f'{data["average_confidence"] * 100:.2f}%'
        )


        if data["detections"] > 0:

            st.markdown("### Defect Distribution")

            df = pd.DataFrame(
                list(data["counts"].items()),
                columns=["Class", "Count"]
            )

            fig = px.bar(
                df,
                x="Class",
                y="Count",
                color="Class",
                text="Count",
                title="Detected Welding Classes"
            )

            fig.update_layout(
                template="plotly_white",
                paper_bgcolor="#FFF9F7",
                plot_bgcolor="#FFFFFF",
                font_color="#514B5E"
            )

            st.plotly_chart(fig, use_container_width=True)

            details = pd.DataFrame({
                "Class": data["names"],
                "Confidence (%)": [
                    round(score * 100, 2)
                    for score in data["scores"]
                ]
            })

            st.markdown("### Detection Details")
            st.dataframe(details, use_container_width=True)

            # Afficher les recommandations correspondant aux classes détectées.
            st.markdown("### 🛠️ Recommandations correctives")
            detected_classes = list(dict.fromkeys(data["names"]))
            for detected_class in detected_classes:
                guide_item = DEFECT_GUIDE.get(detected_class)
                if guide_item:
                    with st.expander(
                        f"{guide_item['french_name']} ({detected_class})",
                        expanded=False
                    ):
                        st.image(
                            make_defect_illustration(detected_class),
                            caption="Schéma illustratif, et non image réelle de l'inspection.",
                            use_container_width=True
                        )
                        st.write(guide_item["description"])
                        if guide_item["causes"]:
                            st.markdown("**Causes possibles**")
                            for cause in guide_item["causes"]:
                                st.markdown(f"- {cause}")
                        st.markdown("**Actions recommandées**")
                        for action in guide_item["actions"]:
                            st.markdown(f"- {action}")
                        st.warning(guide_item["note"])

            csv_data = details.to_csv(index=False).encode("utf-8")

            st.download_button(
                "⬇️ Download Detection Results CSV",
                csv_data,
                "welding_detection.csv",
                "text/csv"
            )

        else:
            st.success(
                "No objects detected at the selected confidence threshold."
            )

        # PDF inspection report
        st.divider()
        st.markdown("### 📄 Inspection Report")

        pdf_data = generate_pdf_report(data)

        st.download_button(
            label="📥 Download Inspection Report (PDF)",
            data=pdf_data,
            file_name="WeldVision_Inspection_Report.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
            key="download_inspection_pdf"
        )


# ==========================================
# PAGE 3 - DEFECT ANALYTICS
# ==========================================

elif page == "📊 Defect Analytics":

    st.subheader("📊 Welding Defect Analytics")

    if not st.session_state.history:
        st.info(
            "Run some image inspections first to generate analytics."
        )

    else:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.metric(
            "Total Inspected Images",
            len(history_df)
        )

        st.metric(
            "Total Detected Defects",
            int(history_df["defects"].sum())
        )

        fig = px.bar(
            history_df,
            x="image",
            y="detections",
            color="defects",
            title="Detections by Image"
        )

        fig.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFF9F7",
            plot_bgcolor="#FFFFFF",
                font_color="#514B5E"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        fig2 = px.line(
            history_df,
            x="date",
            y="average_confidence",
            markers=True,
            title="Average Confidence by Inspection"
        )

        fig2.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFF9F7",
            plot_bgcolor="#FFFFFF",
                font_color="#514B5E"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

# ==========================================

# ==========================================
# PAGE 4 - MODEL PERFORMANCE
# ==========================================

elif page == "🧠 Model Performance":

    st.subheader("🧠 Model Performance")

    st.write("YOLOv8n-Seg Training Evaluation")
    st.success("Displaying saved evaluation results - Train 5")

    # Overall Model Metrics
    st.markdown("### Overall Performance")

    metrics = [
        ("Box Precision", 66.6),
        ("Box Recall", 56.1),
        ("Box mAP50", 61.4),
        ("Box mAP50-95", 34.9),
        ("Mask Precision", 62.5),
        ("Mask Recall", 53.3),
        ("Mask mAP50", 55.3),
        ("Mask mAP50-95", 25.0)
    ]

    cols = st.columns(4)

    for i, (label, value) in enumerate(metrics):
        cols[i % 4].metric(
            label,
            f"{value:.1f}%"
        )

    st.divider()

    # Mask Performance by Class
    st.markdown("### Mask mAP50 by Welding Class")

    class_results = {
        "Welding Class": [
            "Bad Welding",
            "Crack",
            "Good Welding",
            "Porosity",
            "Reinforcement",
            "Spatters"
        ],
        "mAP50 (%)": [
            67.4,
            50.0,
            71.9,
            45.8,
            53.6,
            43.3
        ]
    }

    class_df = pd.DataFrame(class_results)

    fig = px.bar(
        class_df,
        x="Welding Class",
        y="mAP50 (%)",
        color="mAP50 (%)",
        text="mAP50 (%)",
        title="Segmentation Performance by Class",
        range_y=[0, 100]
    )

    fig.update_traces(texttemplate="%{text:.1f}%")

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFF9F7",
        plot_bgcolor="#FFFFFF",
                font_color="#514B5E"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # Model Information
    st.markdown("### Model Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Model", "YOLOv8n-Seg")
    col2.metric("Number of Classes", "6")
    col3.metric("Training Run", "Train 5")

    st.info(
        "These values are the previously recorded evaluation "
        "results of Train 5. Original training curves are not "
        "available because results.csv is missing."
    )


# ==========================================
# PAGE 5 - INSPECTION HISTORY
# ==========================================

elif page == "📁 Inspection History":

    st.subheader("📁 Inspection History")

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True
        )

        csv = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Export History CSV",
            csv,
            "inspection_history.csv",
            "text/csv"
        )

        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.session_state.last_result = None
            st.rerun()

    else:
        st.info("No inspection history available yet.")

# ==========================================
# PAGE 6 - GUIDE DES SOLUTIONS
# ==========================================

elif page == "🛠️ Guide des solutions":

    st.subheader("🛠️ Guide des solutions aux défauts de soudage")
    st.write(
        "Guide pédagogique présentant les défauts reconnus par le modèle, "
        "leurs causes possibles et les actions correctives à envisager."
    )

    st.info(
        "Les illustrations sont des schémas pédagogiques et non des photographies réelles. "
        "Les actions proposées sont indicatives : toute décision de réparation ou "
        "d’acceptation doit respecter la norme applicable, le DMOS/WPS approuvé et "
        "la validation d’un personnel qualifié."
    )

    selected_defect = st.selectbox(
        "Sélectionner une classe de soudage",
        CLASS_NAMES,
        format_func=lambda name: (
            f"{DEFECT_GUIDE[name]['french_name']} ({name})"
        ),
        key="solution_guide_class"
    )

    guide_item = DEFECT_GUIDE[selected_defect]
    col_image, col_info = st.columns([1.05, 1.4])

    with col_image:
        st.image(
            make_defect_illustration(selected_defect),
            caption="Schéma illustratif - pas une photographie réelle",
            use_container_width=True
        )

    with col_info:
        st.markdown(f"### {guide_item['french_name']}")
        st.caption(f"Classe du modèle : {selected_defect}")
        st.write(guide_item["description"])

        st.markdown("**Causes possibles**")
        if guide_item["causes"]:
            for cause in guide_item["causes"]:
                st.markdown(f"- {cause}")
        else:
            st.write(
                "Cette classe correspond à un aspect visuel jugé satisfaisant "
                "par le modèle ; elle ne constitue pas une certification."
            )

    st.divider()
    st.markdown("### ✅ Actions correctives / contrôles recommandés")
    for index, action in enumerate(guide_item["actions"], start=1):
        st.markdown(f"**{index}.** {action}")

    st.warning(guide_item["note"])

    st.markdown("### Rappel important sur la qualité")
    st.write(
        "Le modèle effectue une classification visuelle. Il ne vérifie pas à lui seul "
        "la conformité de la soudure à un code ou à une norme et ne prescrit pas une "
        "réparation. L’acceptation finale et toute réparation doivent suivre les "
        "spécifications applicables, un DMOS/WPS ou DMOS de réparation approuvé, "
        "ainsi que les contrôles réalisés par du personnel qualifié."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    "<center>WeldVision AI | YOLOv8-Seg | "
    "Intelligent Industrial Quality Inspection</center>",
    unsafe_allow_html=True
)
