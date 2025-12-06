import streamlit as st
from groq import Groq
from PIL import Image, ImageDraw
import base64
import json
import os
from datetime import datetime
import io
import cv2
import numpy as np

# CONFIGURATION
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]

st.set_page_config(
    page_title="OCR APP",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Extraction de texte/informations")
st.markdown("**Carte d'Identité • Factures • Reçus • Photos,etc**")

SAVE_ROOT = "documents_sauvegardes"
os.makedirs(SAVE_ROOT, exist_ok=True)

def extract_face_from_id_card(image_bytes):
    """Extrait la photo du visage de la carte d'identité en utilisant la détection de visage"""
    try:
        # Convertir les bytes en image PIL
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convertir en array numpy pour OpenCV
        img_array = np.array(image)
        
        # Convertir RGB en BGR pour OpenCV
        if len(img_array.shape) == 3 and img_array.shape[2] == 3:
            img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        else:
            img_cv = img_array
        
        # Charger le classificateur de visages Haar Cascade
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Convertir en niveaux de gris pour la détection
        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
        
        # Détecter les visages
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50)
        )
        
        if len(faces) > 0:
            # Prendre le premier visage détecté (généralement le plus grand)
            x, y, w, h = faces[0]
            
            # Ajouter une marge autour du visage (15%)
            margin = int(w * 0.15)
            x_start = max(0, x - margin)
            y_start = max(0, y - margin)
            x_end = min(img_array.shape[1], x + w + margin)
            y_end = min(img_array.shape[0], y + h + margin)
            
            # Extraire la région du visage
            face_img = img_array[y_start:y_end, x_start:x_end]
            
            # Convertir en image PIL
            face_pil = Image.fromarray(face_img)
            
            # Convertir en bytes pour sauvegarde
            face_buffer = io.BytesIO()
            face_pil.save(face_buffer, format='JPEG')
            face_bytes = face_buffer.getvalue()
            
            return {
                "photo_detectee": True,
                "image": face_pil,
                "bytes": face_bytes,
                "position": f"x:{x}, y:{y}, largeur:{w}, hauteur:{h}",
                "nb_visages": len(faces)
            }
        
        return {"photo_detectee": False, "message": "Aucun visage détecté"}
        
    except Exception as e:
        st.warning(f"Erreur lors de l'extraction de la photo : {str(e)}")
        return {"photo_detectee": False, "erreur": str(e)}

# SIDEBAR
with st.sidebar:
    st.header("Upload & Actions")
    
    # Choix du type de document
    doc_type = st.radio(
        "Type de document",
        ["Document simple", "Carte d'identité Recto-Verso"],
        help="Pour les cartes d'identité, vous pourrez charger le recto et le verso"
    )
    
    if doc_type == "Carte d'identité Recto-Verso":
        st.subheader("Recto de la carte")
        uploaded_recto = st.file_uploader(
            "Chargez le RECTO", 
            type=["png", "jpg", "jpeg", "webp"],
            key="recto"
        )
        
        st.subheader("Verso de la carte")
        uploaded_verso = st.file_uploader(
            "Chargez le VERSO", 
            type=["png", "jpg", "jpeg", "webp"],
            key="verso"
        )
        
        col1, col2 = st.columns(2)
        with col1:
            if uploaded_recto:
                image_recto = Image.open(uploaded_recto)
                st.image(image_recto, caption="Recto", use_container_width=True)
        with col2:
            if uploaded_verso:
                image_verso = Image.open(uploaded_verso)
                st.image(image_verso, caption="Verso", use_container_width=True)
        
        if st.button("Extraire Carte d'identité Recto-Verso", type="primary", use_container_width=True):
            if not uploaded_recto or not uploaded_verso:
                st.error("Veuillez charger les deux faces de la carte d'identité")
            else:
                with st.spinner("Analyse en cours avec l'IA visuelle..."):
                    try:
                        # Traitement RECTO
                        image_bytes_recto = uploaded_recto.getvalue()
                        base64_recto = base64.b64encode(image_bytes_recto).decode("utf-8")
                        
                        # Traitement VERSO
                        image_bytes_verso = uploaded_verso.getvalue()
                        base64_verso = base64.b64encode(image_bytes_verso).decode("utf-8")
                        
                        client = Groq(api_key=GROQ_API_KEY)
                        
                        # Extraction de la photo du visage
                        st.info("Extraction de la photo d'identité...")
                        face_data = extract_face_from_id_card(image_bytes_recto)
                        
                        # Extraction RECTO
                        st.info("Analyse du recto...")
                        chat_recto = client.chat.completions.create(
                            messages=[{
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": """
Tu es un expert OCR spécialisé dans l'extraction d'informations des cartes d'identité de tous pays (RECTO uniquement).

Réponds **uniquement en français** avec :
1. D'abord un beau texte en Markdown bien structuré
2. Ensuite **obligatoirement** un bloc JSON complet comme ceci :

```json
{
  "type_document": "Carte d'Identité - RECTO",
  "pays": "Madagascar",
  "numero_carte": "112 203 601 234",
  "nom": "RAKOTO",
  "prenoms": "Jean Paul",
  "date_naissance": "15/03/1995",
  "lieu_naissance": "Antananarivo",
  "sexe": "M",
  "nationalite": "Malagasy",
  "date_delivrance": "10/05/2023",
  "date_expiration": "10/05/2033",
  "taille": "170 cm",
  "groupe_sanguin": "O+",
  "texte_brut_recto": "tout le texte extrait du recto..."
}
```

Adapte les champs selon le pays détecté. Le bloc ```json doit toujours exister, même si certaines données sont inconnues → mets "".
"""},
                                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_recto}"}},
                                ],
                            }],
                            model="meta-llama/llama-4-scout-17b-16e-instruct",
                            temperature=0.2,
                            max_tokens=2048,
                        )
                        
                        response_recto = chat_recto.choices[0].message.content
                        
                        # Extraction VERSO
                        st.info("Analyse du verso...")
                        chat_verso = client.chat.completions.create(
                            messages=[{
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": """
Tu es un expert OCR spécialisé dans l'extraction d'informations des cartes d'identité de tous pays (VERSO uniquement).

Réponds **uniquement en français** avec :
1. D'abord un beau texte en Markdown bien structuré
2. Ensuite **obligatoirement** un bloc JSON complet comme ceci :

```json
{
  "type_document": "Carte d'Identité - VERSO",
  "adresse": "Lot IIY 45 Bis Ampasampito",
  "ville": "Antananarivo",
  "code_postal": "101",
  "region": "Analamanga",
  "autorite_delivrance": "Chef de District d'Antananarivo",
  "mentions_supplementaires": "Code-barres, QR code, hologramme...",
  "texte_brut_verso": "tout le texte extrait du verso..."
}
```

Adapte les champs selon le pays et les informations présentes. Le bloc ```json doit toujours exister, même si certaines données sont inconnues → mets "".
"""},
                                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_verso}"}},
                                ],
                            }],
                            model="meta-llama/llama-4-scout-17b-16e-instruct",
                            temperature=0.2,
                            max_tokens=2048,
                        )
                        
                        response_verso = chat_verso.choices[0].message.content
                        
                        # Parse RECTO
                        if "```json" in response_recto:
                            parts = response_recto.split("```json")
                            markdown_recto = parts[0].strip()
                            json_recto = parts[1].split("```")[0].strip()
                        else:
                            markdown_recto = response_recto
                            json_recto = '{"type_document": "Carte d\'Identité - RECTO", "texte_brut_recto": ""}'
                        
                        # Parse VERSO
                        if "```json" in response_verso:
                            parts = response_verso.split("```json")
                            markdown_verso = parts[0].strip()
                            json_verso = parts[1].split("```")[0].strip()
                        else:
                            markdown_verso = response_verso
                            json_verso = '{"type_document": "Carte d\'Identité - VERSO", "texte_brut_verso": ""}'
                        
                        try:
                            data_recto = json.loads(json_recto)
                            data_verso = json.loads(json_verso)
                            
                            # Fusion des données
                            extracted_data = {**data_recto, **data_verso}
                            extracted_data["type_document"] = "Carte d'Identité - Recto-Verso"
                            
                        except Exception as e:
                            extracted_data = {
                                "type_document": "Carte d'Identité - Erreur parsing",
                                "erreur": str(e)
                            }
                        
                        # Markdown combiné
                        markdown_text = f"""## 🪪 Carte d'Identité - Extraction Complète

### RECTO
{markdown_recto}

---

### VERSO
{markdown_verso}
"""
                        
                        # Sauvegarde dans session_state
                        st.session_state.ocr_result = markdown_text
                        st.session_state.extracted_data = extracted_data
                        st.session_state.face_data = face_data
                        st.session_state.image_bytes_recto = image_bytes_recto
                        st.session_state.image_bytes_verso = image_bytes_verso
                        st.session_state.original_filename_recto = uploaded_recto.name
                        st.session_state.original_filename_verso = uploaded_verso.name
                        st.session_state.is_recto_verso = True
                        st.session_state.show_form = True
                        
                        st.success("Extraction recto-verso terminée !")
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"Erreur : {str(e)}")
    
    else:  # Document simple
        uploaded_file = st.file_uploader(
            "Chargez une image", 
            type=["png", "jpg", "jpeg", "webp"]
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Image chargée", use_container_width=True)
            
            if st.button("Extraire le Texte", type="primary", use_container_width=True):
                with st.spinner("Analyse en cours avec l'IA visuelle..."):
                    try:
                        image_bytes = uploaded_file.getvalue()
                        base64_image = base64.b64encode(image_bytes).decode("utf-8")
                        
                        client = Groq(api_key=GROQ_API_KEY)
                        
                        # Extraction de la photo du visage pour les cartes d'identité
                        st.info("📸 Recherche de photo d'identité...")
                        face_data = extract_face_from_id_card(image_bytes)
                        
                        chat_completion = client.chat.completions.create(
                            messages=[{
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": """
Tu es un expert OCR spécialisé dans les documents de tous pays (cartes d'identité, factures, reçus...).

Réponds **uniquement en français** avec :
1. D'abord un beau texte en Markdown bien structuré
2. Ensuite **obligatoirement** un bloc JSON complet comme ceci :

```json
{
  "type_document": "Carte d'Identité",
  "pays": "Madagascar",
  "numero_carte": "112 203 601 234",
  "nom": "RAKOTO",
  "prenoms": "Jean Paul",
  "date_naissance": "15/03/1995",
  "lieu_naissance": "Antananarivo",
  "sexe": "M",
  "date_delivrance": "10/05/2023",
  "date_expiration": "10/05/2033",
  "adresse": "Lot IIY 45 Bis Ampasampito",
  "texte_brut": "tout le texte extrait de l'image..."
}
```

Adapte les champs selon le type de document et le pays. Le bloc ```json doit toujours exister, même si certaines données sont inconnues → mets "".
"""},
                                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                                ],
                            }],
                            model="meta-llama/llama-4-scout-17b-16e-instruct",
                            temperature=0.2,
                            max_tokens=2048,
                        )
                        
                        response = chat_completion.choices[0].message.content
                        
                        # Séparation Markdown et JSON
                        if "```json" in response:
                            parts = response.split("```json")
                            markdown_text = parts[0].strip()
                            json_text = parts[1].split("```")[0].strip()
                        else:
                            markdown_text = response
                            json_text = '{"type_document": "Document inconnu", "texte_brut": "' + response.replace('"', '\\"') + '"}'
                        
                        try:
                            extracted_data = json.loads(json_text)
                        except Exception:
                            extracted_data = {"type_document": "Erreur parsing", "texte_brut": response}
                        
                        # Sauvegarde dans session_state
                        st.session_state.ocr_result = markdown_text
                        st.session_state.extracted_data = extracted_data
                        st.session_state.face_data = face_data
                        st.session_state.image_bytes = image_bytes
                        st.session_state.original_filename = uploaded_file.name
                        st.session_state.is_recto_verso = False
                        st.session_state.show_form = True
                        
                        st.success("Extraction terminée !")
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"Erreur : {str(e)}")
    
    st.divider()
    
    if st.button("Effacer tout", use_container_width=True):
        for key in list(st.session_state.keys()):
            if key != "GROQ_API_KEY":
                del st.session_state[key]
        st.rerun()

# RÉSULTATS ET FORMULAIRE
if "ocr_result" in st.session_state:
    st.success("Extraction réussie !")
    
    # Afficher la photo extraite si disponible
    if "face_data" in st.session_state and st.session_state.face_data.get("photo_detectee"):
        st.subheader("Photo d'identité extraite")
        col_photo, col_info = st.columns([1, 3])
        
        with col_photo:
            face_image = st.session_state.face_data.get("image")
            if face_image:
                st.image(face_image, caption="Photo extraite", use_container_width=True)
                
                # Bouton de téléchargement de la photo
                face_bytes = st.session_state.face_data.get("bytes")
                if face_bytes:
                    st.download_button(
                        "Télécharger la photo",
                        data=face_bytes,
                        file_name="photo_identite.jpg",
                        mime="image/jpeg",
                        use_container_width=True
                    )
        
        with col_info:
            st.info(f"""
**Détection réussie !**
- Nombre de visages détectés : {st.session_state.face_data.get('nb_visages', 1)}
- Position : {st.session_state.face_data.get('position', 'N/A')}
            """)
    elif "face_data" in st.session_state:
        st.warning(f"{st.session_state.face_data.get('message', 'Aucune photo détectée')}")
    
    st.divider()
    
    # TABS pour organiser l'affichage
    tab1, tab2, tab3 = st.tabs(["Formulaire Éditable", "Résultat Markdown", "Actions"])
    
    with tab1:
        st.subheader("Modifier les informations extraites")
        
        # Créer un formulaire éditable
        data = st.session_state.extracted_data.copy()
        
        with st.form("edit_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                if "pays" in data:
                    data["pays"] = st.text_input("🌍 Pays", value=data.get("pays", ""))
                if "numero_carte" in data or "numero_cin" in data:
                    key = "numero_carte" if "numero_carte" in data else "numero_cin"
                    data[key] = st.text_input("🔢 Numéro", value=data.get(key, ""))
                if "nom" in data:
                    data["nom"] = st.text_input("👤 Nom", value=data.get("nom", ""))
                if "prenoms" in data:
                    data["prenoms"] = st.text_input("👤 Prénom(s)", value=data.get("prenoms", ""))
                if "sexe" in data:
                    sexe_options = ["", "M", "F", "Autre"]
                    current_sexe = data.get("sexe", "")
                    data["sexe"] = st.selectbox("⚧ Sexe", options=sexe_options, index=sexe_options.index(current_sexe) if current_sexe in sexe_options else 0)
                if "date_naissance" in data:
                    data["date_naissance"] = st.text_input("🎂 Date de naissance", value=data.get("date_naissance", ""))
                if "lieu_naissance" in data:
                    data["lieu_naissance"] = st.text_input("📍 Lieu de naissance", value=data.get("lieu_naissance", ""))
            
            with col2:
                if "nationalite" in data:
                    data["nationalite"] = st.text_input("🏳️ Nationalité", value=data.get("nationalite", ""))
                if "date_delivrance" in data:
                    data["date_delivrance"] = st.text_input("📅 Date de délivrance", value=data.get("date_delivrance", ""))
                if "date_expiration" in data:
                    data["date_expiration"] = st.text_input("📅 Date d'expiration", value=data.get("date_expiration", ""))
                if "taille" in data:
                    data["taille"] = st.text_input("📏 Taille", value=data.get("taille", ""))
                if "groupe_sanguin" in data:
                    data["groupe_sanguin"] = st.text_input("🩸 Groupe sanguin", value=data.get("groupe_sanguin", ""))
                if "adresse" in data:
                    data["adresse"] = st.text_area("🏠 Adresse", value=data.get("adresse", ""), height=100)
            
            # Champs supplémentaires
            with st.expander("Autres informations"):
                col3, col4 = st.columns(2)
                with col3:
                    if "ville" in data:
                        data["ville"] = st.text_input("Ville", value=data.get("ville", ""))
                    if "code_postal" in data:
                        data["code_postal"] = st.text_input("Code postal", value=data.get("code_postal", ""))
                    if "region" in data:
                        data["region"] = st.text_input("Région", value=data.get("region", ""))
                with col4:
                    if "autorite_delivrance" in data:
                        data["autorite_delivrance"] = st.text_input("Autorité de délivrance", value=data.get("autorite_delivrance", ""))
                    if "mentions_supplementaires" in data:
                        data["mentions_supplementaires"] = st.text_area("Mentions supplémentaires", value=data.get("mentions_supplementaires", ""), height=80)
            
            submitted = st.form_submit_button("Enregistrer les modifications", type="primary", use_container_width=True)
            
            if submitted:
                st.session_state.extracted_data = data
                st.success("Modifications enregistrées !")
                st.rerun()
    
    with tab2:
        st.markdown(st.session_state.ocr_result)
    
    with tab3:
        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "Télécharger le texte (MD)",
                data=st.session_state.ocr_result,
                file_name="resultat.md",
                mime="text/markdown",
                use_container_width=True
            )
        with col2:
            st.download_button(
                "Télécharger les données (JSON)",
                data=json.dumps(st.session_state.extracted_data, indent=2, ensure_ascii=False),
                file_name="document.json",
                mime="application/json",
                use_container_width=True
            )
        
        st.divider()
        
        # ENREGISTRER
        if st.button("Enregistrer le document définitivement", type="primary", use_container_width=True):
            with st.spinner("Sauvegarde en cours..."):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                doc_type_str = str(st.session_state.extracted_data.get("type_document", "Document")).replace(" ", "_")
                numero = str(st.session_state.extracted_data.get("numero_carte", st.session_state.extracted_data.get("numero_cin", "unknown")))[:30].replace(" ", "_")
                folder_name = f"{timestamp}_{doc_type_str}_{numero}"
                folder_path = os.path.join(SAVE_ROOT, folder_name)
                os.makedirs(folder_path, exist_ok=True)
                
                # Sauvegarde de la photo extraite
                if "face_data" in st.session_state and st.session_state.face_data.get("photo_detectee"):
                    face_path = os.path.join(folder_path, "photo_identite.jpg")
                    with open(face_path, "wb") as f:
                        f.write(st.session_state.face_data.get("bytes"))
                else:
                    face_path = None
                
                # Sauvegarde image(s)
                if st.session_state.get("is_recto_verso", False):
                    # Recto-Verso
                    recto_path = os.path.join(folder_path, "image_recto.jpg")
                    with open(recto_path, "wb") as f:
                        f.write(st.session_state.image_bytes_recto)
                    
                    verso_path = os.path.join(folder_path, "image_verso.jpg")
                    with open(verso_path, "wb") as f:
                        f.write(st.session_state.image_bytes_verso)
                    
                    data = st.session_state.extracted_data.copy()
                    data.update({
                        "dossier": folder_path,
                        "image_recto_path": recto_path,
                        "image_verso_path": verso_path,
                        "photo_identite_path": face_path,
                        "fichier_recto": st.session_state.original_filename_recto,
                        "fichier_verso": st.session_state.original_filename_verso,
                        "date_sauvegarde": datetime.now().isoformat()
                    })
                else:
                    # Document simple
                    image_path = os.path.join(folder_path, "image_originale.jpg")
                    with open(image_path, "wb") as f:
                        f.write(st.session_state.image_bytes)
                    
                    data = st.session_state.extracted_data.copy()
                    data.update({
                        "dossier": folder_path,
                        "image_path": image_path,
                        "photo_identite_path": face_path,
                        "fichier_original": st.session_state.original_filename,
                        "date_sauvegarde": datetime.now().isoformat()
                    })
                
                # Sauvegarde JSON
                with open(os.path.join(folder_path, "document.json"), "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                
                # Sauvegarde Markdown
                with open(os.path.join(folder_path, "resultat.md"), "w", encoding="utf-8") as f:
                    f.write(st.session_state.ocr_result)
                
                st.session_state.doc_folder = folder_path
                st.success("Document sauvegardé avec succès !")
                st.balloons()
                st.code(folder_path, language="text")
        
        st.info(f"Total : {len(os.listdir(SAVE_ROOT))} document(s) sauvegardé(s)")
else:
    st.info("Importez une image pour commencer l'extraction")