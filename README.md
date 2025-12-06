# 🔍 OCR App - Extraction Intelligente de Documents

Application Streamlit puissante pour l'extraction automatique d'informations à partir de cartes d'identité, factures, reçus et autres documents avec **reconnaissance faciale** et **formulaire éditable**.

## ✨ Fonctionnalités

- 🪪 **Extraction Recto-Verso** : Support complet des cartes d'identité avec analyse des deux faces
- 📸 **Reconnaissance Faciale** : Extraction automatique de la photo d'identité via OpenCV
- 📝 **Formulaire Éditable** : Interface intuitive pour corriger les données extraites
- 🌍 **Multi-Pays** : Compatible avec tous les formats de cartes d'identité internationales
- 💾 **Sauvegarde Complète** : Export en JSON, Markdown et images
- 🤖 **IA Visuelle** : Utilisation de Llama 4 via Groq pour une extraction précise

## 📦 Installation

### Prérequis

```bash
Python 3.8+
pip
```

### Étapes d'installation

1. **Cloner le repository**
```bash
git clone https://github.com/Daricha05/ocr-docs.git
cd ocr-app
```

2. **Installer les dépendances**
```bash
pip install -r requirements.txt
```

3. **Configurer les secrets Streamlit**

Créer un fichier `.streamlit/secrets.toml` :
```toml
GROQ_API_KEY = "votre_clé_api_groq"
```

## 🚀 Utilisation

### Lancer l'application

```bash
streamlit run app.py
```

### Workflow

1. **Choisir le type de document** :
   - Document simple (une seule image)
   - Carte d'identité Recto-Verso (deux images)

2. **Upload des images** :
   - Formats supportés : PNG, JPG, JPEG, WEBP

3. **Extraction automatique** :
   - OCR avec IA visuelle
   - Détection et extraction de la photo du visage
   - Structuration des données en JSON

4. **Édition des données** :
   - Modifier les informations dans le formulaire
   - Corriger les erreurs éventuelles

5. **Sauvegarde** :
   - Export JSON, Markdown
   - Téléchargement de la photo extraite
   - Archivage automatique dans `documents_sauvegardes/`

## 📋 Dépendances principales

```
streamlit>=1.28.0
groq>=0.4.0
Pillow>=10.0.0
opencv-python>=4.8.0
numpy>=1.24.0
```

## 🗂️ Structure du projet

```
ocr-app/
├── app.py                      # Application principale
├── requirements.txt            # Dépendances Python
├── .streamlit/
│   └── secrets.toml           # Clés API (non versionné)
├── documents_sauvegardes/     # Dossier de sauvegarde
│   └── YYYYMMDD_HHMMSS_*/     # Dossiers par document
│       ├── image_recto.jpg
│       ├── image_verso.jpg
│       ├── photo_identite.jpg
│       ├── document.json
│       └── resultat.md
└── README.md
```

## 🔑 Configuration de l'API Groq

1. Créer un compte sur [Groq Cloud](https://console.groq.com/)
2. Générer une clé API
3. Ajouter la clé dans `.streamlit/secrets.toml`

## 📊 Formats de sortie

### JSON
```json
{
  "type_document": "Carte d'Identité - Recto-Verso",
  "pays": "Madagascar",
  "numero_carte": "112 203 601 234",
  "nom": "ANDRIAMANALINA",
  "prenoms": "Johnny Richard",
  "date_naissance": "15/03/1995",
  "photo_identite_path": "./photo_identite.jpg"
}
```

### Markdown
Rapport structuré avec toutes les informations extraites.

### Images
- Images originales (recto/verso)
- Photo d'identité extraite

## 🛠️ Technologies utilisées

- **Streamlit** : Interface web interactive
- **Groq API** : IA visuelle (Llama 4)
- **OpenCV** : Détection et extraction de visages
- **Pillow** : Traitement d'images
- **NumPy** : Manipulation de données