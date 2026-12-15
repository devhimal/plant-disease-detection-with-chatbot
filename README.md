# PlantCare AI - Plant Disease Detection & AI Agricultural Assistant

Deep-learning leaf disease detector with a TensorFlow/Keras CNN (MobileNetV2 transfer learning), an AI-powered agricultural chatbot using NVIDIA NIM (Nemotron-3-Nano), and a Streamlit dashboard.

## Features

### 🔍 CNN Disease Detection
- **MobileNetV2 transfer learning** for leaf disease classification
- **17 classes** across Tomato (10), Potato (3), and Corn (4)
- Training with Adam optimizer, categorical cross-entropy, class weights
- EarlyStopping, ModelCheckpoint, ReduceLROnPlateau callbacks
- Best model saved to `models/plant_disease_model.keras`
- Test-set evaluation with confusion matrix, classification report, and training curves

### 🤖 AI Agricultural Assistant (PlantCare AI Assistant)
- **NVIDIA NIM API** with `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`
- **Streaming responses** for real-time chat
- **Conversation history** maintained during the session
- **CNN detection context** automatically passed to the chatbot — no need to repeat the disease name
- **Disease-specific suggested questions** based on the latest detection
- **Secure API key management** via `.env` (never hardcoded)

### 📱 Streamlit Dashboard
- Upload leaf images (JPG, JPEG, PNG)
- Color-coded result cards (green = healthy, red = diseased)
- Confidence score and progress bar
- Symptom, Cause, Prevention, Management tabs
- Top-3 alternative predictions
- Chatbot section at the bottom of the page

## Supported Classes (17)

| Plant | Classes |
|-------|---------|
| Tomato (10) | Bacterial spot, Early blight, Late blight, Leaf mold, Septoria leaf spot, Spider mites, Target spot, Yellow leaf curl virus, Mosaic virus, Healthy |
| Potato (3) | Early blight, Late blight, Healthy |
| Corn / Maize (4) | Gray leaf spot, Common rust, Northern leaf blight, Healthy |

## Project Structure

```
PlantCare AI/
├── app.py                          # Streamlit dashboard (CNN + Chatbot)
├── requirements.txt                # Python dependencies
├── .env                            # NVIDIA API key (create from .env.example, never commit)
├── .env.example                    # API key template (no real credentials)
├── .gitignore                      # Git ignore rules
├── README.md                       # This file
├── PLANTCARE_AI_PRESENTATION.md    # Slide deck content for PPT
├── dataset/                        # PlantVillage dataset (place here, not committed)
├── models/                         # Trained models & checkpoints (not committed)
│   ├── plant_disease_model.keras   # Best CNN model
│   └── checkpoints/
├── config/                         # Generated labels & splits (at runtime)
│   ├── class_labels.json
│   └── splits.csv
├── results/                        # Generated outputs (at runtime)
│   ├── confusion_matrix.png
│   ├── classification_report.txt
│   ├── training_history.png
│   └── dataset_summary.json
└── src/
    ├── __init__.py
    ├── config.py                   # Paths and constants
    ├── data_preprocessing.py       # Dataset discovery, validation, splitting, tf.data
    ├── models.py                   # MobileNetV2 and custom CNN builders
    ├── train_cnn.py                # CNN training script
    ├── train_ann.py                # ANN baseline
    ├── evaluate.py                 # Test-set evaluation
    ├── predict.py                  # Reusable prediction module
    ├── disease_information.py      # Symptoms, causes, prevention, management
    ├── utils.py                    # Hardware, labels, metrics, plotting
    ├── verify.py                   # Verification script
    ├── final_report.py             # Final report generator
    └── chatbot/
        ├── __init__.py
        ├── prompts.py              # System prompt, welcome message, suggestions
        ├── conversation.py         # Conversation history management
        ├── nvidia_client.py        # NVIDIA NIM API client (streaming, error handling)
        └── assistant.py            # Chat processing with CNN context integration
```

## Installation

### 1. Clone / Extract the project

### 2. Create virtual environment
```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure NVIDIA API key
Copy `.env.example` to `.env` and add your NVIDIA API key:
```bash
cp .env.example .env
# Edit .env and set: NVIDIA_API_KEY=your_api_key_here
```
Get your free API key from [NVIDIA Build](https://build.nvidia.com/).

> **Security:** Never commit `.env` with a real key. It is listed in `.gitignore`.

## Usage

### Step 1: Prepare the dataset
Place the PlantVillage dataset inside `dataset/` (any nesting is fine; class folders such as `Tomato___Early_blight` are found automatically).

```bash
# Example using Kaggle CLI (requires kaggle.json credentials)
kaggle datasets download -d abdallahalidev/plantvillage-dataset -p dataset --unzip
```

### Step 2: Preprocess the data
```bash
python -m src.data_preprocessing
```
This discovers classes, validates images, removes duplicates, creates 70/15/15 splits, and saves labels.

For weak machines, use a subset:
```bash
python -m src.data_preprocessing --limit-per-class 300
```

### Step 3: Train the CNN
```bash
# MobileNetV2 transfer learning (recommended)
python -m src.train_cnn

# Custom CNN from scratch
python -m src.train_cnn --arch custom

# Train for specific epochs
python -m src.train_cnn --epochs 4
```

### Step 4: Evaluate (runs automatically after training)
```bash
python -m src.evaluate
python -m src.final_report
```

### Step 5: Run the dashboard
```bash
streamlit run app.py
```
Open http://localhost:8502 in your browser.

### Step 6: Use the chatbot
- Upload a leaf image and click **Detect Disease**
- The **PlantCare AI Assistant** section appears at the bottom
- It already knows your CNN detection result
- Ask questions like "How do I treat Early Blight?" or "How can I prevent it?"

## Chatbot Commands / Suggested Questions

After a detection, suggested questions appear:
- How do I treat [Disease]?
- What causes [Disease]?
- Can [Disease] spread to other plants?
- How can I prevent [Disease] next season?

General suggestions:
- What disease does my plant have?
- How can I prevent this disease?
- What are the symptoms?
- Can you suggest organic treatments?
- How can I improve my crop health?

## Verification
```bash
python -m src.verify
```
Checks split integrity, labels, model loading, real predictions, and dashboard result files.

## Security

- `NVIDIA_API_KEY` is loaded from `.env` using `python-dotenv`
- `.env` is in `.gitignore` — never committed
- `.env.example` provides a template without real credentials
- API key is never logged, printed, or included in chatbot responses

## Requirements

- Python 3.10–3.12 recommended (tested on 3.14)
- TensorFlow >= 2.16
- Streamlit >= 1.30
- See `requirements.txt` for full list

## Hardware

- Minimum 8 GB RAM
- GPU optional but recommended for faster training
- Use `--limit-per-class` and smaller `--batch-size` on low-memory machines

## License

This project is for educational purposes. Treatment recommendations are general guidance — always consult local agricultural extension services before applying treatments.

## Presentation

A PowerPoint-ready slide deck is available at `PLANTCARE_AI_PRESENTATION.md`.
# plant-disease-detection-with-chatbot
# plant-disease-detection-with-chatbot
# plant-disease-detection-with-chatbot
