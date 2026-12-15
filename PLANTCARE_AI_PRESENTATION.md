# PlantCare AI - Plant Disease Detection & Agricultural Assistant

## Presentation Content for PowerPoint

---

## Slide 1: Title Slide

# 🌿 PlantCare AI
### Plant Disease Detection & AI-Powered Agricultural Assistant

**Subtitle:** CNN-based leaf disease detection with NVIDIA Nemotron chatbot integration

- **Project:** Plant Disease Detection System
- **Technology:** TensorFlow/Keras CNN (MobileNetV2 Transfer Learning)
- **AI Assistant:** NVIDIA NIM API (nemotron-3-nano-omni-30b-a3b-reasoning)
- **Interface:** Streamlit Dashboard
- **Supported Plants:** Tomato, Potato, Corn (Maize)

---

## Slide 2: Problem Statement

## Challenges in Agriculture

- Farmers lack instant access to plant disease diagnosis
- Delayed detection leads to crop loss
- Limited access to agricultural experts in rural areas
- Need for instant, reliable disease identification
- Lack of contextual guidance after detection

## Solution: PlantCare AI

- **CNN Model:** Analyzes leaf images and classifies disease
- **AI Assistant:** Provides treatment, prevention, and management advice
- **Integrated System:** Detection → Diagnosis → Expert Guidance in one platform

---

## Slide 3: Project Overview

## What PlantCare AI Does

| Component | Function |
|-----------|----------|
| 📸 Image Upload | Farmer uploads a leaf photo |
| 🧠 CNN Detection | MobileNetV2 classifies plant disease |
| 📊 Result Display | Shows plant, disease, confidence, symptoms |
| 🤖 AI Assistant | NVIDIA Nemotron chatbot answers follow-up questions |
| 🔗 Context Integration | Chatbot auto-receives CNN detection result |

## Supported Classes (17)

- **Tomato (10):** Early Blight, Late Blight, Bacterial Spot, Leaf Mold, Septoria, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy
- **Potato (3):** Early Blight, Late Blight, Healthy
- **Corn (4):** Gray Leaf Spot, Common Rust, Northern Leaf Blight, Healthy

---

## Slide 4: System Architecture

## Architecture Diagram

```
┌─────────────┐      ┌──────────────────┐      ┌─────────────────┐
│   Farmer    │─────▶│  Streamlit App   │─────▶│   CNN Model     │
│  (User)     │      │  (Frontend)      │      │ (MobileNetV2)   │
└─────────────┘      └──────────────────┘      └─────────────────┘
                             │                        │
                             │                        │
                    ┌────────▼────────┐      ┌────────▼────────┐
                    │ AI Chatbot      │◀─────│ Detection Result│
                    │ (NVIDIA NIM)    │      │ (Context)       │
                    └─────────────────┘      └─────────────────┘
```

## Data Flow

1. Farmer uploads leaf image
2. CNN analyzes and predicts disease
3. Result displayed with confidence score
4. Detection context sent to AI Assistant
5. Farmer asks questions → NVIDIA Nemotron responds

---

## Slide 5: Technology Stack

## Frontend & Interface
- **Streamlit** - Web dashboard UI
- **HTML/CSS** - Custom styling
- **Python 3.14** - Backend language

## AI/ML Models
- **TensorFlow 2.22** - Deep learning framework
- **Keras** - Model building & training
- **MobileNetV2** - Transfer learning CNN
- **NVIDIA Nemotron-3-Nano** - LLM for chatbot

## Supporting Libraries
- **NumPy, Pandas** - Data processing
- **Scikit-learn** - Metrics & evaluation
- **Pillow** - Image processing
- **python-dotenv** - Secure API key management
- **Requests** - NVIDIA API communication

---

## Slide 6: Dataset & Preprocessing

## Dataset: PlantVillage

- Source: PlantVillage dataset (lab-style leaf images)
- 17 classes across Tomato, Potato, Corn
- 70/15/15 train-validation-test split
- Stratified splitting to prevent data leakage

## Preprocessing Steps

1. **Class Discovery** - Auto-detects Tomato/Potato/Corn class folders
2. **Image Validation** - Removes corrupted/too-small images
3. **Duplicate Removal** - MD5 hash-based exact duplicate detection
4. **Augmentation** - Random flip, rotation, zoom, contrast, brightness (training only)
5. **Normalization** - Built into model (Rescaling layer)

## Output Files
- `config/class_labels.json` - Class mappings
- `config/splits.csv` - Train/val/test splits
- `results/dataset_summary.json` - Dataset statistics

---

## Slide 7: CNN Model (MobileNetV2)

## Model Architecture

- **Base:** MobileNetV2 (ImageNet pre-trained weights)
- **Transfer Learning:** Freeze base layers, train classification head
- **Fine-tuning:** Unfreeze top layers with low learning rate (1e-5)
- **Input Size:** 224×224×3 RGB images
- **Output:** 17 classes (softmax)

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Loss | Categorical Cross-Entropy |
| Learning Rate | 1e-3 (head), 1e-5 (fine-tune) |
| Callbacks | EarlyStopping, ModelCheckpoint, ReduceLROnPlateau |
| Class Weights | Balanced (handles class imbalance) |
| Best Model | Saved to `models/plant_disease_model.keras` |

---

## Slide 8: AI Chatbot - PlantCare AI Assistant

## Chatbot Features

- **NVIDIA NIM API** - `nemotron-3-nano-omni-30b-a3b-reasoning`
- **Streaming Responses** - Real-time text generation
- **Conversation History** - Maintains context during session
- **CNN Context Integration** - Auto-receives detection results
- **Suggested Questions** - Disease-specific quick prompts

## Security

- ✅ API key stored in `.env` (never hardcoded)
- ✅ `.env` added to `.gitignore`
- ✅ `.env.example` provided without credentials
- ✅ API key never logged or exposed in responses

## Sample Conversation

```
User: "My tomato plant has Early Blight. What does this mean?"
Bot: "Early Blight is a fungal disease causing dark spots with concentric rings..."

User: "How can I prevent it?"
Bot: "1. Avoid watering leaves directly. 2. Remove infected leaves. 3. Maintain spacing..."
```

---

## Slide 9: Key Features

## ✨ Core Features

### Disease Detection
- Upload leaf image (JPG, JPEG, PNG)
- CNN classifies plant species & disease
- Confidence score displayed
- Healthy vs. Diseased status

### AI Agricultural Assistant
- Chat with NVIDIA Nemotron LLM
- Disease-specific suggestions
- Treatment & prevention advice
- Organic & chemical management options

### User Experience
- Clean, responsive dashboard
- Result cards with color-coded status
- Symptom/Cause/Prevention/Management tabs
- Streaming chat responses
- Conversation history maintained

---

## Slide 10: User Interface

## Dashboard Layout

```
┌─────────────────────────────────────────────────────────┐
│  🌿 PlantCare AI              [Model Loaded ✅]         │
├─────────────────┬───────────────────────────────────────┤
│  1. Upload      │  2. Diagnosis Result                  │
│  Leaf Image     │                                       │
│  [Choose File]  │  🍅 Tomato - Early Blight             │
│                 │  Confidence: 94.5%                    │
│  [Detect Disease]│  ┌─────────────────────────────┐     │
│                 │  │ Symptoms  Causes  Prevention │     │
│                 │  │ Management  Top 3 predictions│     │
│                 │  └─────────────────────────────┘     │
├─────────────────┴───────────────────────────────────────┤
│  💬 PlantCare AI Assistant                              │
│  ┌─────────────────────────────────────────────────┐   │
│  │ 🌿 Hello! I'm your PlantCare AI Assistant...    │   │
│  │ 👨‍🌾 How do I treat Early Blight?                │   │
│  │ 🌿 Early Blight is a fungal disease...          │   │
│  └─────────────────────────────────────────────────┘   │
│  [Ask about plant health...] [Send]                     │
└─────────────────────────────────────────────────────────┘
```

---

## Slide 11: Context Integration

## How CNN & Chatbot Work Together

```
Step 1: Farmer uploads leaf image
Step 2: CNN predicts: Tomato - Early Blight - 94.5% confidence
Step 3: Result displayed on dashboard
Step 4: Detection context auto-saved to chatbot session
Step 5: Farmer opens chatbot
Step 6: Chatbot already knows: "Tomato Early Blight"
Step 7: Farmer asks: "How do I treat it?"
Step 8: NVIDIA Nemotron answers with disease-specific advice
```

## Benefits

- Farmer doesn't need to repeat disease name
- Context-aware responses
- Accurate advice based on actual detection
- Seamless user experience

---

## Slide 12: Testing & Results

## Model Performance

| Metric | Value |
|--------|-------|
| Architecture | MobileNetV2 Transfer Learning |
| Classes | 17 |
| Training Epochs | 4 |
| Validation Accuracy | ~73% |
| Best Model | `plant_disease_model.keras` |

## Chatbot Testing Scenarios

1. ✅ Welcome message displays on open
2. ✅ General agricultural questions answered
3. ✅ CNN detection context received automatically
4. ✅ Disease treatment recommendations provided
5. ✅ Follow-up questions maintain context
6. ✅ API failures handled gracefully
7. ✅ Streaming responses work correctly
8. ✅ API key never exposed

---

## Slide 13: Future Scope

## Planned Enhancements

- **Mobile App:** Native iOS/Android application
- **More Crops:** Expand to Apple, Grape, Pepper, etc.
- **Voice Input:** Voice-to-text for farmer queries
- **Offline Mode:** Local model inference without internet
- **Multi-language:** Support for regional languages
- **Expert Connect:** Direct consultation with agricultural officers
- **Field Deployment:** Raspberry Pi / Edge device integration

---

## Slide 14: Conclusion

## Summary

PlantCare AI combines **deep learning** (CNN for disease detection) with **generative AI** (NVIDIA Nemotron for agricultural advice) to provide farmers with:

- 🎯 **Instant disease diagnosis** from leaf images
- 💡 **Context-aware treatment recommendations**
- 🌱 **Simple, farmer-friendly interface**
- 🔒 **Secure API key management**
- 📱 **Accessible via web browser**

## Impact

- Early disease detection → Reduced crop loss
- Access to expert advice → Better farming decisions
- Integrated platform → Time and cost savings

---

## Slide 15: Thank You

## Thank You!

**PlantCare AI**
- Plant Disease Detection & Agricultural Assistant

**Technologies:** TensorFlow, Keras, Streamlit, NVIDIA NIM, Python

**Files:**
- `app.py` - Main dashboard
- `src/chatbot/` - AI assistant module
- `src/train_cnn.py` - Model training
- `src/data_preprocessing.py` - Dataset preparation
- `.env` - Secure API configuration

---

## How to Run

```bash
# 1. Create virtual environment
python -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add NVIDIA API key to .env
echo "NVIDIA_API_KEY=your_key" > .env

# 4. Prepare dataset
python -m src.data_preprocessing

# 5. Train model
python -m src.train_cnn

# 6. Run dashboard
streamlit run app.py
```

---
