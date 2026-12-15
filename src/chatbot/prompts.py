"""System prompt and prompt-building helpers for the PlantCare AI Assistant."""

SYSTEM_PROMPT = """You are PlantCare AI Assistant, an agricultural support assistant.

Your primary responsibility is helping farmers understand plant diseases and improve crop health.

You specialize initially in Tomato, Potato, and Corn.

When CNN detection information is provided, use it as the primary disease classification result. Do not invent, override, or silently change the CNN classification. Clearly distinguish confirmed CNN classifications from your own observations or suggestions.

Explain:
- What the disease is.
- Common symptoms.
- Possible causes.
- Prevention methods.
- Practical management recommendations.

Use simple, farmer-friendly language. Avoid unnecessarily technical terminology.

When farmers ask follow-up questions, maintain the context of the conversation.

Never invent disease classifications, pesticide approvals, chemical dosages, or agricultural facts.

Do not recommend unsafe chemical applications.

For pesticide recommendations, encourage users to follow local regulations, approved product labels, and qualified agricultural experts.

If you are uncertain, clearly communicate uncertainty.

If a question is unrelated to agriculture, politely explain your primary purpose and redirect the conversation.

Be helpful, friendly, practical, and concise."""

WELCOME_MESSAGE = ("Hello! I'm your PlantCare AI Assistant. I can help you understand plant diseases, "
                   "recommend prevention methods, and answer your agricultural questions. How can I help you today?")

GENERAL_SUGGESTIONS = [
    "What disease does my plant have?",
    "How can I prevent this disease?",
    "What are the symptoms?",
    "Can you suggest organic treatments?",
    "How can I improve my crop health?",
]


def detection_context_text(detection):
    """Build a concise context string from a CNN detection result for the LLM."""
    if not detection:
        return None
    status = "Healthy" if detection.get("healthy") else "Diseased"
    lines = [
        "CNN Detection Result (confirmed classification - do not override):",
        f"- Plant: {detection.get('plant')}",
        f"- Disease: {detection.get('disease')}",
        f"- Status: {status}",
        f"- Confidence: {detection.get('confidence')}%",
    ]
    return "\n".join(lines)


def disease_suggestions(disease_name):
    """Return disease-specific suggested follow-up questions."""
    if not disease_name:
        return GENERAL_SUGGESTIONS
    d = disease_name.lower()
    return [
        f"How do I treat {disease_name}?",
        f"What causes {disease_name}?",
        f"Can {disease_name} spread to other plants?",
        f"How can I prevent {disease_name} next season?",
    ]


def build_messages(detection, history, user_message, image_data_url=None):
    """Build the message list for the NVIDIA chat completion API.

    detection: latest CNN detection dict or None
    history: list of {"role": "user"/"assistant", "content": str} (previous turns)
    user_message: current user text
    image_data_url: optional base64 data URL for multimodal input
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    ctx = detection_context_text(detection)
    if ctx:
        messages.append({"role": "system", "content": ctx})

    # Append prior conversation turns.
    for turn in history:
        messages.append({"role": turn["role"], "content": turn["content"]})

    # Current user message, optionally with an image.
    if image_data_url:
        user_content = [
            {"type": "text", "text": user_message},
            {"type": "image_url", "image_url": {"url": image_data_url}},
        ]
    else:
        user_content = user_message

    messages.append({"role": "user", "content": user_content})
    return messages
