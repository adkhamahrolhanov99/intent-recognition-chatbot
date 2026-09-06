"""The response grid.

Eight intent classes, three sentiment variants each, so 24 replies, plus three
greetings that are used before the classifier runs. The intent decides what the
reply says and the sentiment decides how it is phrased: a complaint read as
negative opens with an apology, the same complaint read as neutral opens with an
acknowledgement.

Every possible output is written out here rather than generated, so all of it
can be read before deployment. The intent keys match id2label in the model's
config.json.
"""

# --------------------------------------------------------------------------
# Greetings, matched before the classifier runs
# --------------------------------------------------------------------------
GREETING_RESPONSES = [
    "Hello! 👋 I'm your CRM assistant. How can I help you today?",
    "Hi there! Welcome to support. What can I assist you with?",
    "Hey! Great to hear from you. What do you need help with today?",
]

# --------------------------------------------------------------------------
# intent -> sentiment -> reply
# --------------------------------------------------------------------------
TEMPLATES: dict[str, dict[str, str]] = {

    # inquiry
    "inquiry": {
        "positive": (
            "Happy to help! Could you share a bit more detail about what you need "
            "and I'll point you in the right direction straight away?"
        ),
        "neutral": (
            "Thanks for reaching out. I want to make sure I give you the right help — "
            "could you describe your query in a little more detail?"
        ),
        "negative": (
            "I hear you, and I want to help resolve this properly. "
            "Could you tell me a bit more about the issue so I can direct you to the right solution?"
        ),
    },

    # complaint
    "complaint": {
        "positive": (
            "Thank you for letting us know about this — your feedback really helps us improve. "
            "I've noted your concern and will make sure the right team looks into it. "
            "Is there anything else I can do for you today?"
        ),
        "neutral": (
            "I'm sorry to hear that you've had a less-than-ideal experience. "
            "I've registered your complaint and it will be reviewed by our team. "
            "We'll follow up with you as soon as possible."
        ),
        "negative": (
            "I sincerely apologise for the trouble you've experienced — that's not the standard we strive for. "
            "Your complaint has been escalated as a priority. "
            "A member of our team will be in touch shortly to make things right."
        ),
    },

    # escalation
    "escalation": {
        "positive": (
            "I completely understand your concern, and I want to assure you it's being taken seriously. "
            "I'm escalating this to our senior support team right now. "
            "You can expect a response within 24 hours."
        ),
        "neutral": (
            "I hear you — this matter deserves urgent attention. "
            "I'm escalating your case immediately so it receives priority handling. "
            "Please allow up to 24 hours for our team to contact you."
        ),
        "negative": (
            "I'm truly sorry this has reached this point. You deserve a resolution, not more delays. "
            "I'm escalating your case to a senior agent right now with the highest priority. "
            "We will contact you within the next few hours — thank you for your patience."
        ),
    },

    # cancellation
    "cancellation": {
        "positive": (
            "I can help you with your cancellation request. "
            "Could you please confirm the order or subscription details, and I'll process it right away?"
        ),
        "neutral": (
            "Understood — I'll help you with the cancellation. "
            "Please provide the relevant order or account details so I can proceed."
        ),
        "negative": (
            "I'm sorry you'd like to cancel. I'll take care of that for you immediately. "
            "Please share the order or subscription ID and I'll process the cancellation straight away. "
            "If there's anything we could have done better, we'd love to know."
        ),
    },

    # refund_request
    "refund_request": {
        "positive": (
            "Of course — I'll be happy to help with your refund. "
            "Please share your order number and reason for the refund, "
            "and I'll get the process started right away."
        ),
        "neutral": (
            "I can assist with your refund request. "
            "Please provide your order number and a brief description of the issue "
            "so I can review and process it for you."
        ),
        "negative": (
            "I'm sorry to hear that things didn't go as expected. "
            "A refund is absolutely something we can arrange. "
            "Please send me your order details and I'll prioritise this for you."
        ),
    },

    # tracking
    "tracking": {
        "positive": (
            "I'd be glad to help you track your order! "
            "Please share your order number or tracking ID and I'll give you an update right away."
        ),
        "neutral": (
            "I can look up your order status. "
            "Please provide your order number or tracking reference and I'll check it for you."
        ),
        "negative": (
            "I completely understand the frustration of not knowing where your order is. "
            "Please share your order number and I'll investigate the status immediately "
            "and make sure you get a clear answer."
        ),
    },

    # technical_issue
    "technical_issue": {
        "positive": (
            "Thanks for flagging this! Let me help you get it sorted. "
            "Could you describe exactly what's happening — including any error messages — "
            "and I'll walk you through a fix?"
        ),
        "neutral": (
            "I'm sorry you're experiencing a technical issue. "
            "Please describe the problem in detail (including any error codes or messages) "
            "and I'll do my best to resolve it for you."
        ),
        "negative": (
            "I'm really sorry this technical issue is causing you trouble. "
            "Let's fix this right now — please describe what you're seeing, "
            "and I'll work with our technical team to get you a solution as quickly as possible."
        ),
    },

    # feedback
    "feedback": {
        "positive": (
            "Thank you so much for your kind words! 😊 "
            "It means a lot to our team to hear that we're making a positive difference. "
            "We'll pass your feedback along. Is there anything else we can help with?"
        ),
        "neutral": (
            "Thank you for taking the time to share your feedback — we genuinely appreciate it. "
            "Your thoughts help us improve our service. "
            "Is there anything specific you'd like us to follow up on?"
        ),
        "negative": (
            "Thank you for the honest feedback — it's exactly what we need to improve. "
            "I'm sorry we didn't meet your expectations this time. "
            "Your comments have been noted and will be shared with the relevant team."
        ),
    },
}


def get_response(intent: str, sentiment: str) -> str:
    """Pick a reply for this intent and sentiment.

    An unknown intent gets a neutral request for more detail; an unknown
    sentiment is treated as neutral.
    """
    intent = intent.lower().strip().replace("-", "_")
    sentiment = sentiment.lower().strip()

    templates = TEMPLATES.get(intent)
    if not templates:
        # Intent outside the grid: ask for more detail rather than guess.
        return (
            "Thank you for your message. "
            "Could you give me a little more detail so I can assist you effectively?"
        )

    if sentiment == "positive":
        return templates["positive"]
    elif sentiment == "negative":
        return templates["negative"]
    else:
        return templates["neutral"]
