
CRISIS_KEYWORDS = [
    "kill myself",
    "suicide",
    "end my life",
    "want to die",
    "don't want to live",
    "do not want to live",
    "hurt myself",
    "self harm",
    "self-harm",
    "harm myself",
    "take my own life",
    "better off dead",
    "wish i was dead"
]


def detect_crisis(text):
    """
    Basic crisis-language detection.

    This is NOT a validated clinical risk assessment.
    """

    text = text.lower()

    return any(
        keyword in text
        for keyword in CRISIS_KEYWORDS
    )


def get_crisis_response():
    """
    Return a supportive response when crisis-related
    language is detected.
    """

    return """
I'm really sorry that you're experiencing this.
I'm glad you told me.

Your safety matters, and you deserve support
from a real person who can help you.

Are you in immediate danger right now,
or have you already hurt yourself?

If you may act on these feelings soon,
please contact local emergency services
or go to the nearest emergency department.

If possible, reach out to someone you trust
and ask them to stay with you.

You do not have to face this alone.

I'm an AI wellness assistant, not an emergency
service, and I want you to receive real human support.
"""

