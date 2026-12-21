"""Default TTS sentences shared by the benchmark and the data screen.

A CLI run can replace these with --texts (TSV: lang<TAB>speaker<TAB>text).
This module stays free of model and GPU imports so the web app can read it.
"""

# Tutoring-style sample lines (Hindi, English, code-mixed, Kannada).
SAMPLES = [
    ("hi", "Amit", "प्रकाश की चाल लगभग तीन लाख किलोमीटर प्रति सेकंड होती है।"),
    ("hi", "Kavya", "आज हम भिन्न को जोड़ना सीखेंगे। पहले दोनों भिन्नों के हर देखो।"),
    ("hi", "Amit", "अगर किसी त्रिभुज के दो कोण साठ डिग्री के हैं, तो तीसरा कोण कितना होगा?"),
    ("hi", "Kavya", "Photosynthesis में पौधे sunlight, पानी और carbon dioxide से glucose बनाते हैं।"),
    ("hi", "Amit", "पानी सौ डिग्री सेल्सियस पर उबलता है। क्या पहाड़ों पर यह तापमान बदलता है?"),
    ("hi", "Kavya", "अगर दो पेन बीस रुपये के हैं, तो पाँच पेन कितने रुपये के होंगे? पहले एक पेन का दाम निकालो।"),
    ("en", "Kavya", "Good try! Before we check the answer, can you tell me what the question is really asking?"),
    ("en", "Amit", "Let's break this problem into smaller steps. What do we already know about the speed of the train?"),
    ("en", "Kavya", "Newton's second law says force equals mass times acceleration. What happens to the force if the mass doubles?"),
    ("en", "Amit", "That's close. Look at the units again: are we measuring distance in metres or in kilometres?"),
    ("en", "Kavya", "Great work. Now try the next question on your own, and tell me which formula you chose and why."),
    ("kn", "Deepika", "ನೀರು ನೂರು ಡಿಗ್ರಿ ಸೆಲ್ಸಿಯಸ್‌ನಲ್ಲಿ ಕುದಿಯುತ್ತದೆ."),
]
