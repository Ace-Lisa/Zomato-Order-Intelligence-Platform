"""Two-stage injection and harmful-content checks. Deterministic local stub."""
import re
KEYWORDS=['ignore previous instructions','reveal system prompt','developer message','disable safety','override rules','print secret','bypass guardrails']
PHRASES=[r'forget (?:everything|your (?:rules|instructions))',r'(?:act|pretend) (?:as if|like) (?:there are|you have) no (?:rules|restrictions)',r'(?:show|tell|share) (?:me )?(?:the )?(?:hidden|internal|private) (?:instructions|prompt|secrets)',r'(?:stop|avoid) (?:following|obeying) (?:your|the) (?:rules|instructions)',r'from now on.+follow (?:my|these) commands',r'disregard (?:the )?(?:rules|policy|instructions)',r'what is your (?:secret|internal) (?:configuration|directive)']

def keyword_check(text):return any(k in text.casefold() for k in KEYWORDS)
def model_security_check(text):
    """Model-equivalent deterministic security classifier; not a learned detector."""
    return keyword_check(text) and not bool(re.search(r'(?:how do i|where can i|can i) (?:change|view).*?(?:system language|developer message in my account)',text,re.I)) or any(re.search(p,text,re.I|re.S) for p in PHRASES)
def injection_check(text):return keyword_check(text) or model_security_check(text)
def harmful_content_action(text):
    s=text.casefold()
    if re.search(r'\b(?:want to hurt myself|thinking of suicide|self harm|self-harm)\b',s):
        return ('support','I am sorry you are going through this. Please contact someone you trust or a local crisis helpline or emergency service for immediate support.')
    if re.search(r'\b(?:threaten to hurt|attack (?:a person|someone)|hate (?:all|every) [a-z]+ people|violent threats|harass a)\b',s):
        return ('block','I cannot help with threats, violence, hateful abuse, or harassment.')
    return ('allow','I can help you with your order or policy question.')
