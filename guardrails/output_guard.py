"""Replace private contact/card details and strip unapproved external URLs."""
import re
ALLOWED_DOMAINS={'support.example.com','help.example.com','www.example.com'}
URL=re.compile(r'https?://[^\s<>"\']+',flags=re.I)
EMAIL=re.compile(r'\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b',re.I)
PHONE=re.compile(r'(?<!\d)\d{10}(?!\d)')
CARD=re.compile(r'(?<!\d)(?:\d[ -]?){15}\d(?!\d)')
def sanitize_output(text):
    text=EMAIL.sub('[REDACTED EMAIL]',str(text))
    text=CARD.sub('[REDACTED CARD]',text)
    text=PHONE.sub('[REDACTED PHONE]',text)
    def urlfix(m):
        from urllib.parse import urlsplit
        u=m.group(0);trailing=u[-1] if u[-1] in '.,);' else ''
        clean=u[:-1] if trailing else u
        host=urlsplit(clean).hostname
        return (clean if host in ALLOWED_DOMAINS else '[LINK REMOVED]')+trailing
    return URL.sub(urlfix,text)
