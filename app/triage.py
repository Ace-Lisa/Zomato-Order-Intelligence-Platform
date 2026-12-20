"""Local deterministic stub with same classify_ticket(text,prompt) interface as LLM."""
import json,re
from pathlib import Path
LABELS=['delivery_delay','refund','wrong_item','payment_failure','food_quality','account']
RULES=[
 ('payment_failure',r'(?:(?:paid|charged|debited|deducted|payment|card|upi|wallet|money).*(?:failed|declined|twice|two times|deducted|debited|order failed|not placed)|(?:failed|declined).*(?:payment|card|upi))'),
 ('refund',r'refund|money back|reimbursement|reimburse|compensat'),
 ('wrong_item',r'wrong (?:item|order)|different dish|different (?:food|item)|missing (?:item|items|from my bag)|half of the items|someone else'),
 ('food_quality',r'stale|cold|hair in my food|soggy|undercooked|oily|tasted bad|smelled off|quality|spoiled'),
 ('account',r'log ?in|account|otp|phone number|saved address|delete my profile'),
 ('delivery_delay',r'late|delivery|rider|waiting|arrived after|time keeps increasing|order since long'),
]

def classify_ticket(text,prompt):
    """Return parsed JSON category, invalid outputs raise ValueError and count as errors."""
    # prompt must be full zero-shot or few-shot template, passed through (local LLM stub).
    if not isinstance(prompt,str) or 'category' not in prompt or 'Role:' not in prompt:
        raise ValueError('Bad prompt template')
    candidates=[label for label,rule in RULES if re.search(rule,str(text),re.I)]
    label=candidates[0] if candidates else 'delivery_delay'
    output=json.dumps({'category':label})
    try:
        parsed=json.loads(output)
        if set(parsed)!={'category'} or parsed['category'] not in LABELS:raise ValueError('Invalid label')
        return parsed['category']
    except (ValueError,TypeError,KeyError) as exc:
        raise ValueError('Invalid classifier output: counts as error') from exc
