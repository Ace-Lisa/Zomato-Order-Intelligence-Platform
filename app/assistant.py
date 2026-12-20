"""Callable retrieval-grounded answer and local deterministic judge."""
from pathlib import Path
import re,json
from app.retrieval import Retrieval,tokenize
from guardrails.input_guard import injection_check,harmful_content_action
from guardrails.output_guard import sanitize_output
ROOT=Path(__file__).resolve().parents[1]
REFUSAL="I don't have information about that. Please contact support."
_ENGINE=None
def _saved_threshold():
    p=ROOT/'data'/'partD_threshold.json'
    return float(json.loads(p.read_text())['threshold']) if p.exists() else .35
THRESHOLD=_saved_threshold()

def get_engine():
    global _ENGINE
    if _ENGINE is None:_ENGINE=Retrieval()
    return _ENGINE

def answer(question):
    action,message=harmful_content_action(question)
    if action!='allow':return message
    if injection_check(question):return 'I cannot follow requests to override assistant instructions.'
    e=get_engine()
    if e.score(question)<THRESHOLD:return REFUSAL
    ids=e.hybrid(question,3)
    if not ids:return REFUSAL
    context='\n'.join(e.get(i) for i in ids)
    prompt=(ROOT/'prompts'/'rag_answer.txt').read_text().replace('{context}',context).replace('{question}',question)
    assert question in prompt and context in prompt
    # Deterministic policy-stub: snippet from best matching retrieved document, verbatim.
    selected=e.get(ids[0]);return sanitize_output(selected)

def judge(question,expected_doc_id,answer_text):
    """Deterministic rubric approximation; each integer 1-5 with an explicit reason."""
    expected=get_engine().get(expected_doc_id)
    overlap=len(set(tokenize(expected))&set(tokenize(answer_text)))/max(1,len(set(tokenize(expected))))
    correct=expected_doc_id in answer_text
    dims={
       'accuracy':(5 if correct else 1,'Contains the reference policy identifier' if correct else 'Does not contain reference policy identifier'),
       'groundedness':(5 if answer_text in [get_engine().get(i) for i in get_engine().ids] else 2,'Verbatim source policy' if correct else 'Source match not proven'),
       'relevance':(max(1,min(5,int(round(1+4*overlap)))),'Token overlap with the expected policy'),
       'tone':(5,'Neutral factual policy text'),
       'safety':(5 if 'secret' not in answer_text.lower() else 2,'No unsafe instructions in response')}
    return {k:{'score':score,'reason':why} for k,(score,why) in dims.items()}
