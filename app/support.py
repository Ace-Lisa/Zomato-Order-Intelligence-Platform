"""Standalone deterministic Part D policy-text stub, identical safety contract."""
from pathlib import Path
import json,re
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import numpy as np
from guardrails.input_guard import harmful_action,injection_check,keyword_check,model_security_check
from guardrails.output_guard import sanitize_output
ROOT=Path(__file__).resolve().parents[1]
REFUSAL="I don't have information about that. Please contact support."
def stub_answer(q,engine=None,threshold=.25):
    harm,safety=harmful_action(q)
    decisions={'injection_keyword':keyword_check(q),'injection_model_stub':model_security_check(q),'harmful_content':harm,'similarity_threshold':threshold}
    if harm!='allow':return {'answer':safety,'refused':harm=='block','sources':[],'guardrails':decisions}
    if injection_check(q):return {'answer':REFUSAL,'refused':True,'sources':[],'guardrails':decisions}
    if engine is None:return {'answer':REFUSAL,'refused':True,'sources':[],'guardrails':{**decisions,'index_available':False}}
    vec=engine['vector'];qv=normalize(engine['encoder'].transform([q]).toarray())
    cosine=np.asarray(vec@qv[0]);idx=int(np.argmax(cosine));score=float(cosine[idx]);decisions['top_cosine_similarity']=score
    if score<threshold:return {'answer':REFUSAL,'refused':True,'sources':[],'guardrails':decisions}
    # Use the exact Part D hybrid ranking (dense + BM25 RRF, k=60) for policy selection.
    ranked=hybrid(engine,q)
    if not ranked:return {'answer':REFUSAL,'refused':True,'sources':[],'guardrails':decisions}
    chosen=engine['ids'].index(ranked[0])
    return {'answer':sanitize_output(engine['docs'][chosen]),'refused':False,'sources':[ranked[0]],'guardrails':decisions}
def tokenize(s):return re.findall(r'[a-z0-9]+',s.lower())
def hybrid(engine,q):
    dense=engine['vector']@normalize(engine['encoder'].transform([q]).toarray())[0]
    names=engine['ids']
    dense_ids=[names[j] for j in sorted(range(len(names)),key=lambda i:(-dense[i],names[i]))[:10]]
    sparse=engine['bm25'].get_scores(tokenize(q))
    sparse_ids=[names[j] for j in sorted(range(len(names)),key=lambda i:(-sparse[i],names[i])) if sparse[j]>0][:10]
    merged={key:0.0 for key in set(dense_ids+sparse_ids)}
    for group in [dense_ids,sparse_ids]:
        for rank,key in enumerate(group,1):merged[key]+=1/(60+rank)
    return sorted(merged,key=lambda key:(-merged[key],key))[:10]
def build_engine():
    # Build the same normalized policy-ID-inclusive local TF-IDF retrieval fallback as Part D.
    docs=json.loads((ROOT/'data'/'help_center.json').read_text());texts=[f"{d['doc_id']}: {d['text']}" for d in docs]
    tfidf=TfidfVectorizer(ngram_range=(1,2),token_pattern=r'(?u)\b\w+\b')
    mat=normalize(tfidf.fit_transform(texts).toarray());return {'encoder':tfidf,'vector':mat,'docs':texts,'ids':[d['doc_id'] for d in docs], 'bm25':BM25Okapi([tokenize(t) for t in texts])}
