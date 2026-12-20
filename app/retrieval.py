"""Local TF-IDF dense stand-in with Chroma cosine persistence, sparse BM25 & RRF."""
import json,re
from pathlib import Path
import numpy as np  # type: ignore[import-not-found]
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from rank_bm25 import BM25Okapi
ROOT=Path(__file__).resolve().parents[1]
def tokenize(s):return re.findall(r'[a-z0-9]+',s.lower())
def chunks(s,maxlen=300):
    # Short recursive character splitter, splits paragraphs, lines, spaces as needed.
    if len(s)<=maxlen:return [s]
    for sep in ['\n\n','\n','. ',' ']:
        if sep in s:
            parts=s.split(sep);out=[];cur=''
            for frag in parts:
                nxt=(cur+sep+frag) if cur else frag
                if len(nxt)>maxlen and cur:out.extend(chunks(cur,maxlen));cur=frag
                else:cur=nxt
            if cur:out.extend(chunks(cur,maxlen))
            return out
    return [s[i:i+maxlen] for i in range(0,len(s),maxlen)]

class Retrieval:
    
    def __init__(self):
        print("R-1: Starting JSON loading", flush=True)

        self.docs = json.loads(
            (ROOT/'data'/'help_center.json').read_text()
        )

        print("R-2: JSON loaded successfully", flush=True)

        self.ids = [d['doc_id'] for d in self.docs]
        self.texts = [f"{d['doc_id']}: {d['text']}" for d in self.docs]

        print("R-3: Initializing TF-IDF", flush=True)

        self.embedder = TfidfVectorizer(
            ngram_range=(1,2),
            token_pattern=r'(?u)\b\w+\b',
            lowercase=True
        )

        self.vec = normalize(
            self.embedder.fit_transform(self.texts)
            .toarray().astype(np.float32),
            norm='l2'
        )

        print("R-4: TF-IDF completed", flush=True)

        self.dimension = self.vec.shape[1]

        assert np.allclose(
            np.linalg.norm(self.vec, axis=1),
            1,
            atol=1e-6
        )

        print("R-5: Vector validation completed", flush=True)

        self.bm = BM25Okapi([tokenize(t) for t in self.texts])

        print("R-6: BM25 initialized", flush=True)

        self.chroma = None
        folder = ROOT/'data'/'chroma_store'

        print("R-7: Checking ChromaDB folder:", folder.exists(), flush=True)

        if folder.exists():
            print("R-8: Importing ChromaDB", flush=True)

            try:
                import chromadb

                print("R-9: ChromaDB imported", flush=True)

                client = chromadb.PersistentClient(path=str(folder))

                print("R-10: Persistent client created", flush=True)

                self.chroma = client.get_collection(
                    'policy_texts',
                    embedding_function=None
                )

                print("R-11: Existing collection opened", flush=True)

            except Exception as ex:
                print("R-ERROR:", type(ex).__name__, repr(ex), flush=True)
                self.chroma = None

        print("R-12: Retrieval initialization finished", flush=True)

    def encode(self,q):
        v=normalize(self.embedder.transform([q]).toarray().astype(np.float32),norm='l2')
        assert v.shape[1]==self.dimension
        return v[0]
    def build_collection(self):
        import chromadb
        folder=ROOT/'data'/'chroma_store'
        folder.mkdir(exist_ok=True)
        print("BC-3: Initializing persistent client", flush=True)
        client=chromadb.PersistentClient(path=str(folder))
        print("BC-4: Deleting existing collection", flush=True)
        try:client.delete_collection('policy_texts')
        except Exception as ex:print("Delete warning:", repr(ex), flush=True)
        print("BC-5: Creating collection", flush=True)
        coll=client.create_collection(name='policy_texts',metadata={'hnsw:space': 'cosine'},embedding_function=None)
        print("BC-6: Adding vectors", flush=True)
        coll.add(ids=self.ids,documents=self.texts,embeddings=self.vec.tolist(),metadatas=[{'category':e[5:7]} for e in self.ids])
        assert coll.count()==18
        self.chroma=coll
        result=coll.query(query_embeddings=[self.encode('refund for cancelled order').tolist()],n_results=3,where={'category':'RF'},include=['distances','documents','metadatas'])
        return coll.count(),[{'doc_id':i,'cosine_similarity':round(1-float(d),6),'category':m['category']} for i,d,m in zip(result['ids'][0],result['distances'][0],result['metadatas'][0])]
    def dense(self,q,limit=10):
        sim=self.vec@self.encode(q)
        return [self.ids[i] for i in sorted(range(len(sim)),key=lambda j:(-sim[j],self.ids[j]))[:limit]]
    def bm25(self,q,limit=10):
        scores=self.bm.get_scores(tokenize(q))
        return [self.ids[i] for i in sorted(range(len(scores)),key=lambda j:(-scores[j],self.ids[j])) if scores[i]>0][:limit]
    def hybrid(self,q,limit=10):
        a,b=self.dense(q,10),self.bm25(q,10)
        scores={i:0. for i in set(a+b)}
        for ranks in [a,b]:
            for pos,doc_id in enumerate(ranks,1):scores[doc_id]+=1/(60+pos)
        return sorted(scores,key=lambda i:(-scores[i],i))[:limit]
    def reranked(self,q,limit=10):
        # No cross-encoder model accessible: specified fallback identical to hybrid.
        return self.hybrid(q,limit)
    def score(self,q):
        # Guardrail uses Chroma's cosine distance, not L2 or an incomparable measure.
        v=self.encode(q)
        if not np.any(v):return 0.0
        if self.chroma is None:
            raise RuntimeError('Build the cosine Chroma index before answering: python scripts/partD_build_index.py')
        result=self.chroma.query(query_embeddings=[v.tolist()],n_results=1,include=['distances'])
        return float(1.0-result['distances'][0][0])
    def strategy(self,kind,q,limit=10):return getattr(self,kind)(q,limit)
    def get(self,doc_id):return self.texts[self.ids.index(doc_id)]
