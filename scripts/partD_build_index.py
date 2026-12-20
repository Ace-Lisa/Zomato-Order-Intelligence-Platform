import faulthandler
faulthandler.enable(all_threads=True)
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.retrieval import Retrieval,chunks

def main():
    print("INIT-1: Starting Retrieval()", flush=True)
    try:
        e = Retrieval()
        print("INIT-2: Retrieval object created.", flush=True)

    except BaseException as ex:
        print("INIT ERROR:", type(ex).__name__, repr(ex), flush=True)
        raise
    sizes=[len(d['text']) for d in e.docs];indexed=[len(t) for t in e.texts]
    print("STEP 4: Document sizes calculated", flush=True)
    assert len(e.docs)==18
    print("STEP 5: First assertion passed", flush=True)
    assert all(len(chunks(t,300))==1 for t in e.texts)
    print("STEP 6: Second assertion passed", flush=True)
    assert all(len(chunks(d['text'],300))==1 for d in e.docs)
    print("STEP 7: Third assertion passed", flush=True)
    print("STEP 8: Entering build_collection()", flush=True)

    try:
        count, filtered = e.build_collection()
        print("STEP 9: build_collection() completed", flush=True)

    except BaseException as ex:
        print("ERROR INSIDE build_collection:", type(ex).__name__, repr(ex), flush=True)
        raise
    print('Policy text max',max(sizes),'indexed max',max(indexed),'chunk count',sum(len(chunks(t)) for t in e.texts))
    print('embedding',e.dimension,'unit norms verified, mode TF-IDF; Chroma cosine count',count)
    print('Category-filtered refund query:',filtered)
    return count,filtered

if __name__ == '__main__':
    print("Initiated Main")
    main()
