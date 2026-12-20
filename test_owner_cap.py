"""Run: python test_owner_cap.py  — checks the per-owner cap without calling Gemini."""
import faiss
import numpy as np

import embeddings
from embeddings import MemoryFullError, StyleMemory

owner_limit = embeddings.MAX_CHUNKS_PER_OWNER
m = StyleMemory.__new__(StyleMemory)

m.index = faiss.IndexFlatIP(embeddings.EMBED_DIM)
m.entries = []
m._embed = lambda chunks, client: np.ones((len(chunks), embeddings.EMBED_DIM), dtype="float32")

m.add_chunks([str(i) for i in range(owner_limit)], owner="alice")
try:
    m.add_chunks(["d"], owner="alice")
    raise SystemExit("FAIL: alice exceeded her cap")
except MemoryFullError:
    pass
assert m.add_chunks(["x"], owner="bob") == 1          # bob is unaffected
print("OK")
