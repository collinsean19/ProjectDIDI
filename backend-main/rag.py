import numpy as np
import faiss
import os
import mmap
from sentence_transformers import SentenceTransformer

print("Loading RAG model...")

class OptimizedWikiDB:
    def __init__(self, data_path="./wikiquantized", nprobe=256):
        # Load FAISS index with memory mapping and configure IVF parameters
        self.index = faiss.read_index(
            os.path.join(data_path, "wikiembedding.faiss"), 
            faiss.IO_FLAG_MMAP
        )
        self._configure_ivf(nprobe)
        
        # Memory-map metadata and content files
        self._init_metadata(data_path)
        self._init_content(data_path)
        
    def _configure_ivf(self, nprobe):
        """Configure IVF parameters for optimized search"""
        try:
            ivf_index = faiss.extract_index_ivf(self.index)
            ivf_index.nprobe = nprobe
            print(f"Configured IVF index with nprobe={nprobe}")
            
            # For PQ indices, use precomputed tables for faster search
            if isinstance(ivf_index, faiss.IndexIVFPQ):
                faiss.ParameterSpace().set_index_parameter(ivf_index, "use_precomputed_table", 1)
                
        except AttributeError:
            print("Index is not an IVF type - using default search parameters")

    def _init_metadata(self, data_path):
        """Memory-map embedding metadata file"""
        meta_file = os.path.join(data_path, "embedding_meta.bin")
        self.metadata = np.memmap(
            meta_file,
            dtype=np.dtype([
                ('uuid', 'S16'),  # 16-byte UUID
                ('content_offset', '<u8')  # 8-byte unsigned offset
            ]),
            mode='r'
        )
        
    def _init_content(self, data_path):
        """Memory-map content file for fast access"""
        content_file = os.path.join(data_path, "wikicontent.nsv")
        self._content_fd = os.open(content_file, os.O_RDONLY)
        self._content_size = os.path.getsize(content_file)
        self._content_map = mmap.mmap(
            self._content_fd, 
            self._content_size, 
            access=mmap.ACCESS_READ
        )
        
    def _uuid_to_str(self, uuid_bytes):
        """Convert 16-byte UUID to standard string format"""
        return f"{uuid_bytes[:4].hex()}-{uuid_bytes[4:6].hex()}-" \
               f"{uuid_bytes[6:8].hex()}-{uuid_bytes[8:10].hex()}-" \
               f"{uuid_bytes[10:16].hex()}"
        
    def _get_content(self, offset):
        """Retrieve content using memory-mapped offset"""
        if offset >= self._content_size:
            return ""
            
        end = self._content_map.find(b'\n', offset)
        if end == -1:
            end = self._content_size
            
        return self._content_map[offset:end].decode().strip()

    def search(self, query_vector, k=5):
        """Perform optimized similarity search with quantized index"""
        # Normalize query for cosine similarity
        query = np.array(query_vector, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(query)
        
        # Search FAISS index with parallel computation
        try:
            # Use multiple threads for search (adjust based on CPU cores)
            faiss.omp_set_num_threads(4)
        except AttributeError:
            pass
        
        distances, indices = self.index.search(query, k)
        
        results = []
        for j, i in enumerate(indices[0]):
            content = self._get_content(self.metadata[i]['content_offset'])[18:-1]
            # Get just the title by taking the first line
            entry = {
                'id': self._uuid_to_str(self.metadata[i]['uuid']),
                'score': float(distances[0][j]),
                'text': content[:200],
                'link': content[:content.find('\\n\\n')].replace(" ", "_")
                # decode unicode
            }
            results.append(entry)
        return results

    def __del__(self):
        """Cleanup memory mappings"""
        if hasattr(self, '_content_map'):
            self._content_map.close()
        if hasattr(self, '_content_fd'):
            os.close(self._content_fd)

model = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True, local_files_only=True)

def rag_query(query: str):
    sentences = ["search_query: " + query]
    embeddings = model.encode(sentences)

    db = OptimizedWikiDB(nprobe=256)
    results = db.search(embeddings[0].tolist(), 4)
    return results

    # Result: [{'id': '00000000-0000-0000-0000-000000000000', 'score': 0.0, 'text': '...', 'link': '...'}, ...]

# print(rag_query("quantum physics"))
