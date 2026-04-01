import os
import pickle
import faiss
import torch
import re
import logging
from sentence_transformers import SentenceTransformer
from typing import Dict, List

logger = logging.getLogger(__name__)


class SchemaLinker:
    """
    BGE Schema Linker (N-gram Version)
    ✅ 对齐 link_new_4：
       - n-gram (1~6)
       - value-level retrieval
       - normalize 完全一致
       - 无 sentence boost
    """

    _model_instance = None

    STOPWORDS = {
        'a', 'an', 'the', 'of', 'to', 'in', 'on', 'at', 'with', 'by',
        'is', 'are', 'was', 'were', 'be', 'for', 'from', 'it', 'that', 'which', 'as',
        'show', 'me', 'find', 'get', 'list', 'select', 'where', 'all', 'any', 'some',
        'give', 'tell', 'count', 'what', 'who', 'how', 'many', 'more', 'most', 'less', 'than'
    }

    def __init__(self, db_id: str, data_dir: str,
                 model_path: str = "/Users/ddg/PycharmProjects/LW_GitHub/models/bge-m3"):
        self.db_id = db_id
        self.base_dir = os.path.join(data_dir, db_id)

        self.index_path = os.path.join(self.base_dir, "index.faiss")
        self.doc_path = os.path.join(self.base_dir, "doc_map.pkl")

        if not os.path.exists(self.index_path):
            raise FileNotFoundError(self.index_path)
        if not os.path.exists(self.doc_path):
            raise FileNotFoundError(self.doc_path)

        self.index = faiss.read_index(self.index_path, faiss.IO_FLAG_MMAP)
        with open(self.doc_path, "rb") as f:
            self.docs = pickle.load(f)

        self._load_model(model_path)

    # =========================================================
    # Normalize —— 必须与 link_new_4 / evaluator 完全一致
    # =========================================================
    def _normalize(self, text: str) -> str:
        if not isinstance(text, str):
            text = str(text)
        text = text.lower().strip()
        text = re.sub(r'[^\w\s\.\-\_]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def _load_model(self, model_path: str):
        if SchemaLinker._model_instance is None:
            device = 'mps' if torch.backends.mps.is_available() else 'cpu'
            logger.info(f"Loading BGE model on {device}")
            SchemaLinker._model_instance = SentenceTransformer(model_path, device=device)
        self.model = SchemaLinker._model_instance

    # =========================================================
    # 核心：N-gram BGE 检索
    # =========================================================
    def link_entities(self, query: str, top_k: int = 3) -> Dict[str, List[Dict]]:
        tokens = self._normalize(query).split()
        dedup = {}
        MAX_N = 4

        # 1. 【收集】先生成所有的 N-gram 字符串
        candidate_ngrams = []
        candidate_metadata = []  # 存这个 ngram 对应的元数据(方便后续处理)

        for n in range(MAX_N, 0, -1):
            for i in range(len(tokens) - n + 1):
                gram_tokens = tokens[i:i + n]

                # 过滤全停用词
                if all(t in self.STOPWORDS for t in gram_tokens):
                    continue

                ngram = " ".join(gram_tokens)
                if len(ngram) < 2:
                    continue

                candidate_ngrams.append(ngram)
                candidate_metadata.append(ngram)  # 记录原始文本

        if not candidate_ngrams:
            return {"track_a_results": [], "track_b_results": []}

        # 2. 【批处理】一次性编码所有 N-grams (Batch Size = len(candidate_ngrams))
        # 这充分利用了 GPU/MPS 的并行计算能力
        all_embeddings = self.model.encode(candidate_ngrams, normalize_embeddings=True, batch_size=128,
                                           show_progress_bar=False)

        # 3. 【检索】 FAISS 也可以批量检索
        # all_embeddings 形状是 (num_ngrams, vector_dim)
        # faiss.search 可以一次性搜完
        D, I = self.index.search(all_embeddings, top_k)

        # 4. 【结果整理】
        for idx, (ngram_scores, ngram_indices) in enumerate(zip(D, I)):
            original_ngram = candidate_metadata[idx]

            for score, db_idx in zip(ngram_scores, ngram_indices):
                if db_idx == -1: continue

                doc = self.docs[db_idx]
                val = doc["text"]
                table = doc["table"]
                column = doc["col"]

                norm_val = self._normalize(val)
                uid = f"{table}.{column}.{norm_val}"

                # 逻辑保持不变
                if uid not in dedup or score > dedup[uid]["score"]:
                    # if(score<0.8):continue
                    dedup[uid] = {
                        "match": val,
                        "score": float(score),
                        "table": table,
                        "column": column,
                        "source": "BGE-Ngram",
                        "ngram": original_ngram
                    }

        sorted_results = sorted(dedup.values(), key=lambda x: x['score'], reverse=True)

        # 2. (可选) 增加一个全局截断，例如只取前 20 个
        # 如果不截断，保留全部交给外层筛选也可以
        final_top_n = sorted_results[:6]
        return {
            "track_a_results": final_top_n,
            "track_b_results": []
            }
