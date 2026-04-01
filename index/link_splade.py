import os
import pickle
import re
import dateutil.parser
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer
from rapidfuzz import process, fuzz
from rank_bm25 import BM25Okapi

# 强制使用镜像，防止运行时下载 tokenizer 失败
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


class SchemaLinker:
    """
    Schema Linker v5.0 (SPLADE Enhanced)
    Features:
    1. Track A: Fuzzy Matching (Exact/Typo)
    2. Track B: BM25 (Lexical)
    3. Track C: SPLADE (Semantic/Sparse Neural) - NEW!
    """

    STOPWORDS = {
        'a', 'an', 'the', 'of', 'to', 'in', 'on', 'at', 'with', 'by',
        'is', 'are', 'was', 'were', 'be', 'for', 'from', 'it', 'that', 'which', 'as',
        'show', 'me', 'find', 'get', 'list', 'select', 'where', 'all', 'any', 'some',
        'give', 'tell', 'count', 'what', 'who', 'how', 'many', 'more', 'most', 'less', 'than',
        'percent', 'percentage', 'much', 'avg', 'average', 'sum', 'total'
    }

    def __init__(self, db_id: str,
                 data_dir: str = 'data/indices_spider',
                 model_path: str = "models/splade"):  # 使用我们确认可用的模型
        self.db_id = db_id
        base_path = os.path.join(data_dir, db_id)

        # Track A: Fuzzy
        self.track_a_path = os.path.join(base_path, 'track_a.pkl')
        self.track_a_keys = []
        self.track_a_map = {}
        self._build_track_a()

        # Track B: BM25
        self.track_b_path = os.path.join(base_path, 'track_b.pkl')
        self.bm25 = None
        self.track_b_meta = []
        self._build_track_b()

        # Track C: SPLADE
        self.track_c_path = os.path.join(base_path, 'track_c.pkl')
        self.splade_model = None
        self.splade_tokenizer = None
        self.track_c_index = []  # 存储 [{'vec': {token_id: weight}, 'meta': ...}]

        # 仅当存在 SPLADE 索引文件时才加载模型（节省内存）
        if os.path.exists(self.track_c_path):
            print(f"[{db_id}] Loading SPLADE model for Track C...")
            try:
                self.splade_tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.splade_model = AutoModelForMaskedLM.from_pretrained(model_path)
                self.splade_model.eval()  # 冻结模型
                self._build_track_c()
            except Exception as e:
                print(f"[{db_id}] Failed to load SPLADE model: {e}")

    # =========================================================
    # [通用] 归一化工具
    # =========================================================
    def _normalize(self, text: str) -> str:
        if not isinstance(text, str):
            text = str(text)
        text = text.lower().strip()
        text = re.sub(r'[^\w\s\.\-\_]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def _smart_tokenize(self, text: str) -> list:
        clean = text.lower().replace('?', ' ').replace(',', ' ').strip()
        return clean.split()

    def _is_number(self, s: str):
        try:
            float(s)
            return True
        except ValueError:
            return False

    # =========================================================
    # [Query 扩展]
    # =========================================================
    def _generate_search_variants(self, original_ngram: str) -> set:
        variants = set()
        norm_base = self._normalize(original_ngram)
        if norm_base:
            variants.add(norm_base)

        # 日期尝试解析
        try:
            if len(original_ngram) > 4 and any(c.isdigit() for c in original_ngram):
                dt = dateutil.parser.parse(original_ngram, fuzzy=False)
                variants.add(dt.strftime('%Y-%m-%d'))
                variants.add(dt.strftime('%Y %m %d'))
        except:
            pass

        if ' ' in norm_base:
            variants.add(norm_base.replace(' ', ''))
        return variants

    # =========================================================
    # Track A & B Builders
    # =========================================================
    def _build_track_a(self):
        if not os.path.exists(self.track_a_path): return
        try:
            with open(self.track_a_path, 'rb') as f:
                data = pickle.load(f)
            if not data: return
            unique_keys = set()
            for key_val, meta_list in data.items():
                if not key_val: continue
                if key_val not in self.track_a_map:
                    self.track_a_map[key_val] = []
                self.track_a_map[key_val].extend(meta_list)
                unique_keys.add(key_val)
            self.track_a_keys = list(unique_keys)
        except Exception:
            pass

    def _build_track_b(self):
        if not os.path.exists(self.track_b_path): return
        try:
            with open(self.track_b_path, 'rb') as f:
                data = pickle.load(f)
            if not data: return
            corpus = []
            for entry in data:
                text_val = entry.get('value', '')
                if not text_val: continue
                tokens = self._normalize(text_val).split()
                if not tokens: continue
                corpus.append(tokens)
                self.track_b_meta.append({
                    'original_val': text_val,
                    'table': entry.get('table'),
                    'column': entry.get('column')
                })
            if corpus:
                self.bm25 = BM25Okapi(corpus)
        except Exception:
            pass

    # =========================================================
    # [Track C] SPLADE Logic
    # =========================================================
    def _build_track_c(self):
        """加载预计算好的 SPLADE 向量索引"""
        try:
            with open(self.track_c_path, 'rb') as f:
                # 假设格式是: [{'vec': {101: 0.5, ...}, 'original_val': '...', ...}, ...]
                self.track_c_index = pickle.load(f)
        except Exception as e:
            print(f"[Track C] Load failed: {e}")

    def _encode_splade(self, text: str):
        """实时计算 Query 的稀疏向量"""
        if not self.splade_model: return {}

        # 1. Tokenize
        inputs = self.splade_tokenizer(text, return_tensors="pt", padding=True, truncation=True)

        # 2. Inference
        with torch.no_grad():
            output = self.splade_model(**inputs)

        # 3. SPLADE Formula: log(1 + ReLU(logits))
        logits = output.logits[0]  # Take first batch (seq_len, vocab_size)
        # Max over sequence length (Aggregation)
        values, _ = torch.max(torch.log(1 + torch.relu(logits)), dim=0)

        # 4. Filter non-zero (Sparse)
        # Use a small threshold to remove noise
        threshold = 0.01
        indices = torch.nonzero(values > threshold).squeeze()
        if indices.numel() == 0: return {}
        if indices.dim() == 0: indices = indices.unsqueeze(0)

        scores = values[indices]

        # Return dict: {token_id: score}
        return {int(idx): float(score) for idx, score in zip(indices, scores)}

    def search_splade(self, query: str, top_k: int = 5) -> list:
        if not self.track_c_index or not self.splade_model: return []

        # 1. Encode Query
        q_vec = self._encode_splade(query)
        if not q_vec: return []

        # 2. Sparse Dot Product
        # Score = sum(q[t] * d[t] for t in intersection)
        scores = []
        for i, doc in enumerate(self.track_c_index):
            d_vec = doc.get('vec', {})
            score = 0.0

            # Intersection optimization: iterate over the shorter vector
            if len(q_vec) < len(d_vec):
                for tid, q_score in q_vec.items():
                    if tid in d_vec:
                        score += q_score * d_vec[tid]
            else:
                for tid, d_score in d_vec.items():
                    if tid in q_vec:
                        score += q_vec[tid] * d_score

            if score > 0:
                scores.append((score, i))

        # 3. Sort & Retrieve
        scores.sort(key=lambda x: x[0], reverse=True)
        top_indices = scores[:top_k]

        results = []
        for score, idx in top_indices:
            meta = self.track_c_index[idx]
            # SPLADE scores can be high, normalize loosely for comparison
            # usually between 0 and 20-30 depending on text length
            norm_score = min(score / 10.0, 1.0)

            results.append({
                'match': meta['original_val'],
                'score': norm_score,
                'table': meta['table'],
                'column': meta['column'],
                'source': 'Track C (SPLADE)',
                'ngram': query
            })
        return results

    # =========================================================
    # Linking Logic (Combined)
    # =========================================================
    def search_exact_fuzzy(self, search_variants: set, default_threshold: int = 80) -> list:
        if not self.track_a_keys: return []
        results = []
        seen = set()
        for query_variant in search_variants:
            if not query_variant: continue
            is_num = self._is_number(query_variant)
            threshold = 100 if is_num else (95 if len(query_variant) < 4 else default_threshold)

            matches = process.extract(
                query_variant, self.track_a_keys, scorer=fuzz.ratio,
                score_cutoff=threshold, limit=15
            )

            for match_key, score, _ in matches:
                final_score = score / 100.0
                if is_num and self._is_number(match_key):
                    try:
                        if float(query_variant) == float(match_key): final_score = 1.0
                    except:
                        pass

                meta_list = self.track_a_map.get(match_key, [])
                for meta in meta_list:
                    uid = f"{meta['table']}.{meta['column']}.{meta['original_val']}"
                    if uid not in seen:
                        results.append({
                            'match': meta['original_val'],
                            'score': final_score,
                            'table': meta['table'],
                            'column': meta['column'],
                            'source': 'Track A (Fuzzy)',
                            'ngram': query_variant
                        })
                        seen.add(uid)
        return results

    def search_semantic_bm25(self, keyword: str, top_k: int = 5) -> list:
        if self.bm25 is None: return []
        tokens = [t for t in self._normalize(keyword).split() if t not in self.STOPWORDS]
        if not tokens: return []
        doc_scores = self.bm25.get_scores(tokens)
        top_indexes = sorted(range(len(doc_scores)), key=lambda i: doc_scores[i], reverse=True)[:top_k]
        results = []
        for idx in top_indexes:
            score = doc_scores[idx]
            if score <= 0.5: continue
            meta = self.track_b_meta[idx]
            results.append({
                'match': meta['original_val'],
                'score': min(score / 15.0, 1.0),
                'table': meta['table'],
                'column': meta['column'],
                'source': 'Track B (BM25)',
                'ngram': keyword
            })
        return results

    def link_entities(self, query: str) -> dict:
        tokens = self._smart_tokenize(query)
        dedup_a = {}
        dedup_b = {}
        dedup_c = {}  # Track C results

        MAX_N = 6

        for n in range(MAX_N, 0, -1):
            for i in range(len(tokens) - n + 1):
                gram_tokens = tokens[i: i + n]
                if all(t in self.STOPWORDS for t in gram_tokens): continue
                raw_ngram = " ".join(gram_tokens)

                # 1. Track A (Fuzzy)
                variants = self._generate_search_variants(raw_ngram)
                results_a = self.search_exact_fuzzy(variants, default_threshold=75)
                for res in results_a:
                    uid = f"{res['table']}.{res['column']}.{res['match']}"
                    if uid not in dedup_a or res['score'] > dedup_a[uid]['score']:
                        dedup_a[uid] = res

                # Clean check for semantic tracks
                clean_check = raw_ngram.replace('.', '').replace('-', '')
                is_pure_digit = clean_check.isdigit()

                if not is_pure_digit and len(gram_tokens) > 1:
                    # 2. Track B (BM25)
                    results_b = self.search_semantic_bm25(raw_ngram, top_k=3)
                    for res in results_b:
                        uid = f"{res['table']}.{res['column']}.{res['match']}"
                        if uid not in dedup_b: dedup_b[uid] = res

                    # 3. Track C (SPLADE) - NEW!
                    # SPLADE 比较慢，建议只对 n-gram 长度 >= 2 或者非常具体的词进行
                    if self.splade_model:
                        results_c = self.search_splade(raw_ngram, top_k=3)
                        for res in results_c:
                            uid = f"{res['table']}.{res['column']}.{res['match']}"
                            # 如果同一个词已经在 Track A 精确匹配到了，就没必要用 SPLADE 覆盖了
                            if uid not in dedup_a:
                                if uid not in dedup_c: dedup_c[uid] = res

        return {
            'track_a_results': list(dedup_a.values()),
            'track_b_results': list(dedup_b.values()),
            'track_c_results': list(dedup_c.values())  # Include C
        }
