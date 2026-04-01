"""
src/indexer_v4.py
Updated for Schema Linker v3.0 compatibility
Key Features:
1. Strict Normalization: Uses the exact same regex logic as the evaluation script.
2. No special Date ISO conversion (as requested).
3. Memory Optimization.
"""

import os
import sqlite3
import pickle
import json
import logging
import pandas as pd
import re  # [新增] 引入正则
from tqdm import tqdm
from typing import Dict, List, Tuple, Any

# ==========================================
# Configuration Constants
# ==========================================
CARDINALITY_THRESHOLD = 50
MAX_INDEX_VALUES_PER_COL = 100000 # 稍微调大一点，保证覆盖

SUPPORTED_TYPES = ('TEXT', 'VARCHAR', 'CHAR', 'CLOB', 'STRING', 'DATE', 'DATETIME',
                   'INT', 'INTEGER', 'REAL', 'NUMERIC', 'FLOAT', 'DOUBLE', 'DECIMAL')

FORCE_TRACK_A_KEYWORDS = {'status', 'type', 'gender', 'country', 'code', 'sex', 'category', 'rank', 'year', 'name', }
FORCE_TRACK_B_KEYWORDS = {'description', 'comment', 'intro', 'note', 'title', 'review', 'memo', 'content', 'address', 'narrative'}

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BirdIndexer:
    def __init__(self, db_path: str, db_id: str, output_base_dir: str = 'data/indices_dev'):
        self.db_path = db_path
        self.db_id = db_id
        self.output_dir = os.path.join(output_base_dir, db_id)

        self.track_a_index: Dict[str, List[Dict[str, Any]]] = {}
        self.track_b_docs: List[Dict[str, Any]] = []
        self.metadata_log: Dict[str, Any] = {
            "db_id": db_id,
            "column_classification": {},
            "stats": {"Track A": 0, "Track B": 0, "Schema Only": 0}
        }

    def _get_tables_and_cols(self, conn: sqlite3.Connection) -> Dict[str, List[str]]:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [r[0] for r in cursor.fetchall()]
        schema_map = {}

        for table in tables:
            if table.startswith('sqlite_'): continue
            try:
                cursor.execute(f'PRAGMA table_info("{table}")')
                columns = cursor.fetchall()
                candidate_cols = []
                for col in columns:
                    col_name = col[1]
                    col_type = col[2].upper()
                    if any(t in col_type for t in SUPPORTED_TYPES) or col_type == '':
                        candidate_cols.append(col_name)
                if candidate_cols:
                    schema_map[table] = candidate_cols
            except Exception as e:
                logger.warning(f"Skipping table {table}: {e}")
        return schema_map

    def _generate_schema_keywords(self, col_name: str) -> List[str]:
        clean_name = col_name.replace('_', ' ').replace('-', ' ').lower().strip()
        keywords = {clean_name}
        parts = clean_name.split()
        if not parts: return list(keywords)
        keywords.add(parts[-1])
        if parts[-1] == 'id' and len(parts) > 1:
            keywords.add(" ".join(parts[:-1]))
        return list(keywords)

    # =========================================================
    # [核心修改] 复用你测试脚本中的归一化逻辑
    # =========================================================
    def _normalize_key(self, text: Any) -> str:
        """
        Normalize text strictly following the EvaluatorUtils logic.
        """
        if not isinstance(text, str):
            text = str(text)

        # 1. 转小写并去首尾空格
        text = text.lower().strip()

        # 2. [正则] 保留 字母、数字、点、横杠、下划线，其他变空格
        # 这意味着 '2017/03/22' -> '2017 03 22'
        # 'T-Shirt' -> 't-shirt'
        text = re.sub(r'[^\w\s\.\-\_]', ' ', text)

        # 3. 压缩多余空格
        text = re.sub(r'\s+', ' ', text)

        return text.strip()

    def _classify_column(self, col_name: str, series: pd.Series) -> Tuple[str, str]:
        clean_series = series.dropna().astype(str)
        if clean_series.empty: return 'S', "Empty"

        col_lower = col_name.lower()

        # 1. Force Rules
        if any(k in col_lower for k in FORCE_TRACK_B_KEYWORDS): return 'B', "Keyword Rule"
        if any(k in col_lower for k in FORCE_TRACK_A_KEYWORDS): return 'A', "Keyword Rule"

        nunique = clean_series.nunique()
        total_count = len(series)

        # 2. Numeric Detection
        numeric_series = pd.to_numeric(series, errors='coerce')
        is_numeric = numeric_series.notnull().sum() > (total_count * 0.9)

        if is_numeric:
            if 'date' in col_lower: return 'A', 'date'
            # ID filtering
            if nunique > 100 and nunique > total_count * 0.98:
                if (numeric_series.dropna() % 1 != 0).any():
                     return 'A', "Numeric Value"
                return 'S', "Likely Primary Key ID"
            return 'A', "Numeric Value"

        # 3. Text Detection
        avg_len = clean_series.apply(len).mean()
        if nunique < CARDINALITY_THRESHOLD: return 'A', "Small Enum"
        if avg_len > 18: return 'B', "Long Text"

        return 'A', "Short Text Entity"

    def build(self):
        if not os.path.exists(self.db_path):
            logger.error(f"DB Path not found: {self.db_path}")
            return
        os.makedirs(self.output_dir, exist_ok=True)

        conn = sqlite3.connect(self.db_path)
        schema = self._get_tables_and_cols(conn)

        pbar = tqdm(schema.items(), desc=f"Indexing {self.db_id}")

        for table, cols in pbar:
            if not cols: continue

            for col in cols:
                try:
                    query = f'SELECT DISTINCT "{col}" FROM "{table}" WHERE "{col}" IS NOT NULL LIMIT {MAX_INDEX_VALUES_PER_COL}'
                    df = pd.read_sql_query(query, conn)
                    if df.empty: continue
                    series = df[col]

                    track, reason = self._classify_column(col, series)

                    # Log
                    if table not in self.metadata_log["column_classification"]:
                        self.metadata_log["column_classification"][table] = {}
                    self.metadata_log["column_classification"][table][col] = {
                        "track": track, "reason": reason
                    }

                    if track == 'S':
                        self.metadata_log["stats"]["Schema Only"] += 1
                        fake_values = self._generate_schema_keywords(col)
                        self._add_to_track_a(pd.Series(fake_values), table, col)

                    elif track == 'A':
                        self.metadata_log["stats"]["Track A"] += 1
                        self._add_to_track_a(series, table, col)

                    else:  # Track B
                        self.metadata_log["stats"]["Track B"] += 1
                        self._add_to_track_b(series.astype(str), table, col)

                except Exception as e:
                    pass

        conn.close()
        self._save_artifacts()

    def _add_to_track_a(self, series: pd.Series, table: str, col: str):
        unique_vals = series.unique()
        for val in unique_vals:
            # 保留原始值用于最后生成 SQL
            original_val_str = str(val).strip()
            if not original_val_str: continue

            # [关键] 使用测试脚本同款归一化逻辑生成 Key
            norm_key = self._normalize_key(original_val_str)

            # 如果归一化后为空（例如只有特殊符号），则跳过
            if not norm_key: continue

            if norm_key not in self.track_a_index:
                self.track_a_index[norm_key] = []

            # 查重
            exists = False
            for exist_item in self.track_a_index[norm_key]:
                if exist_item['table'] == table and exist_item['column'] == col and exist_item['original_val'] == original_val_str:
                    exists = True
                    break

            if not exists:
                self.track_a_index[norm_key].append({
                    "original_val": original_val_str,
                    "table": table,
                    "column": col
                })

    def _add_to_track_b(self, series: pd.Series, table: str, col: str):
        unique_vals = series.unique()
        for val in unique_vals:
            clean_val = str(val).strip()
            if not clean_val: continue

            # Track B 也可以考虑存一个 normalized 字段用于检索，
            # 但通常 Track B 走 BM25，内部会有自己的分词器。
            # 这里保持原样
            self.track_b_docs.append({
                "value": clean_val,
                "table": table,
                "column": col
            })

    def _save_artifacts(self):
        meta_path = os.path.join(self.output_dir, 'metadata.json')
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadata_log, f, indent=2)

        track_a_path = os.path.join(self.output_dir, 'track_a.pkl')
        with open(track_a_path, 'wb') as f:
            pickle.dump(self.track_a_index, f)

        track_b_path = os.path.join(self.output_dir, 'track_b.pkl')
        with open(track_b_path, 'wb') as f:
            pickle.dump(self.track_b_docs, f)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--db_path", type=str, required=True)
    parser.add_argument("--db_id", type=str, required=True)
    args = parser.parse_args()

    indexer = BirdIndexer(db_path=args.db_path, db_id=args.db_id)
    indexer.build()
