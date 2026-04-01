import json
import os
import random
import re
import sys
import statistics
import multiprocessing
import math
import csv
from tqdm import tqdm
from typing import List, Set, Any, Dict
from concurrent.futures import ProcessPoolExecutor

# ==========================================
# Path Setup
# ==========================================
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import sqlglot
from sqlglot import exp

# [Imports]
# 请确保 link_bge 和 link_splade 在你的PYTHONPATH中或当前目录下
from link_bge import SchemaLinker as BGELinker
from link_splade import SchemaLinker as SPLADELinker

# ==========================================
# Configuration
# ==========================================
BIRD_DEV_PATH = 'data/dev_processed.json'
BGE_INDICES_DIR = 'data/indices_spider'
SPLADE_INDICES_DIR = 'data/indices_spider'

CACHE_FILE = ''
RESULT_LOG_FILE = ''

MAX_WORKERS = 4
SAMPLE_SIZE = 2000


# ==========================================
# Utils
# ==========================================
def normalize_scores(scores_dict):
    """将分数归一化到 0-1 之间"""
    if not scores_dict:
        return {}
    min_val = min(scores_dict.values())
    max_val = max(scores_dict.values())
    if max_val == min_val:
        return {k: 1.0 for k in scores_dict}
    return {k: (v - min_val) / (max_val - min_val) for k, v in scores_dict.items()}


class EvaluatorUtils:
    @staticmethod
    def normalize_for_eval(text: Any) -> str:
        if not isinstance(text, str): text = str(text)
        text = text.lower().strip()
        text = re.sub(r'[^\w\s\.\_]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()


class GoldValueExtractor:
    @staticmethod
    def is_number(s: str) -> bool:
        try:
            float(s)
            return True
        except ValueError:
            return False

    @staticmethod
    def extract_values(sql: str) -> Set[str]:
        values = set()
        try:
            clean_sql = sql.replace('==', '=')
            parsed = sqlglot.parse_one(clean_sql)
            for node in parsed.find_all(exp.Literal):
                val = node.this
                if isinstance(node.parent, (exp.Limit, exp.Offset)): continue
                if isinstance(val, (str, int, float)):
                    values.add(str(val))
            for node in parsed.find_all(exp.Between):
                if isinstance(node.args.get('low'), exp.Literal):
                    values.add(str(node.args['low'].this))
                if isinstance(node.args.get('high'), exp.Literal):
                    values.add(str(node.args['high'].this))
        except:
            strings = re.findall(r"['\"](.*?)['\"]", sql)
            values.update(strings)

        cleaned_values = set()
        for v in values:
            v_clean = str(v).replace('%', '')
            if GoldValueExtractor.is_number(v_clean): continue
            norm_v = EvaluatorUtils.normalize_for_eval(v_clean)
            if norm_v and len(norm_v) >= 1:
                cleaned_values.add(norm_v)
        return cleaned_values


# ==========================================
# Phase 1: Inference Worker
# ==========================================
_worker_cache = {}


def worker_inference_task(payload: Dict[str, Any]):
    global _worker_cache
    db_id = payload['db_id']
    question = payload['question']
    evidence = payload.get('evidence', '')

    if db_id not in _worker_cache:
        try:
            loaders = {}
            if BGELinker: loaders['bge'] = BGELinker(db_id, data_dir=BGE_INDICES_DIR)
            if SPLADELinker: loaders['splade'] = SPLADELinker(db_id, data_dir=SPLADE_INDICES_DIR)
            _worker_cache[db_id] = loaders
        except Exception as e:
            return {"error": str(e)}

    linkers = _worker_cache[db_id]
    query_text = f"{question} {evidence}"

    result_data = {"bge_raw": {}, "splade_raw": {}}

    if 'bge' in linkers:
        try:
            res = linkers['bge'].link_entities(query_text)
            all_items = res.get('track_a_results', []) + res.get('track_b_results', [])
            for item in all_items:
                norm_val = EvaluatorUtils.normalize_for_eval(item['match'])
                score = float(item['score'])
                if score > result_data["bge_raw"].get(norm_val, -999.0):
                    result_data["bge_raw"][norm_val] = score
        except Exception as e:
            pass

    if 'splade' in linkers:
        try:
            res = linkers['splade'].link_entities(query_text)
            all_items = (res.get('track_a_results', []) + res.get('track_b_results', []) + res.get('track_c_results',
                                                                                                   []))
            for item in all_items:
                norm_val = EvaluatorUtils.normalize_for_eval(item['match'])
                score = float(item['score'])
                if score > result_data["splade_raw"].get(norm_val, -999.0):
                    result_data["splade_raw"][norm_val] = score
        except Exception as e:
            pass

    return {"predictions": result_data, "error": None}


# ==========================================
# Phase 2: Advanced Optimization Logic (Modified for Independent Weights 0-2)
# ==========================================
def run_grid_search(cached_data):
    print(f"\n[Phase 2] Starting Hybrid Grid Search (Independent Mode 0.0 - 2.0)...")
    print(f"Goal: Find optimal weights independently for BGE and SPLADE.")

    # === 修改处：定义独立的权重范围 ===
    # 步长设为 0.1，即 [0.0, 0.1, ..., 2.0] 共21个点
    # 如果需要更高精度（例如 0.02），计算量会变成 100x100 = 10000 次，速度会变慢
    step_size = 0.1
    steps = int(2.0 / step_size) + 1
    weight_candidates = [round(x * step_size, 2) for x in range(steps)]

    print(f"Weight Grid: {weight_candidates}")
    print(f"Total combinations: {len(weight_candidates) ** 2}")

    best_balanced = {'score': -1, 'w_bge': 0, 'w_splade': 0}
    best_recall = {'score': -1, 'w_bge': 0, 'w_splade': 0}
    best_clean = {'score': 9999, 'w_bge': 0, 'w_splade': 0}

    with open(RESULT_LOG_FILE, 'w', newline='') as csvfile:
        fieldnames = ['w_bge', 'w_splade', 'R@1', 'R@5', 'R@10', 'MRR@10', 'Avg_Noise@5', 'Combined_Score']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        # === 修改处：双重循环 ===
        for w_bge in weight_candidates:
            for w_splade in weight_candidates:

                # 如果两个权重都是0，没法排序，跳过
                if w_bge == 0 and w_splade == 0:
                    continue

                # --- 评估 ---
                metrics = evaluate_dataset_with_weights(cached_data, w_bge, w_splade)

                r1 = metrics['recall'][1]
                r5 = metrics['recall'][5]
                r10 = metrics['recall'][10]
                mrr10 = metrics['mrr'][10]
                avg_noise = metrics['noise_stats'].get('avg_count_at_5', 0.0)

                # --- 综合分数 ---

                combined_score = (0.8 * r1) + (0.5 * r5) - (0.05 * avg_noise)

                # --- 记录最佳策略 ---

                # 1. Balanced Best
                if combined_score > best_balanced['score']:
                    best_balanced = {'score': combined_score, 'w_bge': w_bge, 'w_splade': w_splade, 'metrics': metrics}

                # 2. Recall Best
                if r10 > best_recall['score']:
                    best_recall = {'score': r10, 'w_bge': w_bge, 'w_splade': w_splade, 'metrics': metrics}

                # 3. Cleanest
                if avg_noise < best_clean['score']:
                    best_clean = {'score': avg_noise, 'w_bge': w_bge, 'w_splade': w_splade, 'metrics': metrics}
                elif avg_noise == best_clean['score'] and combined_score > best_clean.get('tie_breaker', -1):
                    best_clean = {'score': avg_noise, 'w_bge': w_bge, 'w_splade': w_splade, 'metrics': metrics,
                                  'tie_breaker': combined_score}

                # Log (Optional: Print less frequently to avoid spamming console)
                # print(f"BGE={w_bge:.1f} | SPLADE={w_splade:.1f} | Score: {combined_score:.4f}")

                # CSV Write
                writer.writerow({
                    'w_bge': f"{w_bge:.2f}",
                    'w_splade': f"{w_splade:.2f}",
                    'R@1': f"{r1:.4f}",
                    'R@5': f"{r5:.4f}",
                    'R@10': f"{r10:.4f}",
                    'MRR@10': f"{mrr10:.4f}",
                    'Avg_Noise@5': f"{avg_noise:.4f}",
                    'Combined_Score': f"{combined_score:.4f}"
                })

        # 进度提示
        print("Grid search completed.")

    # --- 最终报告 ---
    print("\n" + "=" * 120)
    print(f"🏆 OPTIMIZATION RESULTS (Independent Weights 0-2)")
    print("=" * 120)

    def print_row(title, data, is_noise_metric=False):
        m = data['metrics']
        noise = m['noise_stats'].get('avg_count_at_5', 0.0)
        marker = "🟢" if is_noise_metric else "🔹"
        print(
            f"{marker} {title:<22} | BGE: {data['w_bge']:.2f} | SPLADE: {data['w_splade']:.2f} | "
            f"R@10: {m['recall'][10]:.4f} | MRR@10: {m['mrr'][10]:.4f} | Noise@5: {noise:.4f}"
        )

    print_row("Best Recall (Cover)", best_recall)
    print_row("Best Balanced Score", best_balanced)
    print("-" * 120)
    print_row("Lowest Noise (Clean)", best_clean, is_noise_metric=True)
    print("=" * 120)
    print(f"Details saved to {RESULT_LOG_FILE}")


def evaluate_dataset_with_weights(data_list, w_bge, w_splade):
    # 初始化统计容器
    recall_stats = {1: [], 5: [], 10: []}
    mrr_stats = {10: []}
    empty_gold_retrieved_counts = []

    for item in data_list:
        gold_set = set(item['gold_set'])

        # 归一化
        bge_raw = normalize_scores(item['bge_raw'])
        splade_raw = normalize_scores(item['splade_raw'])

        # 1. 融合分数 (独立权重)
        fused_scores = {}
        all_keys = set(bge_raw.keys()) | set(splade_raw.keys())
        for key in all_keys:
            s_b = bge_raw.get(key, 0.0)
            s_s = splade_raw.get(key, 0.0)
            # 线性加权，不再要求和为1
            final_score = (s_b * w_bge) + (s_s * w_splade)
            fused_scores[key] = final_score

        # 排序
        ranked_preds = sorted(fused_scores.keys(), key=lambda k: fused_scores[k], reverse=True)

        # 2. 统计
        if not gold_set:
            top_5_preds = ranked_preds[:5]
            noise_count = len(top_5_preds)
            empty_gold_retrieved_counts.append(noise_count)
        else:
            relevance = [1 if p in gold_set else 0 for p in ranked_preds]
            num_gold = len(gold_set)
            for k in [1, 5, 10]:
                hits = sum(relevance[:k])
                recall_stats[k].append(hits / num_gold)
            try:
                first_hit = relevance.index(1)
                rank = first_hit + 1
                mrr = 1.0 / rank if rank <= 10 else 0.0
            except ValueError:
                mrr = 0.0
            mrr_stats[10].append(mrr)

    avg_recall = {k: statistics.mean(v) if v else 0.0 for k, v in recall_stats.items()}
    avg_mrr = {k: statistics.mean(v) if v else 0.0 for k, v in mrr_stats.items()}
    avg_noise_at_5 = statistics.mean(empty_gold_retrieved_counts) if empty_gold_retrieved_counts else 0.0

    return {
        'recall': avg_recall,
        'mrr': avg_mrr,
        'noise_stats': {
            'avg_count_at_5': avg_noise_at_5,
            'sample_count': len(empty_gold_retrieved_counts)
        }
    }


# ==========================================
# Main
# ==========================================
def main():
    if os.path.exists(CACHE_FILE):
        print(f"Loading cached inference from {CACHE_FILE}...")
        with open(CACHE_FILE, 'r') as f:
            processed_data = json.load(f)
    else:
        try:
            with open(BIRD_DEV_PATH, 'r') as f:
                raw_data = json.load(f)
        except FileNotFoundError:
            print(f"Dataset not found at {BIRD_DEV_PATH}")
            return

        real_sample_size = min(len(raw_data), SAMPLE_SIZE)
        sampled_data = random.sample(raw_data, real_sample_size)

        tasks = [{'db_id': item['db_id'], 'question': item['question'], 'evidence': item.get('evidence', '')}
                 for item in sampled_data]

        results = []
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            for i, res in tqdm(enumerate(executor.map(worker_inference_task, tasks)), total=len(tasks),
                               desc="Inference"):
                if res['error']: continue
                item = sampled_data[i]
                gold = GoldValueExtractor.extract_values(item['SQL'])
                results.append({
                    "id": i, "db_id": item['db_id'], "gold_set": list(gold),
                    "bge_raw": res['predictions']['bge_raw'],
                    "splade_raw": res['predictions']['splade_raw']
                })

        with open(CACHE_FILE, 'w') as f:
            json.dump(results, f)
        processed_data = results

    run_grid_search(processed_data)


if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    main()
