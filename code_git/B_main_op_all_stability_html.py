# -*- coding: utf-8 -*-
"""候选 K / 指定 K 的十 seed 训练、Stability 与离线 HTML。

全量 TF-IDF 训练；每 seed 取原 composite 前3 K 与原 C_v 拐点 K 的并集。
每候选 K 完成十 seed，保存 Top10、Jaccard矩阵、最佳一对一匹配和45对 Stability。
perplexity 是原训练 BOW 上的诊断值；diversity/Stability 不额外加入 composite。
新脚本只提供人工选择依据，不自动决定最终 K。
"""
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np

STABILITY_CONFIG = {'min_topics': 2,
 'max_topics': 30,
 'seeds': [10, 42, 123, 256, 512, 1024, 1314, 2024, 2025, 2026],
 'text_column': 'kw_v2_new',
 'top_composite_count': 3,
 'top_n': 10,
 'coherence_top_n': 20,
 'coherence_window_size': 110,
 'coherence_processes': 5,
 'reuse_coherence_statistics': True,  # 同一文本/词典/窗口只统计一次词频和共现
 'tfidf_optimize': True,
 'retry_failed_screening': 1,
 'retry_failed_candidates': 1,
 'make_plots': True,
 'output_dir': './lda_results_candidate_stability/'}

COMMON_PARAMS = {'passes': 10, 'chunksize': 2000, 'alpha': 'auto', 'eta': 'auto', 'iterations': 1000 }

COMPOSITE_WEIGHTS = {'coherence': 0.7, 'dispersion': 0.15, 'overlap': 0.15}

TFIDF_DISPERSION_PARAMS = {'method': 'fixed',
 'no_below': 3,
 'no_above': 0.6,
 'fallback_no_below': 10,
 'fallback_no_above': 0.75,
 'no_below_type': 'document',
 'no_below_rate': 0.004,
 'grid_proportions': [0.01, 0.06, 0.11, 0.16, 0.21, 0.26, 0.31, 0.36, 0.41, 0.46],
 'grid_no_above_values': [0.5, 0.6, 0.7, 0.8, 0.9],
 'grid_min_vocab_size': 20}

INPUT_DATA_PATH = 'D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/wos_origin_20260303_kwfromab_v2_clean_update20261021_kw_v2_two_stage.xlsx'

ORIGINAL_SOURCE_SHA256 = '888e75e3b168e012f69cf3cc2831e7743024a6ca4d474590db7c0e50e3a27e91'

HTML_CONFIG = {'topic_counts': [5,16,17,18,19,20], 'output_dir': './lda_results_stability_html/'}

def calculate_topic_overlap(topic_keywords, top_n=10):
    """计算主题间关键词重叠率"""  
    n_topics = len(topic_keywords)
    if n_topics < 2:
        return 0
    
    overlap_scores = []
    word_sets = [set(words[:top_n]) for words in topic_keywords]
    
    for i in range(n_topics):
        for j in range(i+1, n_topics):
            words_i = word_sets[i]
            words_j = word_sets[j]
            
            if len(words_i) == 0 or len(words_j) == 0:
                continue
                
            # 使用Jaccard相似度
            overlap = len(words_i.intersection(words_j)) / len(words_i.union(words_j))
            overlap_scores.append(overlap)
    
    return np.mean(overlap_scores) if overlap_scores else 0


def calculate_topic_dispersion_js(topic_word_matrix):
    """
    使用Jensen-Shannon散度计算主题分散度
    
    JS散度是KL散度的对称版本，范围在0-1之间
    """
    n_topics = topic_word_matrix.shape[0]
    
    if n_topics < 2:
        return 0
    
    js_divergences = []
    
    for i in range(n_topics):
        for j in range(i+1, n_topics):
            # 计算JS散度
            m = 0.5 * (topic_word_matrix[i] + topic_word_matrix[j])
            js_div = 0.5 * (entropy(topic_word_matrix[i], m) + entropy(topic_word_matrix[j], m))
            js_divergences.append(js_div)
    
    if not js_divergences:
        return 0
    
    # JS散度范围是0-1，值越大表示差异越大
    avg_js = np.mean(js_divergences)
    return avg_js


def entropy(p, q=None, base=None):
    """计算熵或相对熵（KL散度）"""
    if q is None:
        # 计算香农熵
        p = np.asarray(p)
        p = p / np.sum(p, keepdims=True)
        mask = p > 0
        return -np.sum(p[mask] * np.log(p[mask])) / (np.log(base) if base else 1)
    else:
        # 计算相对熵（KL散度）
        p = np.asarray(p)
        q = np.asarray(q)
        p = p / np.sum(p, keepdims=True)
        q = q / np.sum(q, keepdims=True)
        mask = (p > 0) & (q > 0)
        return np.sum(p[mask] * np.log(p[mask] / q[mask])) / (np.log(base) if base else 1)


def optimize_tfidf_for_dispersion(texts, method=None, proportion_type=None,
                                 proportion_value=None, verbose=True):
    """fixed 直接使用阈值；adaptive/grid_search 才启用文档或词汇比例参数。"""
    config = TFIDF_DISPERSION_PARAMS
    method = config['method'] if method is None else method
    proportion_type = config['no_below_type'] if proportion_type is None else proportion_type
    proportion_value = config['no_below_rate'] if proportion_value is None else proportion_value
    if method not in ('fixed', 'adaptive', 'grid_search'):
        raise ValueError(f'未知 TF-IDF 方法: {method}')
    if method == 'fixed':
        return config['no_below'], config['no_above']
    if proportion_type not in ('document', 'term', 'percentile') or not 0 <= proportion_value <= 1:
        raise ValueError('比例类型或比例值无效。')
    word_doc_freq = Counter(word for text in texts for word in set(text))
    total_docs = len(texts)
    if not total_docs or not word_doc_freq:
        return config['no_below'], config['no_above']
    frequencies = sorted(word_doc_freq.values(), reverse=True)

    def threshold(proportion):
        if proportion_type == 'document':
            value = int(proportion * total_docs)
        elif proportion_type == 'term':
            count = max(1, int(proportion * len(frequencies)))
            value = frequencies[count - 1]
        else:
            value = int(np.percentile(frequencies, proportion * 100))
        return max(1, min(value, total_docs))

    if method == 'adaptive':
        no_below = threshold(proportion_value)
        no_above = .9 if total_docs < 50 else .8 if total_docs < 200 else .7 if total_docs < 1000 else .5
        if len(set(frequencies)) / len(frequencies) < .3:
            no_above = min(no_above + .1, .9)
        result = no_below, no_above
    else:
        best_score, result = -1, (config['no_below'], config['no_above'])
        proportions = config['grid_proportions']
        for proportion in proportions:
            no_below = threshold(proportion)
            for no_above in config['grid_no_above_values']:
                no_above = round(float(no_above), 2)
                retained = [freq for freq in frequencies if no_below <= freq <= no_above * total_docs]
                if len(retained) < config['grid_min_vocab_size']:
                    continue
                score = .4 * len(retained) / len(frequencies) + .6 * np.mean(retained) / total_docs
                if score > best_score:
                    best_score, result = score, (no_below, no_above)
    if verbose:
        print(f'TF-IDF {method}: no_below={result[0]}, no_above={result[1]:.2f}')
    return result


def train_tfidf_with_dispersion_optimization(df, col, period_name, optimize=True,
                                            no_below=None, no_above=None, return_model=False):
    """显式阈值优先于所选 TF-IDF 模式及关闭优化时的回退阈值。"""
    texts = df[col].tolist()
    dictionary = corpora.Dictionary(texts)
    if optimize:
        below, above = optimize_tfidf_for_dispersion(texts)
    else:
        below = TFIDF_DISPERSION_PARAMS['fallback_no_below']
        above = TFIDF_DISPERSION_PARAMS['fallback_no_above']
    below = below if no_below is None else no_below
    above = above if no_above is None else no_above
    if (not isinstance(below, (int, np.integer)) or isinstance(below, bool)
            or below < 1 or not 0 < above <= 1):
        raise ValueError('TF-IDF 阈值必须满足整数 no_below >= 1、0 < no_above <= 1。')
    dictionary.filter_extremes(no_below=below, no_above=above)
    if not len(dictionary):
        raise ValueError('TF-IDF 过滤后词典为空，请调整阈值或检查关键词。')
    print(f'{period_name} TF-IDF: no_below={below}, no_above={above}, 词汇数={len(dictionary)}')
    corpus = [dictionary.doc2bow(text) for text in texts]
    tfidf_model = models.TfidfModel(corpus)
    corpus_tfidf = tfidf_model[corpus]
    result = texts, dictionary, corpus, corpus_tfidf, below, above
    return (*result, tfidf_model) if return_model else result


def save_json(data, file_path):
    """将 NumPy 类型和缺失值转换为标准 JSON，避免输出 NaN/Infinity。"""
    def clean(value):
        if isinstance(value, np.ndarray):
            return clean(value.tolist())
        if isinstance(value, np.generic):
            return clean(value.item())
        if isinstance(value, dict):
            return {str(key): clean(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(item) for item in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    with open(file_path, 'w', encoding='utf-8') as output:
        json.dump(clean(data), output, ensure_ascii=False, indent=2, allow_nan=False)


def calculate_marginal_gains(topic_numbers, scores):
    """返回 Δ归一化评分/ΔK 及拐点 K；拐点为曲线高于首尾连线的最大偏离点。"""
    topics = np.asarray(topic_numbers, dtype=float)
    values = np.asarray(scores, dtype=float)
    if topics.ndim != 1 or values.shape != topics.shape:
        raise ValueError('主题数与评分必须是一维等长数组。')
    if len(topics) < 2:
        return topics[:0], values[:0], None
    if not np.all(np.isfinite(topics)) or np.any(np.diff(topics) <= 0):
        raise ValueError('主题数必须有限且严格递增。')
    # 仅有效相邻 K 参与差分；不能因为一个失败候选清空整条曲线。
    finite = np.isfinite(values)
    normalized = np.full(values.shape, np.nan)
    if finite.any():
        score_range = np.ptp(values[finite])
        normalized[finite] = ((values[finite] - values[finite].min()) / score_range
                              if score_range > 0 else 0)
    gains = np.diff(normalized) / np.diff(topics)
    knee = None
    if finite.all() and len(topics) >= 3 and values[-1] > values[0]:
        x = (topics - topics[0]) / (topics[-1] - topics[0])
        baseline = normalized[0] + x * (normalized[-1] - normalized[0])
        deviation = normalized - baseline
        index = int(np.argmax(deviation[1:-1])) + 1
        if deviation[index] > 1e-8:
            knee = topic_numbers[index]
    return topics[1:], gains, knee


METRIC_NAMES = ('coherence', 'diversity', 'overlap', 'perplexity', 'dispersion', 'composite')
SCORE_COLUMNS = ['random_seed', 'n_topics', 'attempt', 'status', *METRIC_NAMES,
                 'log_perplexity', 'error']


def csv_record(row, columns):
    record = {key: row.get(key) for key in columns}
    for key, value in record.items():
        if isinstance(value, (list, dict, tuple)):
            record[key] = json.dumps(value, ensure_ascii=False)
        elif isinstance(value, (float, np.floating)) and not np.isfinite(value):
            record[key] = None
    return record


def write_csv(path, rows, columns=None):
    """一次性导出最终表，格式与增量日志一致。"""
    rows = list(rows)
    columns = columns or list(dict.fromkeys(key for row in rows for key in row))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(csv_record(row, columns) for row in rows)


@contextmanager
def csv_log(path, columns):
    """日志每次只追加一行并 flush，避免反复重写前面的训练记录。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        output.flush()

        def append(row):
            writer.writerow(csv_record(row, columns))
            output.flush()

        yield append


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_stability_config(config):
    seeds = config['seeds']
    if (len(seeds) != 10 or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(set(seeds)) != 10):
        raise ValueError('需要十个互不相同的合法整数 seed。')
    if (type(config['min_topics']) is not int or type(config['max_topics']) is not int
            or not 2 <= config['min_topics'] <= config['max_topics']):
        raise ValueError('主题数必须满足整数 2 <= min_topics <= max_topics。')
    if config['top_n'] != 10 or config['top_composite_count'] != 3:
        raise ValueError('已确认方案要求 Top-10 主题词与 composite 前3个 K。')
    if (type(config['coherence_top_n']) is not int or config['coherence_top_n'] < 2
            or type(config['coherence_window_size']) is not int or config['coherence_window_size'] < 2
            or type(config['coherence_processes']) is not int or config['coherence_processes'] < 1):
        raise ValueError('C_v 的 Top-N、窗口和进程数无效。')
    if type(config['reuse_coherence_statistics']) is not bool:
        raise ValueError('reuse_coherence_statistics 必须为布尔值。')
    for key in ('retry_failed_screening', 'retry_failed_candidates'):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError(f'{key} 必须为非负整数。')
    if set(COMPOSITE_WEIGHTS) != {'coherence', 'dispersion', 'overlap'} or not all(
            np.isfinite(value) and value >= 0 for value in COMPOSITE_WEIGHTS.values()):
        raise ValueError('原 composite 权重必须为有限非负数。')
    if not any(COMPOSITE_WEIGHTS.values()):
        raise ValueError('composite 权重不能全为零。')
    reserved = {'corpus', 'id2word', 'num_topics', 'random_state'} & set(COMMON_PARAMS)
    if reserved:
        raise ValueError(f'训练参数与固定实验控制项冲突: {sorted(reserved)}')
    for key in ('passes', 'chunksize', 'iterations'):
        if key in COMMON_PARAMS and (type(COMMON_PARAMS[key]) is not int or COMMON_PARAMS[key] < 1):
            raise ValueError(f'{key} 必须为正整数。')


def valid_score(row):
    try:
        return (row.get('status') == 'success' and all(np.isfinite(row[key]) for key in METRIC_NAMES)
                and row['perplexity'] > 0)
    except (KeyError, TypeError, ValueError):
        return False


def nominate_candidates(grid_scores, config):
    """每 seed 的 composite 前3 K，加现有 C_v 收益递减拐点；最后取并集。"""
    topic_numbers = list(range(config['min_topics'], config['max_topics'] + 1))
    cells = {}
    for row in grid_scores:
        key = row['random_seed'], row['n_topics']
        if key in cells:
            raise ValueError(f'重复的网格单元: {key}')
        if key[0] not in config['seeds'] or key[1] not in topic_numbers:
            raise ValueError(f'网格单元超出配置: {key}')
        cells[key] = row
    nominations, summaries, marginal_rows = [], [], []
    union = set()
    for seed in config['seeds']:
        available = [cells[seed, k] for k in topic_numbers
                     if (seed, k) in cells and valid_score(cells[seed, k])]
        top_rows = sorted(available, key=lambda row: (-row['composite'], row['n_topics']))[:3]
        cv = [cells[seed, k]['coherence'] if (seed, k) in cells and valid_score(cells[seed, k])
              else np.nan for k in topic_numbers]
        gain_k, gains, knee = calculate_marginal_gains(topic_numbers, cv)
        selected = set()
        for rank, row in enumerate(top_rows, 1):
            selected.add(row['n_topics'])
            nominations.append({'random_seed': seed, 'n_topics': row['n_topics'],
                                'source': 'composite_top3', 'rank': rank,
                                'composite': row['composite'], 'coherence': row['coherence']})
        if knee is not None:
            knee = int(knee)
            selected.add(knee)
            row = cells[seed, knee]
            nominations.append({'random_seed': seed, 'n_topics': knee, 'source': 'coherence_knee',
                                'rank': None, 'composite': row['composite'], 'coherence': row['coherence']})
        complete = len(available) == len(topic_numbers)
        summaries.append({'random_seed': seed, 'top3_K': [row['n_topics'] for row in top_rows],
                          'coherence_knee_K': knee, 'candidate_K': sorted(selected),
                          'screening_complete': complete,
                          'successful_grid_points': len(available), 'expected_grid_points': len(topic_numbers),
                          'knee_status': ('unavailable_incomplete_screening' if not complete else
                                          'detected' if knee is not None else 'not_detected_under_original_rule')})
        marginal_rows.extend({'random_seed': seed, 'n_topics': int(k), 'normalized_coherence_gain': float(gain),
                              'coherence_knee_K': knee} for k, gain in zip(gain_k, gains))
        union.update(selected)
    return {'candidate_K': sorted(union), 'candidate_union_complete': all(row['screening_complete'] for row in summaries),
            'nominations': nominations,
            'per_seed': summaries, 'marginal_gains': marginal_rows}


def topic_word_sets(topics):
    sets = [set(topic['words']) for topic in topics]
    if not sets or any(not words for words in sets):
        raise ValueError('主题词集合不能为空。')
    ids = [topic['topic_id'] for topic in topics]
    if ids != list(range(len(topics))):
        raise ValueError('主题必须按连续 topic_id=0..K-1 保存。')
    return sets


def match_topics(topics_a, topics_b, solver=None):
    """最大化 Top10 Jaccard 总和的一对一指派；不按 topic_id 硬对齐。"""
    return match_word_sets(topic_word_sets(topics_a), topic_word_sets(topics_b), solver)


def match_word_sets(sets_a, sets_b, solver=None):
    """共享已生成的词集合；交集只算一次，利用集合大小得到并集大小。"""
    if solver is None:
        from scipy.optimize import linear_sum_assignment
        solver = linear_sum_assignment
    if len(sets_a) != len(sets_b):
        raise ValueError('Stability 只比较相同 K 的模型。')
    intersections = np.fromiter((len(a & b) for a in sets_a for b in sets_b), dtype=np.int64).reshape(len(sets_a), len(sets_b))
    sizes_a = np.array([len(words) for words in sets_a])
    sizes_b = np.array([len(words) for words in sets_b])
    matrix = intersections / (sizes_a[:, None] + sizes_b[None, :] - intersections)
    rows, columns = solver(1 - matrix)
    rows, columns = np.asarray(rows), np.asarray(columns)
    if (sorted(rows.tolist()) != list(range(len(sets_a)))
            or sorted(columns.tolist()) != list(range(len(sets_b)))):
        raise ValueError('指派结果不是完整的一对一匹配。')
    matches = []
    for i, j in zip(rows, columns):
        shared = sets_a[i] & sets_b[j]
        matches.append({'topic_a': int(i), 'topic_b': int(j), 'jaccard': float(matrix[i, j]),
                        'shared_words': sorted(shared), 'intersection_size': len(shared),
                        'union_size': len(sets_a[i]) + len(sets_b[j]) - len(shared)})
    return matrix, matches, float(np.mean([row['jaccard'] for row in matches]))


def sample_stats(values):
    values = list(values)
    if not values:
        return None, None
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else None


def analyze_candidate_stability(candidate_k, model_cells, config, output_dir, solver=None):
    """保存矩阵和匹配；完整十 seed 才在主 Stability 列报告45对的均值。"""
    output_dir = Path(output_dir)
    pair_rows, match_rows, topic_values, summaries, candidate_topics = [], [], {}, [], []
    expected_pairs = len(config['seeds']) * (len(config['seeds']) - 1) // 2
    for k in sorted(candidate_k):
        available = [seed for seed in config['seeds']
                     if (seed, k) in model_cells and valid_score(model_cells[seed, k]['score'])]
        word_sets = {}
        for seed in available:
            cell = model_cells[seed, k]
            if len(cell['topics']) != k:
                raise ValueError(f'K={k}, seed={seed} 的主题数与元数据不一致。')
            word_sets[seed] = topic_word_sets(cell['topics'])
            for topic in cell['topics']:
                for rank, (word, probability) in enumerate(zip(topic['words'], topic['probabilities']), 1):
                    candidate_topics.append({'n_topics': k, 'random_seed': seed, 'topic_id': topic['topic_id'],
                                             'rank': rank, 'word': word, 'probability': probability})
        similarities = []
        for seed_a, seed_b in combinations(available, 2):
            matrix, matches, stability = match_word_sets(word_sets[seed_a], word_sets[seed_b], solver)
            similarities.append(stability)
            pair_rows.append({'n_topics': k, 'seed_a': seed_a, 'seed_b': seed_b,
                              'matched_topics': len(matches), 'stability': stability})
            matrix_rows = [{'topic_a': index, **{f'topic_b_{j}': float(value) for j, value in enumerate(row)}}
                           for index, row in enumerate(matrix)]
            write_csv(output_dir / 'jaccard_matrices' / f'K_{k}' / f'seed_{seed_a}__seed_{seed_b}.csv', matrix_rows)
            for match in matches:
                match_rows.append({'n_topics': k, 'seed_a': seed_a, 'seed_b': seed_b, **match})
                topic_values.setdefault((k, seed_a, match['topic_a']), []).append(match['jaccard'])
                topic_values.setdefault((k, seed_b, match['topic_b']), []).append(match['jaccard'])
        complete = len(available) == len(config['seeds']) and len(similarities) == expected_pairs
        mean, std = sample_stats(similarities)
        row = {'n_topics': k, 'successful_seeds': len(available), 'expected_seeds': len(config['seeds']),
               'complete_10_seed': complete, 'model_pairs': len(similarities), 'expected_pairs': expected_pairs,
               'stability_mean': mean if complete else None, 'stability_std': std if complete else None,
               'stability_min': min(similarities) if complete else None,
               'stability_p10': float(np.percentile(similarities, 10)) if complete else None,
               'partial_stability_mean': mean if not complete else None,
               'missing_seeds': [seed for seed in config['seeds'] if seed not in available]}
        for metric in METRIC_NAMES:
            mean, std = sample_stats(model_cells[seed, k]['score'][metric] for seed in available)
            row[metric + '_mean'], row[metric + '_std'] = mean, std
        summaries.append(row)
    topic_rows = []
    for (k, seed, topic_id), values in sorted(topic_values.items()):
        mean, std = sample_stats(values)
        topic_rows.append({'n_topics': k, 'random_seed': seed, 'topic_id': topic_id,
                           'matched_models': len(values), 'mean_matched_jaccard': mean,
                           'std_matched_jaccard': std, 'min_matched_jaccard': min(values)})
    write_csv(output_dir / 'candidate_metrics_summary.csv', summaries)
    write_csv(output_dir / 'pairwise_stability.csv', pair_rows,
              ['n_topics', 'seed_a', 'seed_b', 'matched_topics', 'stability'])
    write_csv(output_dir / 'topic_matches.csv', match_rows,
              ['n_topics', 'seed_a', 'seed_b', 'topic_a', 'topic_b', 'jaccard',
               'shared_words', 'intersection_size', 'union_size'])
    write_csv(output_dir / 'topic_stability.csv', topic_rows,
              ['n_topics', 'random_seed', 'topic_id', 'matched_models',
               'mean_matched_jaccard', 'std_matched_jaccard', 'min_matched_jaccard'])
    write_csv(output_dir / 'candidate_topics_top10.csv', candidate_topics,
              ['n_topics', 'random_seed', 'topic_id', 'rank', 'word', 'probability'])
    return summaries


def extract_topics(model, top_n=10):
    topics = []
    for topic_id in range(model.num_topics):
        words = model.show_topic(topic_id, topn=top_n)
        if (len(words) != top_n or len(set(word for word, _ in words)) != top_n
                or any(not np.isfinite(probability) or probability < 0 for _, probability in words)):
            raise ValueError(f'topic={topic_id} 不能生成有效且不重复的 Top-{top_n}。')
        topics.append({'topic_id': topic_id, 'words': [word for word, _ in words],
                       'probabilities': [float(probability) for _, probability in words]})
    return topics


def prepare_coherence_statistics(texts, dictionary):
    """预计算相同参考语料的实际计数，不改变窗口、概率公式或模型的主题排序。"""
    cfg = STABILITY_CONFIG
    if not cfg['reuse_coherence_statistics']:
        return None
    coherence = CoherenceModel(topics=[list(dictionary.token2id)], texts=texts, dictionary=dictionary,
        coherence='c_v', topn=cfg['coherence_top_n'], window_size=cfg['coherence_window_size'],
        processes=cfg['coherence_processes'])
    # 自配对仅指定需要统计的全部词ID；统计仍来自原始文本，不加入任何虚构共现。
    segments = [[(word_id, word_id) for word_id in dictionary.token2id.values()]]
    accumulator = coherence.estimate_probabilities(segmented_topics=segments)
    if not set(dictionary.token2id.values()).issubset(accumulator.relevant_ids):
        raise RuntimeError('C_v 统计未覆盖整个词典，不能安全复用。')
    return coherence


def evaluate_original_protocol(model, texts, dictionary, corpus_bow, topics, coherence_model=None):
    """保留原 C_v/JS/overlap/训练 BOW 诊断困惑度与未归一化 composite。"""
    cfg = STABILITY_CONFIG
    if coherence_model is None:
        coherence_model = CoherenceModel(model=model, texts=texts, dictionary=dictionary,
            coherence='c_v', topn=cfg['coherence_top_n'], window_size=cfg['coherence_window_size'],
            processes=cfg['coherence_processes'])
    else:
        coherence_model.model = model  # 公共 setter 自动更新主题，保留覆盖完整词典的统计
    coherence = float(coherence_model.get_coherence())
    matrix = model.get_topics() + 1e-10
    matrix = matrix / matrix.sum(axis=1, keepdims=True)
    dispersion = float(calculate_topic_dispersion_js(matrix))
    keywords = [topic['words'] for topic in topics]
    overlap = float(calculate_topic_overlap(keywords, top_n=10))
    diversity = len(set(word for words in keywords for word in words)) / (model.num_topics * 10)
    log_perplexity = float(model.log_perplexity(corpus_bow))
    perplexity = float(np.exp2(-log_perplexity))
    composite = (coherence * COMPOSITE_WEIGHTS['coherence']
                 + dispersion * COMPOSITE_WEIGHTS['dispersion'] - overlap * COMPOSITE_WEIGHTS['overlap'])
    return {'coherence': coherence, 'dispersion': dispersion, 'overlap': overlap,
            'diversity': float(diversity), 'perplexity': perplexity,
            'log_perplexity': log_perplexity, 'composite': float(composite)}


def fit_cached_model(seed, k, texts, dictionary, bow, tfidf, cache_root, attempt=1, coherence_model=None):
    directory = Path(cache_root) / f'seed_{seed}' / f'K_{k}'
    directory.mkdir(parents=True, exist_ok=True)
    row = {'random_seed': seed, 'n_topics': k, 'attempt': attempt, 'status': 'failed', 'error': ''}
    cell = {'score': row, 'topics': [], 'cache_dir': str(directory)}
    try:
        params = {'per_word_topics': True, **COMMON_PARAMS}
        model = LdaModel(corpus=tfidf, id2word=dictionary, num_topics=k, random_state=seed, **params)
        cell['topics'] = extract_topics(model)
        quality = evaluate_original_protocol(model, texts, dictionary, bow, cell['topics'], coherence_model=coherence_model)
        row.update(quality)
        invalid = [name for name, value in quality.items() if not np.isfinite(value)]
        if invalid:
            raise ValueError(f'非有限评分: {invalid}')
        model.save(str(directory / 'lda_model.gensim'))
        row['status'] = 'success'
        save_json({'random_seed': seed, 'n_topics': k, 'attempt': attempt, 'metrics': row,
                   'training_params': params, 'learned_alpha': model.alpha, 'learned_eta': model.eta},
                  directory / 'model_info.json')
        save_json(cell['topics'], directory / 'topics_top10.json')
        topic_rows = [{'topic_id': topic['topic_id'], 'rank': rank, 'word': word, 'probability': probability}
                      for topic in cell['topics'] for rank, (word, probability) in
                      enumerate(zip(topic['words'], topic['probabilities']), 1)]
        write_csv(directory / 'topics_top10.csv', topic_rows)
        # 仅增加展示数据，不做推断、不改变模型随机状态或原评分。
        try:
            save_json({'schema_version': 1, 'n_topics': k, 'random_seed': seed,
                       'words': [dictionary[i] for i in range(len(dictionary))],
                       'topic_probabilities': model.get_topics()}, directory / 'relevance_topics.json')
        except Exception as error:
            print(f'  relevance 全词表未保存，HTML 将回退原 Top-10: {type(error).__name__}: {error}')
    except Exception as error:
        row['status'], row['error'] = 'failed', f'{type(error).__name__}: {error}'
    cv = row.get('coherence')
    cv_text = f'{cv:.6f}' if cv is not None and np.isfinite(cv) else 'N/A'
    print(f"seed={seed}, K={k}, attempt={attempt}: {row['status']}, C_v={cv_text}")
    if row['error']:
        print('  ' + row['error'])
    return cell


def promote_model_directory(source, destination, cache_root, output_dir):
    """同盘重命名完整模型目录，保留侧文件并避免复制；只允许移动本次私有缓存。"""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    cache_root, output_dir = Path(cache_root).resolve(), Path(output_dir).resolve()
    models_root = (output_dir / 'models').resolve()
    if (not cache_root.is_relative_to(output_dir) or source == cache_root
            or not source.is_relative_to(cache_root) or destination == models_root
            or not destination.is_relative_to(models_root)):
        raise ValueError('模型移动路径超出本次运行的私有缓存或模型目录。')
    if destination.exists():
        raise FileExistsError(f'模型目标已存在: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    source.rename(destination)


def plot_stability_results(grid_scores, nomination, summaries, output_dir):
    import matplotlib.pyplot as plt
    output_dir = Path(output_dir)
    for seed in STABILITY_CONFIG['seeds']:
        rows = sorted([row for row in grid_scores if row['random_seed'] == seed], key=lambda row: row['n_topics'])
        k = [row['n_topics'] for row in rows]
        cv = [row['coherence'] if valid_score(row) else np.nan for row in rows]
        composite = [row['composite'] if valid_score(row) else np.nan for row in rows]
        info = next(row for row in nomination['per_seed'] if row['random_seed'] == seed)
        gain_k, gains, _ = calculate_marginal_gains(k, cv)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        axes[0].plot(k, cv, 'bo-', markersize=3)
        axes[1].plot(gain_k, gains, 'bo-', markersize=3)
        axes[2].plot(k, composite, 'go-', markersize=3)
        for topic_k in info['top3_K']:
            position = k.index(topic_k)
            axes[2].plot(topic_k, composite[position], 'r*', markersize=12)
        for ax, title in zip(axes, ['Coherence (original reference)', 'Normalized coherence marginal gain',
                                    'Original composite (red stars: top 3)']):
            if info['coherence_knee_K'] is not None:
                ax.axvline(info['coherence_knee_K'], color='purple', linestyle='--', label=f"Knee K={info['coherence_knee_K']}")
                ax.legend(fontsize=8)
            ax.set(xlabel='Number of topics (K)', title=title)
            ax.grid(True, alpha=.3)
        fig.suptitle(f'seed={seed}; candidate K={info["candidate_K"]}')
        fig.tight_layout()
        fig.savefig(output_dir / f'seed_{seed}_screening.png', dpi=200)
        plt.close(fig)
    if summaries:
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        for ax, metric in zip(axes.flat, ['coherence', 'diversity', 'overlap', 'perplexity', 'stability', 'composite']):
            ks = [row['n_topics'] for row in summaries]
            means = [row[metric + '_mean'] if row['complete_10_seed'] else np.nan for row in summaries]
            errors = [row[metric + '_std'] if row['complete_10_seed'] else np.nan for row in summaries]
            ax.plot(ks, means, 'o-')
            valid = np.isfinite(means)
            if valid.any():
                ax.errorbar(np.array(ks)[valid], np.array(means)[valid],
                            yerr=np.array(errors)[valid], fmt='none', capsize=3)
            else:
                ax.text(.5, .5, 'No complete 10-seed candidate', ha='center', transform=ax.transAxes)
            ax.set(xlabel='Candidate K', ylabel=metric, title=metric)
            ax.grid(True, alpha=.3)
        fig.suptitle('Candidate K comparison: mean +/- sample SD; no automatic final K')
        fig.text(.5, .02, 'Stability SD describes dependent model pairs; it is not a confidence interval. '
                 'Incomplete K remain in CSV but are omitted here.', ha='center', fontsize=9)
        fig.tight_layout(rect=(0, .05, 1, .95))
        fig.savefig(output_dir / 'candidate_metrics.png', dpi=300)
        plt.close(fig)


def run_candidate_stability(output_base=None):
    """同一全量 TF-IDF 网格筛选，保留候选模型并做十 seed 一对一主题匹配。"""
    global pd, corpora, models, LdaModel, CoherenceModel
    import pandas as pd
    from gensim import corpora, models
    from gensim.models import LdaModel, CoherenceModel
    from scipy.optimize import linear_sum_assignment
    from importlib.metadata import version

    config = STABILITY_CONFIG
    validate_stability_config(config)
    output_base = Path(config['output_dir'] if output_base is None else output_base).resolve()
    output_dir = output_base / ('run_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    output_dir.mkdir(parents=True, exist_ok=False)
    raw = pd.read_excel(INPUT_DATA_PATH).fillna('')
    if config['text_column'] not in raw.columns:
        raise ValueError(f"输入缺少关键词列 {config['text_column']}")
    values = raw[config['text_column']].tolist()
    texts = [[word.strip() for word in value.split(';') if word.strip()]
             if isinstance(value, str) else [] for value in values]
    if len(texts) < 10:
        raise ValueError('文档不足10条。')
    _, dictionary, bow, transformed, below, above, tfidf_model = train_tfidf_with_dispersion_optimization(
        pd.DataFrame({'tokens': texts}), 'tokens', 'ALL_YEARS',
        optimize=config['tfidf_optimize'], return_model=True)
    if len(dictionary) < 10:
        raise ValueError('过滤词典不足10词，无法保存每主题 Top-10，请调整词汇过滤阈值。')
    tfidf = [list(doc) for doc in transformed]
    dictionary.save(str(output_dir / 'dictionary.gensim'))
    # 直接保存生成 transformed 的同一个模型，不重复拟合。
    tfidf_model.save(str(output_dir / 'tfidf_model.gensim'))
    save_json({'bow': bow, 'tfidf': tfidf}, output_dir / 'visualization_corpus.json')
    save_relevance_reference(output_dir, dictionary, bow)
    reference_words = {word for doc in texts for word in doc}
    missing = sorted(set(dictionary.token2id) - reference_words)
    if missing:
        raise ValueError(f'C_v 参考文本缺少词典词: {missing[:10]}')
    snapshot = {'config': config, 'common_params': COMMON_PARAMS, 'tfidf_config': TFIDF_DISPERSION_PARAMS,
                'composite_weights': COMPOSITE_WEIGHTS,
                'composite_formula': 'coherence_weight*Cv + dispersion_weight*JS - overlap_weight*overlap',
                'effective_tfidf': {'no_below': below, 'no_above': above},
                'input_data': str(Path(INPUT_DATA_PATH).resolve()), 'input_sha256': file_sha256(INPUT_DATA_PATH),
                'source_sha256': file_sha256(__file__), 'original_source_sha256': ORIGINAL_SOURCE_SHA256,
                'documents': len(texts), 'vocab_size': len(dictionary),
                'coherence_reference': 'original full tokenized keyword texts; no held-out split',
                'training_corpus': 'TF-IDF over original full corpus',
                'perplexity_reference': 'original training BOW; diagnostic for TF-IDF-trained LDA, not held-out prediction',
                'stability_definition': 'mean of 45 model-pair mean matched Top-10 Jaccard scores',
                'stability_sd_note': 'model pairs share models; descriptive SD only, no SE/CI from 45 independent samples',
                'cache_note': 'temporary screening models; candidate directories renamed with all Gensim sidecars',
                'coherence_statistics_reused': config['reuse_coherence_statistics'],
                'versions': {name: version(name) for name in ('numpy', 'pandas', 'gensim', 'scipy')}}
    save_json(snapshot, output_dir / 'experiment_config.json')
    coherence_model, coherence_cache_error = None, None
    try:
        coherence_model = prepare_coherence_statistics(texts, dictionary)
    except Exception as error:
        # 缓存是提速选项，初始化失败不应绕过原来的逐模型记录和重试。
        coherence_cache_error = f'{type(error).__name__}: {error}'
        print(f'C_v 统计缓存未启用，回到原逐模型计算: {coherence_cache_error}')
    snapshot['coherence_statistics_reused'] = coherence_model is not None
    snapshot['coherence_cache_error'] = coherence_cache_error
    save_json(snapshot, output_dir / 'experiment_config.json')
    topic_numbers = list(range(config['min_topics'], config['max_topics'] + 1))
    grid_scores, cells = [], {}
    grid_topic_path = output_dir / 'screening_topics_top10.jsonl'
    with tempfile.TemporaryDirectory(prefix='_screening_', dir=output_dir) as cache_root:
        with grid_topic_path.open('w', encoding='utf-8') as topic_file, \
                csv_log(output_dir / 'training_attempts.csv', SCORE_COLUMNS + ['phase']) as append_attempt:
            def record_attempt(cell, phase):
                append_attempt({**cell['score'], 'phase': phase})
                topic_file.write(json.dumps({'random_seed': cell['score']['random_seed'],
                    'n_topics': cell['score']['n_topics'], 'attempt': cell['score']['attempt'],
                    'phase': phase, 'status': cell['score']['status'], 'topics': cell['topics']}, ensure_ascii=False) + '\n')
                topic_file.flush()

            with csv_log(output_dir / 'grid_scores.csv', SCORE_COLUMNS) as append_grid:
                for seed in config['seeds']:
                    for k in topic_numbers:
                        cell = fit_cached_model(seed, k, texts, dictionary, bow, tfidf, cache_root,
                                                coherence_model=coherence_model)
                        record_attempt(cell, 'screening')
                        for retry in range(config['retry_failed_screening']):
                            if valid_score(cell['score']):
                                break
                            cell = fit_cached_model(seed, k, texts, dictionary, bow, tfidf, cache_root,
                                                    cell['score']['attempt'] + 1, coherence_model=coherence_model)
                            record_attempt(cell, 'screening_retry')
                        cells[seed, k] = cell
                        grid_scores.append(dict(cell['score']))
                        append_grid(cell['score'])
            # 补齐成功后重新提名，避免沿用失败筛选阶段产生的过时 Top3 或拐点。
            retried_candidates = set()
            while True:
                grid_scores = [dict(cells[seed, k]['score']) for seed in config['seeds'] for k in topic_numbers]
                nomination = nominate_candidates(grid_scores, config)
                pending = [(seed, k) for k in nomination['candidate_K'] for seed in config['seeds']
                           if not valid_score(cells[seed, k]['score']) and (seed, k) not in retried_candidates]
                if not pending or not config['retry_failed_candidates']:
                    break
                for seed, k in pending:
                    cell = cells[seed, k]
                    for retry in range(config['retry_failed_candidates']):
                        cell = fit_cached_model(seed, k, texts, dictionary, bow, tfidf, cache_root,
                                                cell['score']['attempt'] + 1, coherence_model=coherence_model)
                        record_attempt(cell, 'candidate_backfill')
                        if valid_score(cell['score']):
                            break
                    cells[seed, k] = cell
                    retried_candidates.add((seed, k))
            write_csv(output_dir / 'grid_scores.csv', grid_scores, SCORE_COLUMNS)
        nomination = nominate_candidates(grid_scores, config)
        save_json(nomination, output_dir / 'candidate_selection.json')
        write_csv(output_dir / 'candidate_nominations.csv', nomination['nominations'],
                  ['random_seed', 'n_topics', 'source', 'rank', 'composite', 'coherence'])
        write_csv(output_dir / 'coherence_marginal_gains.csv', nomination['marginal_gains'],
                  ['random_seed', 'n_topics', 'normalized_coherence_gain', 'coherence_knee_K'])
        if not nomination['candidate_K']:
            raise RuntimeError('没有成功候选；网格分数及错误已保存。')
        with csv_log(output_dir / 'candidate_model_scores.csv', SCORE_COLUMNS + ['model_directory']) as append_candidate:
            for k in nomination['candidate_K']:
                for seed in config['seeds']:
                    cell = cells[seed, k]
                    row = dict(cell['score'])
                    row['model_directory'] = None
                    if valid_score(row):
                        destination = output_dir / 'models' / f'K_{k}' / f'seed_{seed}'
                        promote_model_directory(cell['cache_dir'], destination, cache_root, output_dir)
                        row['model_directory'] = str(destination.relative_to(output_dir))
                    append_candidate(row)
        summaries = analyze_candidate_stability(nomination['candidate_K'], cells, config,
                                                 output_dir, solver=linear_sum_assignment)
    for row in summaries:
        row['candidate_union_complete'] = nomination['candidate_union_complete']
        sources = [item for item in nomination['nominations'] if item['n_topics'] == row['n_topics']]
        row['nominating_seeds'] = sorted(set(item['random_seed'] for item in sources))
        row['top3_nomination_count'] = sum(item['source'] == 'composite_top3' for item in sources)
        row['knee_nomination_count'] = sum(item['source'] == 'coherence_knee' for item in sources)
    write_csv(output_dir / 'candidate_metrics_summary.csv', summaries)
    save_json({'candidate_K': nomination['candidate_K'],
               'candidate_union_complete': nomination['candidate_union_complete'], 'summaries': summaries,
               'automatic_final_K': None, 'manual_selection_required': True}, output_dir / 'stability_results.json')
    if config['make_plots']:
        plot_stability_results(grid_scores, nomination, summaries, output_dir)
    print(f'\n候选 K 并集: {nomination["candidate_K"]}')
    print(f'结果已保存到 {output_dir}；请结合主题词、指标和 Stability 人工选择最终 K。')
    return {'output_dir': str(output_dir), 'nomination': nomination, 'summary': summaries}




def validate_topic_counts(topic_counts):
    values = list(topic_counts)
    if not values or any(type(k) is not int or k < 2 for k in values):
        raise ValueError('请指定一个或多个整数 K >= 2。')
    if len(set(values)) != len(values):
        raise ValueError('指定的 K 不能重复。')
    return sorted(values)


def run_selected_topics(topic_counts=None, output_base=None):
    """直接训练指定 K，保留原训练/评分口径，不重新执行 K 网格筛选。"""
    global pd, corpora, models, LdaModel, CoherenceModel
    import pandas as pd
    from gensim import corpora, models
    from gensim.models import LdaModel, CoherenceModel
    from scipy.optimize import linear_sum_assignment
    from importlib.metadata import version

    ks = validate_topic_counts(HTML_CONFIG['topic_counts'] if topic_counts is None else topic_counts)
    config = dict(STABILITY_CONFIG)
    validate_stability_config(config)
    output = Path(HTML_CONFIG['output_dir'] if output_base is None else output_base).resolve()
    output /= 'run_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output.mkdir(parents=True, exist_ok=False)
    raw = pd.read_excel(INPUT_DATA_PATH).fillna('')
    if config['text_column'] not in raw.columns:
        raise ValueError(f"输入缺少关键词列 {config['text_column']}")
    texts = [[w.strip() for w in value.split(';') if w.strip()] if isinstance(value, str) else []
             for value in raw[config['text_column']].tolist()]
    if len(texts) < 10:
        raise ValueError('文档不足10条。')
    _, dictionary, bow, transformed, below, above, tfidf_model = train_tfidf_with_dispersion_optimization(
        pd.DataFrame({'tokens': texts}), 'tokens', 'ALL_YEARS',
        optimize=config['tfidf_optimize'], return_model=True)
    if len(dictionary) < 10:
        raise ValueError('过滤词典不足10词，无法保存每主题 Top-10。')
    tfidf = [list(doc) for doc in transformed]
    dictionary.save(str(output / 'dictionary.gensim'))
    tfidf_model.save(str(output / 'tfidf_model.gensim'))
    save_json({'bow': bow, 'tfidf': tfidf}, output / 'visualization_corpus.json')
    save_relevance_reference(output, dictionary, bow)
    snapshot = {'mode': 'selected', 'selected_K': ks, 'config': config,
                'actual_output_directory': str(output), 'html_config': HTML_CONFIG,
                'common_params': COMMON_PARAMS, 'tfidf_config': TFIDF_DISPERSION_PARAMS,
                'composite_weights': COMPOSITE_WEIGHTS,
                'effective_tfidf': {'no_below': below, 'no_above': above},
                'input_data': str(Path(INPUT_DATA_PATH).resolve()), 'input_sha256': file_sha256(INPUT_DATA_PATH),
                'source_sha256': file_sha256(__file__), 'original_source_sha256': ORIGINAL_SOURCE_SHA256,
                'documents': len(texts), 'vocab_size': len(dictionary),
                'training_corpus': 'original full TF-IDF corpus; no held-out split',
                'coherence_reference': 'original full keyword texts; Top-20/window110 by default',
                'perplexity_reference': 'original training BOW; diagnostic, not held-out prediction',
                'stability_definition': 'mean of 45 model-pair mean matched Top-10 Jaccard scores',
                'stability_sd_note': 'dependent model pairs; descriptive SD, not a confidence interval',
                'versions': {name: version(name) for name in ('numpy', 'pandas', 'gensim', 'scipy')}}
    save_json(snapshot, output / 'experiment_config.json')
    coherence_model = None
    try:
        coherence_model = prepare_coherence_statistics(texts, dictionary)
        snapshot['coherence_cache_error'] = None
    except Exception as error:
        snapshot['coherence_cache_error'] = f'{type(error).__name__}: {error}'
        print('C_v 缓存初始化失败，回到原逐模型计算:', snapshot['coherence_cache_error'])
    snapshot['coherence_statistics_reused'] = coherence_model is not None
    save_json(snapshot, output / 'experiment_config.json')
    cells = {}
    with tempfile.TemporaryDirectory(prefix='_selected_', dir=output) as cache_root, \
            csv_log(output / 'training_attempts.csv', SCORE_COLUMNS + ['phase']) as log_attempt, \
            csv_log(output / 'candidate_model_scores.csv', SCORE_COLUMNS + ['model_directory']) as log_model:
        for seed in config['seeds']:
            for k in ks:
                cell = None
                retries = config['retry_failed_screening'] + config['retry_failed_candidates']
                for attempt in range(1, retries + 2):
                    cell = fit_cached_model(seed, k, texts, dictionary, bow, tfidf, cache_root,
                                            attempt=attempt, coherence_model=coherence_model)
                    log_attempt({**cell['score'], 'phase': 'selected' if attempt == 1 else 'selected_retry'})
                    if valid_score(cell['score']):
                        break
                cells[seed, k] = cell
                row = {**cell['score'], 'model_directory': None}
                if valid_score(cell['score']):
                    destination = output / 'models' / f'K_{k}' / f'seed_{seed}'
                    promote_model_directory(cell['cache_dir'], destination, cache_root, output)
                    row['model_directory'] = str(destination.relative_to(output))
                log_model(row)
        summaries = analyze_candidate_stability(ks, cells, config, output, solver=linear_sum_assignment)
    save_json({'selected_K': ks, 'summaries': summaries, 'automatic_final_K': None,
               'manual_selection_required': True}, output / 'stability_results.json')
    print(f'指定 K={ks} 的模型、评分、主题词与 Stability 已保存到 {output}')
    unusable = [row['n_topics'] for row in summaries if row['successful_seeds'] == 0]
    if unusable:
        raise RuntimeError(f'K={unusable} 没有成功模型；错误记录已保存到 {output}，可用 html 模式查看。')
    return {'output_dir': str(output), 'summary': summaries}


def read_result_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def numeric_value(value):
    if value in (None, ''):
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def save_relevance_reference(output_dir, dictionary, bow):
    """记录过滤后原始 BOW 词频；relevance 的 p(w) 不用 TF-IDF 或词表排名估计。"""
    counts = Counter()
    for document in bow:
        for word_id, count in document:
            counts[dictionary[word_id]] += int(count)
    save_json({'schema_version': 1, 'word_counts': dict(counts),
               'reference': 'filtered original training BOW', 'total_tokens': sum(counts.values())},
              Path(output_dir) / 'relevance_reference.json')


def load_relevance_reference(result_dir):
    """新结果读取已保存词频；旧结果仅从摘要校验通过的原始 Excel 恢复词频。"""
    result_dir = Path(result_dir)
    reference_file = result_dir / 'relevance_reference.json'
    sources = {}
    try:
        if reference_file.exists():
            reference = json.loads(reference_file.read_text(encoding='utf-8'))
            counts = reference['word_counts']
            total = reference['total_tokens']
            if reference.get('schema_version') != 1 or reference.get('reference') != 'filtered original training BOW':
                raise ValueError('relevance 词频文件的版本或语料口径不正确。')
            sources[reference_file.name] = file_sha256(reference_file)
        else:
            # 旧 CSV 只有 Top-10，没有词频；不能把未记录的词频填成 0 或臆造 p(w)。
            snapshot_file = result_dir / 'experiment_config.json'
            snapshot = json.loads(snapshot_file.read_text(encoding='utf-8'))
            input_file = Path(snapshot['input_data'])
            if file_sha256(input_file) != snapshot['input_sha256']:
                raise ValueError('原始输入文件已变化，不能据此补算旧模型的词频。')
            from openpyxl import load_workbook
            with_input = load_workbook(input_file, read_only=True, data_only=True)
            try:
                rows = with_input.worksheets[0].iter_rows(values_only=True)
                headers = list(next(rows))
                column = headers.index(snapshot['config']['text_column'])
                documents, last_nonempty = [], 0
                for row in rows:
                    value = row[column] if column < len(row) else None
                    documents.append([w.strip() for w in value.split(';') if w.strip()]
                                     if isinstance(value, str) else [])
                    if any(value is not None and value != '' for value in row):
                        last_nonempty = len(documents)
                documents = documents[:last_nonempty]  # pandas.read_excel 同样忽略表末空白行
            finally:
                with_input.close()
            if len(documents) != snapshot['documents']:
                raise ValueError('原始文档数量与保存记录不一致。')
            frequencies = Counter(w for doc in documents for w in doc)
            document_frequencies = Counter(w for doc in documents for w in set(doc))
            settings = snapshot['effective_tfidf']
            upper = int(settings['no_above'] * len(documents))
            vocabulary = {w for w, n in document_frequencies.items() if settings['no_below'] <= n <= upper}
            if len(vocabulary) != snapshot['vocab_size'] or len(vocabulary) > 100000:
                raise ValueError('无法精确恢复原过滤词典，请重新训练生成 relevance 数据。')
            counts = {w: frequencies[w] for w in vocabulary}
            total = sum(counts.values())
            sources = {snapshot_file.name: file_sha256(snapshot_file),
                       str(input_file): snapshot['input_sha256']}
        if (not isinstance(counts, dict) or not counts or type(total) is not int or total <= 0
                or any(not isinstance(w, str) or not w or type(n) is not int or n <= 0 for w, n in counts.items())
                or sum(counts.values()) != total):
            raise ValueError('relevance 原始词频必须为正整数且总数一致。')
        return {'available': True, 'probabilities': {w: n / total for w, n in counts.items()},
                'reference': 'filtered original training BOW', 'sources': sources, 'error': ''}
    except Exception as error:
        return {'available': False, 'probabilities': {}, 'sources': sources,
                'error': f'{type(error).__name__}: {error}'}


def attach_relevance_data(model, result_dir, reference):
    """词频真实可用时才启用；新结果遍历全词表，旧结果明确限制在原 Top-10。"""
    fallback = {'available': False, 'scope': 'unavailable', 'error': reference['error']}
    if model['status'] != 'success' or not reference['available']:
        return fallback
    probabilities = reference['probabilities']
    if any(word not in probabilities for topic in model['topics'] for word in topic['words']):
        return {**fallback, 'error': '主题词与参考词频不一致，relevance 已禁用。'}
    data_file = Path(result_dir) / 'models' / f"K_{model['k']}" / f"seed_{model['seed']}" / 'relevance_topics.json'
    try:
        if not data_file.exists():
            return {'available': True, 'scope': 'original_top10', 'error': ''}
        data = json.loads(data_file.read_text(encoding='utf-8'))
        words, matrix = data['words'], np.asarray(data['topic_probabilities'], dtype=float)
        if (data.get('schema_version') != 1 or data['n_topics'] != model['k'] or data['random_seed'] != model['seed']
                or len(words) != len(set(words)) or set(words) != set(probabilities)
                or matrix.shape != (model['k'], len(words)) or not np.isfinite(matrix).all()
                or np.any(matrix < 0) or not np.allclose(matrix.sum(axis=1), 1, rtol=1e-5, atol=1e-7)):
            raise ValueError('全词表数据与模型或词频不一致。')
        indices = {word: i for i, word in enumerate(words)}
        for topic in model['topics']:
            actual = matrix[topic['id'], [indices[w] for w in topic['words']]]
            if not np.allclose(actual, topic['probabilities'], rtol=1e-6, atol=1e-10):
                raise ValueError('全词表概率与 Top-10 CSV 不一致。')
        return {'available': True, 'scope': 'full_vocabulary', 'words': words,
                'topic_probabilities': matrix.tolist(), 'source_file': str(data_file.relative_to(result_dir)),
                'source_sha256': file_sha256(data_file), 'error': ''}
    except Exception as error:
        return {'available': True, 'scope': 'original_top10',
                'error': f'全词表不可用，仅重排原Top-10：{type(error).__name__}: {error}'}


def prepare_saved_relevance(result_dir, topic_counts=None):
    """升级旧结果：只读取已有词典/模型，不训练、不推断、不改变原模型文件。"""
    result_dir = Path(result_dir).resolve()
    rows = [row for row in read_result_csv(result_dir / 'candidate_model_scores.csv')
            if row['status'] == 'success' and
            (topic_counts is None or int(row['n_topics']) in topic_counts)]
    report = {'status': 'ready', 'prepared_models': 0, 'errors': []}
    if not rows:
        return report
    try:
        pending = [row for row in rows if not (result_dir / 'models' / f"K_{row['n_topics']}" /
                   f"seed_{row['random_seed']}" / 'relevance_topics.json').exists()]
        reference_path = result_dir / 'relevance_reference.json'
        if reference_path.exists() and not pending:
            return report
        # 已有JSON时HTML不依赖Gensim；仅首次升级旧结果才尝试读取其保存的模型。
        import io
        from contextlib import redirect_stderr
        with redirect_stderr(io.StringIO()):
            from gensim.corpora import Dictionary
            from gensim.models import LdaModel as SavedLdaModel
        dictionary_path = result_dir / 'dictionary.gensim'
        dictionary = Dictionary.load(str(dictionary_path))
        words = [dictionary[i] for i in range(len(dictionary))]
        if not reference_path.exists():
            counts = {dictionary[i]: int(dictionary.cfs[i]) for i in range(len(dictionary))}
            if any(n <= 0 for n in counts.values()):
                raise ValueError('保存的词典缺少完整原始词频。')
            save_json({'schema_version': 1, 'word_counts': counts, 'total_tokens': sum(counts.values()),
                       'reference': 'filtered original training BOW',
                       'source_dictionary_sha256': file_sha256(dictionary_path)}, reference_path)
        for row in pending:
            try:
                directory = result_dir / 'models' / f"K_{row['n_topics']}" / f"seed_{row['random_seed']}"
                model = SavedLdaModel.load(str(directory / 'lda_model.gensim'))
                if model.num_topics != int(row['n_topics']) or model.id2word.token2id != dictionary.token2id:
                    raise ValueError('保存模型的主题数或词典与运行记录不一致。')
                save_json({'schema_version': 1, 'n_topics': int(row['n_topics']),
                           'random_seed': int(row['random_seed']), 'words': words,
                           'topic_probabilities': model.get_topics()}, directory / 'relevance_topics.json')
                report['prepared_models'] += 1
            except Exception as error:
                report['errors'].append(f"K={row['n_topics']}, seed={row['random_seed']}: {type(error).__name__}: {error}")
    except Exception as error:
        report['errors'].append(f'{type(error).__name__}: {error}')
    if report['errors']:
        report['status'] = 'partial_or_unavailable'
    return report


def build_html_payload(result_dir, topic_counts=None):
    """只读 CSV 与展示 JSON；不重新评分、不加载或推断模型、不消耗随机状态。"""
    result_dir = Path(result_dir).resolve()
    filenames = ['candidate_topics_top10.csv', 'topic_stability.csv', 'candidate_model_scores.csv',
                 'candidate_metrics_summary.csv', 'pairwise_stability.csv']
    tables = {name: read_result_csv(result_dir / name) for name in filenames}
    all_ks = sorted({int(row['n_topics']) for row in tables['candidate_model_scores.csv']})
    ks = all_ks if topic_counts is None else validate_topic_counts(topic_counts)
    if not ks or set(ks) - set(all_ks):
        raise ValueError(f'结果中没有指定的 K；可用 K={all_ks}')
    topics, stabilities = {}, {}
    for row in tables['topic_stability.csv']:
        key = tuple(int(row[name]) for name in ('n_topics', 'random_seed', 'topic_id'))
        if key in stabilities:
            raise ValueError(f'重复主题稳定性记录: {key}')
        stabilities[key] = {'mean': numeric_value(row['mean_matched_jaccard']),
                           'matches': int(row['matched_models'])}
    for row in tables['candidate_topics_top10.csv']:
        key = tuple(int(row[name]) for name in ('n_topics', 'random_seed', 'topic_id'))
        if key[0] in ks:
            topics.setdefault(key, []).append((int(row['rank']), row['word'], numeric_value(row['probability'])))
    models, seen = [], set()
    for row in tables['candidate_model_scores.csv']:
        k, seed = int(row['n_topics']), int(row['random_seed'])
        if k not in ks:
            continue
        if (k, seed) in seen:
            raise ValueError(f'重复模型记录: K={k}, seed={seed}')
        seen.add((k, seed))
        model = {'k': k, 'seed': seed, 'status': row['status'], 'error': row.get('error', ''),
                 'scores': {name: numeric_value(row.get(name)) for name in METRIC_NAMES}, 'topics': []}
        if row['status'] not in ('success', 'failed'):
            raise ValueError(f'未知模型状态: K={k}, seed={seed}')
        if row['status'] == 'success':
            if any(value is None for value in model['scores'].values()):
                raise ValueError(f'成功模型存在缺失评分: K={k}, seed={seed}')
            for t in range(k):
                key = k, seed, t
                entries = sorted(topics.get(key, []))
                if ([e[0] for e in entries] != list(range(1, 11)) or len({e[1] for e in entries}) != 10
                        or any(e[2] is None or e[2] < 0 for e in entries)):
                    raise ValueError(f'Top-10 数据缺失或无效: {key}')
                stability = stabilities.get(key, {'mean': None, 'matches': 0})
                model['topics'].append({'id': t, 'words': [e[1] for e in entries],
                                        'probabilities': [e[2] for e in entries],
                                        'stability': stability['mean'], 'matched_models': stability['matches']})
            # 地图由 pyLDAvis 基于完整主题词分布计算，不再使用 Top10 Jaccard 投影。
        models.append(model)
    summaries = []
    for row in tables['candidate_metrics_summary.csv']:
        if int(row['n_topics']) in ks:
            summaries.append({'k': int(row['n_topics']), 'successful_seeds': int(row['successful_seeds']),
                              'expected_seeds': int(row['expected_seeds']),
                              'stability_top_n': int(row.get('stability_top_n') or 10),
                              'complete': row['complete_10_seed'].lower() == 'true',
                              **{name: numeric_value(value) for name, value in row.items()
                                 if name.endswith(('_mean', '_std'))}})
    pairs = [{'k': int(row['n_topics']), 'a': int(row['seed_a']), 'b': int(row['seed_b']),
              'value': numeric_value(row['stability'])} for row in tables['pairwise_stability.csv']
             if int(row['n_topics']) in ks]
    # CSV 可以来自中断或手工整理的目录，必须核对一致性，不能把旧汇总当完整结果。
    for k in ks:
        selected = [m for m in models if m['k'] == k]
        successful = [m for m in selected if m['status'] == 'success']
        summary = [s for s in summaries if s['k'] == k]
        if len(summary) != 1 or len(selected) != 10 or summary[0]['expected_seeds'] != 10:
            raise ValueError(f'K={k} 需要唯一汇总和十个 seed 模型记录（失败也需记录）。')
        s = summary[0]
        expected = {tuple(sorted(pair)) for pair in combinations([m['seed'] for m in successful], 2)}
        actual = [(min(p['a'], p['b']), max(p['a'], p['b'])) for p in pairs if p['k'] == k]
        pair_values = [p['value'] for p in pairs if p['k'] == k]
        if (len(actual) != len(set(actual)) or set(actual) != expected
                or any(v is None or not 0 <= v <= 1 for v in pair_values)):
            raise ValueError(f'K={k} 的配对记录缺失、重复或无效。')
        if s['successful_seeds'] != len(successful) or s['complete'] != (len(successful) == 10):
            raise ValueError(f'K={k} 的汇总完整性与模型记录不一致。')
        for m in successful:
            for t in m['topics']:
                if t['matched_models'] != len(successful) - 1 or (
                        len(successful) > 1 and (t['stability'] is None or not 0 <= t['stability'] <= 1)):
                    raise ValueError(f"K={k}, seed={m['seed']}, topic={t['id']} 的匹配覆盖不一致。")
        for metric in (*METRIC_NAMES, 'stability'):
            values = pair_values if metric == 'stability' else [m['scores'][metric] for m in successful]
            mean, std = sample_stats(values) if metric != 'stability' or s['complete'] else (None, None)
            for suffix, expected_value in (('_mean', mean), ('_std', std)):
                observed = s.get(metric + suffix)
                if ((observed is None) != (expected_value is None) or
                        observed is not None and not np.isclose(observed, expected_value, rtol=1e-9, atol=1e-12)):
                    raise ValueError(f'K={k} 的 {metric + suffix} 与实际记录不一致。')
    return {'ks': ks, 'models': models, 'summaries': summaries, 'pairs': pairs,
            'sources': {name: file_sha256(result_dir / name) for name in filenames}}


HTML_TEMPLATE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LDA 十 seed 主题报告</title><style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f8;color:#172339;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}
header,main,footer{max-width:1320px;margin:auto;padding:22px}h1{font-size:27px;margin:0 0 6px}h2{font-size:19px;margin:0 0 12px}
.muted{color:#526179}.controls{display:flex;gap:20px;flex-wrap:wrap;margin:18px 0}select{font:inherit;padding:6px;min-width:110px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.card{background:white;border:1px solid #dfe5ee;border-radius:12px;padding:20px;min-width:0}
.full{grid-column:1/-1}svg{display:block;width:100%;height:auto}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;border-bottom:1px solid #e5e9ef;padding:9px}
th{color:#526179}button,a{cursor:pointer}button{font:inherit;border:0;background:#e5eefb;border-radius:5px;padding:3px 9px;color:#124785}
.scroll{overflow:auto}.note{background:#eaf0f8;border-radius:8px;padding:12px}.warn{color:#954600}#error{white-space:pre-wrap;color:#9d2828}
.tiles{display:flex;gap:14px;flex-wrap:wrap}.tile{background:#f3f6fb;padding:8px 14px;border-radius:7px}.tile strong{display:block;font-size:20px}
.relevance-control{margin-bottom:14px}.relevance-control input{width:min(100%,340px);vertical-align:middle;accent-color:#2765a6}.relevance-control output{font-weight:600;margin-left:8px}
.native-topic-view{display:none}.ldavis-frame{width:100%;height:900px;border:0;background:white}
@media(max-width:800px){.grid{grid-template-columns:1fr}header,main,footer{padding:14px}.card{padding:14px}}
</style></head><body><header><h1>LDA 十 seed 主题报告</h1><div class="muted">全量 TF-IDF 训练 · 原评分口径 · 离线交互浏览</div>
<div class="controls"><label>主题数量 K <select id="k"></select></label><label>随机种子 <select id="seed"></select></label><label>主题编号 <select id="topic"></select></label></div>
<div id="status" class="note"></div><a id="modelPage"></a> · <a href="document_topics.csv">下载本次导出的逐文档主主题及概率</a></header><main class="grid">
<section class="card full"><h2>当前模型的评分</h2><div id="scores" class="tiles"></div><div id="error"></div></section>
<section class="card full"><h2>pyLDAvis · 主题相似度地图与 Top-10 主题词</h2><div id="ldavisStatus" class="muted"></div><div class="scroll"><iframe id="ldavisFrame" class="ldavis-frame" title="pyLDAvis 主题相似度地图和Top-10主题词"></iframe></div><div class="muted">左侧使用完整主题词概率的 JS 距离投影；圆面积表示估计主题占比。右侧使用 pyLDAvis 原生 relevance 滑块，从完整词表选前10词。pyLDAvis 编号从1开始，对应 CSV 的 topic_id+1；投影仍可能重叠。</div></section>
<section class="card"><h2>各 seed 的 coherence</h2><svg id="seedScores" viewBox="0 0 560 350" role="img" aria-label="各seed的coherence条形图"></svg><div class="muted">点击条形切换 seed。缺失值不计为 0。</div></section>
<section class="card"><h2>Seed 配对 Stability</h2><svg id="heatmap" viewBox="0 0 560 370" role="img" aria-label="Seed配对稳定性矩阵"></svg><div id="pairInfo" aria-live="polite"></div><div class="muted">固定 K，最佳一对一匹配后的平均关键词 Jaccard；选词数量见上方模型状态，对角线不参与统计。45 组配对共享模型，标准差不是置信区间。</div></section>
<section class="card full"><h2>各 K 汇总：均值 ± 样本标准差</h2><div class="scroll"><table id="summary"></table></div><div class="muted">Perplexity 来自原训练 BOW，是 TF-IDF 训练模型的诊断值。不完整 K 的主 Stability 留空。此报告不自动选择最终 K。</div></section>
<section class="card full"><h2>文档归属与完整分布稳定性</h2><div class="scroll"><table id="documentStability"></table></div><div id="documentStabilityError" class="warn"></div><div class="muted">ARI/AMI比较同一批文档的主主题划分；分布稳定性=平均[1−JS距离(以2为底)]，按原关键词匹配对齐主题。主指标仅在十seed、45对完整时报告；配对标准差只描述波动。ARI/AMI可能为负。单一主题塌缩也可能得到高分，需结合主题质量判断。</div><a href="document_stability_summary.csv">按K汇总</a> · <a href="document_stability_pairs.csv">模型配对明细</a> · <a href="document_stability_per_document.csv">逐文档稳定性</a> · <a href="candidate_metrics_with_document_stability.csv">全部指标合并表</a></section>
<section class="card full"><h2>当前模型的全部主题</h2><div class="scroll"><table id="topics"></table></div></section>
</main><footer class="muted">CSV 和本报告下表的主题编号从0开始；pyLDAvis 的编号从1开始。地图和右侧词图均由 pyLDAvis 绘制。文档主题分布在原TF-IDF语料上推断，词频和文档长度取原BOW；训练、评分和Stability不随可视化变化。</footer>
<script id="report-data" type="application/json">__REPORT_DATA__</script><script>
'use strict';
const DATA=JSON.parse(document.getElementById('report-data').textContent),$=id=>document.getElementById(id);
const fmt=v=>v===null||v===undefined?'N/A':Number(v).toFixed(4),NS='http://www.w3.org/2000/svg';
const labels={coherence:'C_v',diversity:'Diversity',overlap:'Overlap',perplexity:'Perplexity',dispersion:'JS divergence',composite:'Composite',stability:'Stability'};
function el(tag,text,parent){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(parent)parent.appendChild(n);return n}
function svg(parent,tag,attrs,text){const n=document.createElementNS(NS,tag);Object.entries(attrs||{}).forEach(([k,v])=>n.setAttribute(k,v));if(text!==undefined)n.textContent=text;parent.appendChild(n);return n}
function option(select,value,label){const n=el('option',label,select);n.value=value}
function selectedModel(){return DATA.models.find(m=>m.k===Number($('k').value)&&m.seed===Number($('seed').value))}
function chooseSeed(seed){$('seed').value=seed;seedChanged()}
function chooseTopic(t){$('topic').value=t;renderLDAvis()}
function renderLDAvis(){const m=selectedModel(),frame=$('ldavisFrame');if(!m)return;const filename=`pyldavis_K_${m.k}_seed_${m.seed}.html`,error=DATA.pyldavis?.errors?.[`${m.k}/${m.seed}`];
if(m.status!=='success'||error){frame.removeAttribute('src');frame.hidden=true;$('ldavisStatus').textContent=error||'模型失败，无法生成 pyLDAvis。';return}
frame.hidden=false;frame.src=filename+'#topic='+(Number($('topic').value)+1)+'&lambda=1';$('ldavisStatus').textContent='K='+m.k+' · seed='+m.seed+'；图内编号 = CSV topic_id + 1。'}
function kChanged(){const old=$('seed').value;$('seed').replaceChildren();DATA.models.filter(m=>m.k===Number($('k').value)).forEach(m=>option($('seed'),m.seed,m.seed+(m.status==='success'?'':'（失败）')));if([...$('seed').options].some(o=>o.value===old))$('seed').value=old;seedChanged();renderSummary()}
function seedChanged(){const m=selectedModel();$('topic').replaceChildren();if(!m)return;m.topics.forEach(t=>option($('topic'),t.id,'Topic '+t.id));$('topic').disabled=!m.topics.length;
const s=DATA.summaries.find(r=>r.k===m.k);$('status').textContent=`K=${m.k}；seed=${m.seed}；模型状态：${m.status}。本 K 成功 ${s?s.successful_seeds:'?'} / ${s?s.expected_seeds:10} 个 seed；${s&&s.complete?'十 seed 完整':'结果不完整，主 Stability 不用于完整比较'}。Stability 选词：每主题前 ${s?.stability_top_n??10} 词。`;
$('scores').replaceChildren();Object.entries(labels).filter(([key])=>key!=='stability').forEach(([key,label])=>{const tile=el('div',undefined,$('scores'));tile.className='tile';el('span',label,tile);el('strong',fmt(m.scores[key]),tile)});$('error').textContent=m.error||'';
const page=$('modelPage');page.textContent=m.status==='success'?'打开当前模型的独立页面':'';page.href=m.status==='success'?`K_${m.k}_seed_${m.seed}.html`:'#';
renderLDAvis();renderSeeds();renderHeatmap();renderTopics()}
function renderSeeds(){const v=$('seedScores');v.replaceChildren();const ms=DATA.models.filter(m=>m.k===Number($('k').value)),values=ms.map(m=>m.scores.coherence??0),low=Math.min(0,...values),high=Math.max(0,...values),scale=370/Math.max(high-low,.001),zero=70-low*scale,step=290/Math.max(ms.length,1);
svg(v,'line',{x1:zero,x2:zero,y1:8,y2:315,stroke:'#8090a5'});svg(v,'text',{x:zero,y:335,'text-anchor':'middle','font-size':11},'0');
ms.forEach((m,i)=>{const y=15+i*step,g=svg(v,'g',{tabindex:0,role:'button','aria-label':'seed '+m.seed+' coherence '+fmt(m.scores.coherence)});g.style.cursor='pointer';g.onclick=()=>chooseSeed(m.seed);g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();chooseSeed(m.seed)}};svg(g,'rect',{x:0,y,width:550,height:step-1,fill:'transparent'});svg(g,'text',{x:6,y:y+17,'font-size':12},m.seed);if(m.scores.coherence!==null)svg(g,'rect',{x:zero+Math.min(0,m.scores.coherence)*scale,y,width:Math.abs(m.scores.coherence)*scale,height:Math.min(step-4,22),fill:m.seed===Number($('seed').value)?'#e68626':'#3977b8'});svg(g,'text',{x:460,y:y+17,'font-size':12},fmt(m.scores.coherence))})}
function renderHeatmap(){const v=$('heatmap');v.replaceChildren();$('pairInfo').textContent='';const k=Number($('k').value),seeds=DATA.models.filter(m=>m.k===k).map(m=>m.seed),step=Math.min(28,280/seeds.length),left=115,top=70;
seeds.forEach((a,i)=>{svg(v,'text',{x:left-12,y:top+(i+.65)*step,'text-anchor':'end','font-size':11},a);svg(v,'text',{x:left+(i+.6)*step,y:top-9,transform:`rotate(-50 ${left+(i+.6)*step} ${top-9})`,'font-size':11},a);
seeds.forEach((b,j)=>{const p=DATA.pairs.find(p=>p.k===k&&((p.a===a&&p.b===b)||(p.a===b&&p.b===a))),value=p?p.value:null,n=value===null?0:Math.max(0,Math.min(1,value)),description=a===b?'同一模型，不计入 Stability':a+' / '+b+': '+fmt(value);const r=svg(v,'rect',{x:left+j*step,y:top+i*step,width:step-1,height:step-1,tabindex:0,role:'button','aria-label':description,fill:a===b?'#e2e6ec':value===null?'#f4f5f7':`rgb(${Math.round(235-200*n)},${Math.round(242-140*n)},${Math.round(250-70*n)})`});svg(r,'title',{},description);r.onclick=()=>{$('pairInfo').textContent=description};r.onfocus=()=>{$('pairInfo').textContent=description};r.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();$('pairInfo').textContent=description}}})});svg(v,'text',{x:420,y:110,'font-size':12},'点击或聚焦看数值');svg(v,'text',{x:420,y:135,'font-size':12},'浅色低 / 深色高');svg(v,'text',{x:420,y:160,'font-size':12},'灰色：自身 / 缺失')}
function tableHeader(table,titles){table.replaceChildren();const tr=el('tr',undefined,el('thead',undefined,table));titles.forEach(t=>el('th',t,tr));return el('tbody',undefined,table)}
function renderSummary(){const body=tableHeader($('summary'),['K','成功 seed',...Object.values(labels)]);DATA.summaries.forEach(s=>{const tr=el('tr',undefined,body);el('td',s.k,tr);el('td',s.successful_seeds+'/'+s.expected_seeds,tr);Object.keys(labels).forEach(key=>el('td',fmt(s[key+'_mean'])+' ± '+fmt(s[key+'_std']),tr))});renderDocumentStability()}
function renderDocumentStability(){const info=DATA.document_stability||{},body=tableHeader($('documentStability'),['K','可用seed','有效文档','ARI ± SD','AMI ± SD','分布稳定性 ± SD','配对数(硬/软)','状态']);$('documentStabilityError').textContent=info.error||'';
(info.summaries||[]).filter(s=>DATA.ks.includes(s.n_topics)).forEach(s=>{const tr=el('tr',undefined,body);el('td',s.n_topics,tr);el('td',s.document_successful_seeds+'/'+s.document_expected_seeds,tr);el('td',s.document_valid_documents,tr);['document_ari','document_ami','document_distribution_stability'].forEach(m=>el('td',fmt(s[m+'_mean'])+' ± '+fmt(s[m+'_std']),tr));el('td',s.document_model_pairs+'/'+s.document_distribution_pairs,tr);el('td',s.document_error||(s.document_assignment_complete_10_seed&&s.document_distribution_complete_10_seed?'完整':'不完整，主指标留空'),tr)})}
function renderTopics(){const m=selectedModel(),body=tableHeader($('topics'),['Topic','主题稳定性（匹配覆盖）','原概率 Top-10（不随 λ 改变）']);m.topics.forEach(t=>{const tr=el('tr',undefined,body),cell=el('td',undefined,tr),b=el('button',t.id,cell);b.onclick=()=>chooseTopic(t.id);el('td',fmt(t.stability)+' ('+t.matched_models+'/9)',tr);el('td',t.words.join('；'),tr)})}
DATA.ks.forEach(k=>option($('k'),k,k));if(DATA.initial_k!==undefined)$('k').value=DATA.initial_k;$('k').onchange=kChanged;$('seed').onchange=seedChanged;$('topic').onchange=renderLDAvis;kChanged();if(DATA.initial_seed!==undefined)chooseSeed(DATA.initial_seed);
</script></body></html>'''


def write_html_page(path, payload):
    # 避免词语中的 </script> 等内容终止 JSON 元素；页面文本均通过 textContent 写入。
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    for source, target in (('&', r'\u0026'), ('<', r'\u003c'), ('>', r'\u003e')):
        data = data.replace(source, target)
    Path(path).write_text(HTML_TEMPLATE.replace('__REPORT_DATA__', data), encoding='utf-8')


def require_pyldavis():
    try:
        import pyLDAvis
        return pyLDAvis
    except ImportError as error:
        raise RuntimeError('pyLDAvis 不可用，请在运行本脚本的 Python 环境执行：python -m pip install "pyLDAvis>=3.4.1"') from error


def load_visualization_corpus(result_dir, dictionary):
    """新运行复用实际训练语料；旧运行只从摘要一致的原输入重建，绝不重训。"""
    result_dir = Path(result_dir)
    saved = result_dir / 'visualization_corpus.json'
    if saved.exists():
        data = json.loads(saved.read_text(encoding='utf-8'))
        return data['bow'], data['tfidf']
    import pandas as pd
    from gensim.models import TfidfModel
    snapshot = json.loads((result_dir / 'experiment_config.json').read_text(encoding='utf-8'))
    source = Path(snapshot['input_data'])
    if file_sha256(source) != snapshot['input_sha256']:
        raise ValueError('原输入文件已变化，不能用于旧模型的 pyLDAvis；请重新训练或恢复原输入。')
    values = pd.read_excel(source).fillna('')[snapshot['config']['text_column']].tolist()
    if len(values) != snapshot['documents']:
        raise ValueError('原输入文档数与保存记录不一致。')
    texts = [[w.strip() for w in value.split(';') if w.strip()] if isinstance(value, str) else [] for value in values]
    bow = [dictionary.doc2bow(doc) for doc in texts]
    fitted = TfidfModel.load(str(result_dir / 'tfidf_model.gensim'))
    tfidf = [list(doc) for doc in fitted[bow]]
    save_json({'bow': bow, 'tfidf': tfidf}, saved)
    return bow, tfidf


def make_pyldavis_input(model, dictionary, bow, tfidf):
    """仅为展示推断文档主题；finally 恢复随机状态，不改变模型或既有评分。"""
    if len(bow) != len(tfidf):
        raise ValueError('可视化 BOW 和 TF-IDF 的文档数量不一致。')
    indices = [i for i in range(len(bow)) if bow[i] and tfidf[i]]
    if not indices:
        raise ValueError('没有可用于 pyLDAvis 的非空文档。')
    random_state = model.random_state.get_state()
    try:
        gamma, _ = model.inference([tfidf[i] for i in indices], collect_sstats=False)
    finally:
        model.random_state.set_state(random_state)
    gamma = np.asarray(gamma, dtype=float)
    phi = np.asarray(model.get_topics(), dtype=float)
    if (gamma.shape != (len(indices), model.num_topics) or phi.shape != (model.num_topics, len(dictionary))
            or not np.isfinite(gamma).all() or not np.isfinite(phi).all()
            or np.any(gamma < 0) or np.any(phi < 0) or np.any(gamma.sum(axis=1) <= 0)
            or np.any(phi.sum(axis=1) <= 0)):
        raise ValueError('模型主题概率或文档主题概率无效。')
    frequency = np.zeros(len(dictionary), dtype=float)
    lengths = []
    for i in indices:
        length = 0
        for word_id, count in bow[i]:
            if not 0 <= word_id < len(dictionary) or not np.isfinite(count) or count <= 0:
                raise ValueError('BOW 词编号或计数无效。')
            frequency[word_id] += count
            length += count
        lengths.append(length)
    return {'schema_version': 2, 'n_topics': model.num_topics,
            'document_indices': indices, 'total_documents': len(bow),
            'topic_term_dists': (phi / phi.sum(axis=1, keepdims=True)).tolist(),
            'doc_topic_dists': (gamma / gamma.sum(axis=1, keepdims=True)).tolist(),
            'doc_lengths': lengths, 'vocab': [dictionary[i] for i in range(len(dictionary))],
            'term_frequency': frequency.tolist(), 'excluded_empty_documents': len(bow) - len(indices),
            'protocol': 'document-topic inference on original TF-IDF; lengths/counts from original BOW'}


DOCUMENT_TOPIC_COLUMNS = ['n_topics', 'random_seed', 'document_id', 'document_index', 'excel_row',
                          'status', 'dominant_topic_id', 'pyldavis_topic', 'dominant_topic_probability', 'topic_tie']


def write_document_topics(data, path, k, seed):
    """逐原始文档导出主主题；空文档保留空值，编号映射不受过滤影响。"""
    indices, total = data['document_indices'], data['total_documents']
    theta = np.asarray(data['doc_topic_dists'], dtype=float)
    if (type(total) is not int or total < 1 or any(type(i) is not int or not 0 <= i < total for i in indices)
            or indices != sorted(set(indices)) or theta.shape != (len(indices), k)
            or not np.isfinite(theta).all() or np.any(theta < 0) or np.any(theta > 1)
            or not np.allclose(theta.sum(axis=1), 1, rtol=1e-6, atol=1e-8)):
        raise ValueError('文档序号映射或文档主题概率无效。')
    rows = dict(zip(indices, theta))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=DOCUMENT_TOPIC_COLUMNS)
        writer.writeheader()
        for index in range(total):
            row = {'n_topics': k, 'random_seed': seed, 'document_id': index + 1,
                   'document_index': index, 'excel_row': index + 2, 'status': 'excluded_empty_document'}
            if index in rows:
                probabilities = rows[index]
                topic = int(np.argmax(probabilities))
                row.update(status='assigned', dominant_topic_id=topic, pyldavis_topic=topic + 1,
                           dominant_topic_probability=float(probabilities[topic]),
                           topic_tie=bool(np.count_nonzero(probabilities == probabilities[topic]) > 1))
            writer.writerow(row)
    return total


def restore_document_mapping(data, bow, tfidf):
    """旧缓存缺少行号时用原语料恢复，拒绝根据压缩矩阵行号猜测文档ID。"""
    if len(bow) != len(tfidf):
        raise ValueError('旧缓存对应的BOW/TF-IDF文档数量不一致。')
    indices = [i for i in range(len(bow)) if bow[i] and tfidf[i]]
    lengths = [sum(count for _, count in bow[i]) for i in indices]
    if len(indices) != len(data['doc_topic_dists']) or not np.array_equal(lengths, data['doc_lengths']):
        raise ValueError('旧文档主题缓存与原始语料的文档映射不一致。')
    data.update(schema_version=2, document_indices=indices, total_documents=len(bow))


def compare_document_topics(theta_a, theta_b, alignment=None, assignment_metrics=None):
    """ARI/AMI不依赖编号；软分布使用原关键词匹配对齐，不优化文档分数。"""
    from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
    from scipy.special import rel_entr
    a, b = np.asarray(theta_a, dtype=float), np.asarray(theta_b, dtype=float)
    if (a.ndim != 2 or a.shape != b.shape or not len(a) or not np.isfinite(a).all()
            or not np.isfinite(b).all() or np.any(a < 0) or np.any(b < 0)
            or not np.allclose(a.sum(axis=1), 1, atol=1e-8, rtol=1e-6)
            or not np.allclose(b.sum(axis=1), 1, atol=1e-8, rtol=1e-6)):
        raise ValueError('文档主题矩阵必须同形、非空、有限非负且逐行归一化。')
    labels_a, labels_b = np.argmax(a, axis=1), np.argmax(b, axis=1)
    result = dict(assignment_metrics) if assignment_metrics is not None else {'ari': float(adjusted_rand_score(labels_a, labels_b)),
              'ami': float(adjusted_mutual_info_score(labels_a, labels_b, average_method='arithmetic')),
              'active_topics_a': len(set(labels_a.tolist())), 'active_topics_b': len(set(labels_b.tolist()))}
    if alignment is None:
        return result, None, None
    k = a.shape[1]
    if (len(alignment) != k or sorted(x for x,y in alignment) != list(range(k))
            or sorted(y for x,y in alignment) != list(range(k))):
        raise ValueError('文档分布的主题对齐必须为完整一对一匹配。')
    aligned = np.empty_like(b)
    b_to_a = np.empty(k, dtype=int)
    for topic_a, topic_b in alignment:
        aligned[:, topic_a] = b[:, topic_b]
        b_to_a[topic_b] = topic_a
    midpoint = (a + aligned) / 2
    divergence = .5 * np.sum(rel_entr(a, midpoint) + rel_entr(aligned, midpoint), axis=1) / np.log(2)
    similarity = 1 - np.sqrt(np.clip(divergence, 0, 1))  # 以2为底的JS距离，非JS散度
    agreement = (labels_a == b_to_a[labels_b]).astype(float)
    result['distribution_stability'] = float(np.mean(similarity))
    result['aligned_main_topic_agreement'] = float(np.mean(agreement))
    return result, similarity, agreement


def analyze_document_stability(result_dir, payload, document_models, output):
    """固定K比较十seed的45组文档结果，独立于现有关键词Stability。"""
    result_dir, output = Path(result_dir), Path(output)
    matches = {}
    match_file = result_dir / 'topic_matches.csv'
    if match_file.exists():
        for row in read_result_csv(match_file):
            key = int(row['n_topics']), int(row['seed_a']), int(row['seed_b'])
            matches.setdefault(key, []).append((int(row['topic_a']), int(row['topic_b'])))
    summaries, pair_rows = [], []
    doc_columns = ['n_topics', 'document_id', 'document_index', 'excel_row', 'status',
                   'successful_seeds', 'model_pairs', 'distribution_pairs', 'complete_10_seed',
                   'distribution_stability_mean', 'distribution_stability_std',
                   'aligned_main_topic_agreement', 'partial_distribution_stability_mean',
                   'partial_aligned_main_topic_agreement']
    with (output / 'document_stability_per_document.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=doc_columns)
        writer.writeheader()
        for k in payload['ks']:
            models = {s: data for (kk,s),data in document_models.items() if kk == k}
            seeds = sorted(models)
            expected_seeds = {entry['seed'] for entry in payload.get('models', []) if entry['k'] == k}
            if not expected_seeds:
                expected_seeds = set(STABILITY_CONFIG['seeds'])
            summary = {'n_topics': k, 'document_successful_seeds': len(seeds), 'document_expected_seeds': 10,
                       'document_available_seeds': seeds, 'document_missing_seeds': sorted(expected_seeds - set(seeds)),
                       'document_valid_documents': 0, 'document_excluded_documents': None,
                       'document_model_pairs': 0, 'document_distribution_pairs': 0,
                       'document_assignment_complete_10_seed': False,
                       'document_distribution_complete_10_seed': False, 'document_error': ''}
            values = {'document_ari': [], 'document_ami': [], 'document_distribution_stability': []}
            soft, agree = [], []
            indices, total = [], 0
            try:
                if seeds:
                    reference = models[seeds[0]]
                    indices, total = reference['indices'], reference['total']
                    if any(d['indices'] != indices or d['total'] != total for d in models.values()):
                        raise ValueError('不同seed的原文档ID或有效文档集合不一致，不能比较。')
                    summary['document_valid_documents'] = len(indices)
                    summary['document_excluded_documents'] = total - len(indices)
                for seed_a, seed_b in combinations(seeds, 2):
                    a, b = models[seed_a]['theta'], models[seed_b]['theta']
                    metrics, _, _ = compare_document_topics(a, b)
                    row = {'n_topics': k, 'seed_a': seed_a, 'seed_b': seed_b,
                           'documents': len(indices), **metrics, 'error': ''}
                    values['document_ari'].append(metrics['ari'])
                    values['document_ami'].append(metrics['ami'])
                    try:
                        alignment = matches.get((k, seed_a, seed_b))
                        if alignment is None and (k, seed_b, seed_a) in matches:
                            alignment = [(y,x) for x,y in matches[k, seed_b, seed_a]]
                        if alignment is None:
                            raise ValueError('缺少原关键词一对一匹配；ARI/AMI仍有效，软分布指标不可用。')
                        metrics, similarity, agreement = compare_document_topics(a, b, alignment, metrics)
                        row.update(metrics)
                        values['document_distribution_stability'].append(metrics['distribution_stability'])
                        soft.append(similarity)
                        agree.append(agreement)
                    except Exception as error:
                        row['error'] = f'{type(error).__name__}: {error}'
                    pair_rows.append(row)
            except Exception as error:
                summary['document_error'] = f'{type(error).__name__}: {error}'
            hard_complete = (len(seeds) == 10 and set(seeds) == expected_seeds
                             and len(values['document_ari']) == 45 and not summary['document_error'])
            soft_complete = hard_complete and len(soft) == 45
            summary.update(document_model_pairs=len(values['document_ari']), document_distribution_pairs=len(soft),
                           document_assignment_complete_10_seed=bool(hard_complete),
                           document_distribution_complete_10_seed=bool(soft_complete))
            for metric, scores in values.items():
                complete = soft_complete if metric == 'document_distribution_stability' else hard_complete
                mean, std = sample_stats(scores)
                summary[metric + '_mean'] = mean if complete else None
                summary[metric + '_std'] = std if complete else None
                summary['partial_' + metric + '_mean'] = mean if not complete else None
                summary['partial_' + metric + '_std'] = std if not complete else None
            if len(soft) < len(values['document_ari']) and not summary['document_error']:
                summary['document_error'] = '部分主题匹配缺失或无效；请查看document_stability_pairs.csv。'
            summaries.append(summary)
            # 模型文档集合不一致时不生成猜测的逐文档结果。
            if seeds and all(d['indices'] == indices and d['total'] == total for d in models.values()):
                positions = {doc: position for position,doc in enumerate(indices)}
                soft_array, agree_array = np.asarray(soft), np.asarray(agree)
                for index in range(total):
                    row = {'n_topics': k, 'document_id': index+1, 'document_index': index, 'excel_row': index+2,
                           'status': 'excluded_empty_document', 'successful_seeds': len(seeds),
                           'model_pairs': len(values['document_ari']), 'distribution_pairs': len(soft),
                           'complete_10_seed': bool(soft_complete)}
                    if index in positions:
                        row['status'] = 'compared' if soft else 'no_aligned_pairs'
                        if soft:
                            position = positions[index]
                            mean, std = sample_stats(soft_array[:,position])
                            agreement = float(np.mean(agree_array[:,position]))
                            row.update(distribution_stability_mean=mean if soft_complete else None,
                                       distribution_stability_std=std if soft_complete else None,
                                       aligned_main_topic_agreement=agreement if soft_complete else None,
                                       partial_distribution_stability_mean=mean if not soft_complete else None,
                                       partial_aligned_main_topic_agreement=agreement if not soft_complete else None)
                    writer.writerow(row)
    write_csv(output / 'document_stability_summary.csv', summaries)
    write_csv(output / 'document_stability_pairs.csv', pair_rows,
              ['n_topics','seed_a','seed_b','documents','ari','ami','active_topics_a','active_topics_b',
               'distribution_stability','aligned_main_topic_agreement','error'])
    originals = {int(row['n_topics']): row for row in read_result_csv(result_dir / 'candidate_metrics_summary.csv')}
    write_csv(output / 'candidate_metrics_with_document_stability.csv',
              [{**originals.get(row['n_topics'], {}), **row} for row in summaries])
    result = {'summaries': summaries, 'assignment_metrics': ['ARI', 'AMI (arithmetic)'],
              'distribution_metric': 'mean_document(1-sqrt(JS_divergence_base2)) after original keyword Hungarian alignment',
              'alignment_source': str(match_file), 'alignment_sha256': file_sha256(match_file) if match_file.exists() else None,
              'document_note': 'same original document IDs; empty documents excluded; per-document ARI is not defined',
              'sd_note': '45 pairs share models; descriptive sample SD only, not an independent-sample CI',
              'degeneracy_note': 'ARI/AMI may equal1 for identical collapsed partitions; inspect active_topics and keyword quality'}
    save_json(result, output / 'document_stability_results.json')
    return result


def export_pyldavis_pages(result_dir, payload, output, library):
    """真正调用pyLDAvis；本地打包静态资源，缺失模型明确记录。"""
    import shutil
    from pyLDAvis import urls
    result_dir, output = Path(result_dir), Path(output)
    assets = output / 'assets'
    assets.mkdir()
    for source, name in ((urls.D3_LOCAL, 'd3.js'), (urls.LDAVIS_LOCAL, 'ldavis.js'),
                         (urls.LDAVIS_CSS_LOCAL, 'ldavis.css')):
        shutil.copyfile(source, assets / name)
    errors, pages, document_files, document_models = {}, [], [], {}
    dictionary = bow = tfidf = None
    for entry in payload['models']:
        if entry['status'] != 'success':
            continue
        k, seed = entry['k'], entry['seed']
        try:
            directory = result_dir / 'models' / f'K_{k}' / f'seed_{seed}'
            cache = directory / 'pyldavis_input.json'
            model_path = directory / 'lda_model.gensim'
            if cache.exists():
                data = json.loads(cache.read_text(encoding='utf-8'))
                if data.get('model_sha256') != file_sha256(model_path):
                    raise ValueError('pyLDAvis缓存与模型摘要不一致。')
            else:
                from gensim.corpora import Dictionary
                from gensim.models import LdaModel as SavedLdaModel
                if dictionary is None:
                    dictionary = Dictionary.load(str(result_dir / 'dictionary.gensim'))
                    bow, tfidf = load_visualization_corpus(result_dir, dictionary)
                model = SavedLdaModel.load(str(model_path))
                if model.num_topics != k or model.id2word.token2id != dictionary.token2id:
                    raise ValueError('模型主题数或词典不匹配。')
                data = make_pyldavis_input(model, dictionary, bow, tfidf)
                data.update(random_seed=seed, model_sha256=file_sha256(model_path))
                save_json(data, cache)
            if data.get('schema_version') not in (1, 2) or data['n_topics'] != k or data['random_seed'] != seed:
                raise ValueError('pyLDAvis缓存的K/seed不一致。')
            if data.get('schema_version') == 1:
                if bow is None:
                    if dictionary is None and not (result_dir / 'visualization_corpus.json').exists():
                        from gensim.corpora import Dictionary
                        dictionary = Dictionary.load(str(result_dir / 'dictionary.gensim'))
                    bow, tfidf = load_visualization_corpus(result_dir, dictionary)
                restore_document_mapping(data, bow, tfidf)
                save_json(data, cache)
            document_path = directory / 'document_topics.csv'
            write_document_topics(data, document_path, k, seed)
            document_files.append(document_path)
            document_models[k, seed] = {'indices': data['document_indices'], 'total': data['total_documents'],
                                        'theta': np.asarray(data['doc_topic_dists'], dtype=float)}
            prepared = library.prepare(
                topic_term_dists=data['topic_term_dists'], doc_topic_dists=data['doc_topic_dists'],
                doc_lengths=data['doc_lengths'], vocab=data['vocab'], term_frequency=data['term_frequency'],
                R=10, lambda_step=.01, mds='pcoa', n_jobs=1, sort_topics=False, start_index=1)
            filename = f'pyldavis_K_{k}_seed_{seed}.html'
            fragment = library.prepared_data_to_html(prepared, d3_url='assets/d3.js',
                ldavis_url='assets/ldavis.js', ldavis_css_url='assets/ldavis.css',
                template_type='simple', visid=f'ldavis_k{k}_s{seed}')
            # pyLDAvis 的 JSON 内嵌脚本也需防止词语中的 </script> 结束脚本。
            if hasattr(prepared, 'to_json'):
                raw = prepared.to_json()
                safe = raw.replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e')
                fragment = fragment.replace(raw, safe)
            html = '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>pyLDAvis</title></head><body>' + fragment + '</body></html>'
            (output / filename).write_text(html, encoding='utf-8')
            pages.append(filename)
        except Exception as error:
            errors[f'{k}/{seed}'] = f'{type(error).__name__}: {error}'
    with (output / 'document_topics.csv').open('w', encoding='utf-8-sig', newline='') as combined:
        writer = csv.DictWriter(combined, fieldnames=DOCUMENT_TOPIC_COLUMNS)
        writer.writeheader()
        for path in document_files:
            with path.open(encoding='utf-8-sig', newline='') as source:
                writer.writerows(csv.DictReader(source))
    try:
        document_stability = analyze_document_stability(result_dir, payload, document_models, output)
    except Exception as error:
        document_stability = {'summaries': [], 'error': f'{type(error).__name__}: {error}'}
        save_json(document_stability, output / 'document_stability_error.json')
    result = {'pages': pages, 'errors': errors, 'R': 10, 'mds': 'pcoa', 'sort_topics': False,
              'document_stability': document_stability,
              'document_topics_summary': 'document_topics.csv',
              'document_topic_models': [str(path.relative_to(result_dir)) for path in document_files],
              'document_numbering': 'document_id 1-based; document_index 0-based; excel_row=document_index+2',
              'topic_numbering': 'pyLDAvis number = CSV topic_id + 1', 'version': library.__version__}
    save_json(result, output / 'pyldavis_manifest.json')
    if not pages:
        raise RuntimeError(f'没有成功生成 pyLDAvis 页面；请检查 {output / "pyldavis_manifest.json"}')
    return result


def export_html_report(result_dir, topic_counts=None):
    library = require_pyldavis()
    if topic_counts is not None:
        topic_counts = validate_topic_counts(topic_counts)
    payload = build_html_payload(result_dir, topic_counts)
    output = Path(result_dir).resolve() / ('html_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    output.mkdir(parents=True, exist_ok=False)
    payload['pyldavis'] = export_pyldavis_pages(result_dir, payload, output, library)
    payload['document_stability'] = payload['pyldavis']['document_stability']
    write_html_page(output / 'index.html', payload)
    pages = []
    for model in payload['models']:
        if model['status'] == 'success':
            filename = f"K_{model['k']}_seed_{model['seed']}.html"
            subset = {**payload, 'ks': [model['k']], 'initial_k': model['k'], 'initial_seed': model['seed'],
                      'models': [m for m in payload['models'] if m['k'] == model['k']],
                      'summaries': [s for s in payload['summaries'] if s['k'] == model['k']]}
            write_html_page(output / filename, subset)
            pages.append(filename)
    save_json({'source_results': str(Path(result_dir).resolve()), 'source_csv_sha256': payload['sources'],
               'selected_K': payload['ks'], 'index': 'index.html', 'model_pages': pages,
               'visualization': 'pyLDAvis full topic-term JS/PCoA and relevance Top10; local assets; TF-IDF document inference with RNG restored',
               'pyldavis': payload['pyldavis'],
               'export_source_sha256': file_sha256(__file__)}, output / 'html_manifest.json')
    print(f"交互 HTML: {output / 'index.html'}（另有 {len(pages)} 个模型页面）")
    return str(output / 'index.html')


def main():
    import argparse
    parser = argparse.ArgumentParser(description='指定 K 的十 seed 训练、Stability 与离线 HTML 可视化')
    parser.add_argument('--mode', choices=['selected', 'screen', 'html'], default='selected',
                        help='selected: 指定K训练；screen: 原完整候选筛选；html: 仅导出现有结果')
    parser.add_argument('--topics', nargs='+', type=int,
                        help=f"一个或多个 K；训练默认{HTML_CONFIG['topic_counts']}，HTML模式默认全部已有K")
    parser.add_argument('--results', type=Path, help='html 模式的已有结果目录')
    parser.add_argument('--output-dir', type=Path, help='训练结果根目录，每次创建独立run目录')
    args = parser.parse_args()
    # 用户显式传入的相对路径以启动目录为基准；默认输出仍放在脚本目录下。
    if args.results is not None:
        args.results = args.results.resolve()
    if args.output_dir is not None:
        args.output_dir = args.output_dir.resolve()
    os.chdir(Path(__file__).resolve().parent)
    if args.mode == 'html':
        if args.results is None or args.output_dir is not None:
            parser.error('html 模式需要 --results；不使用 --output-dir。')
        export_html_report(args.results, args.topics)
        return
    if args.results is not None or (args.mode == 'screen' and args.topics is not None):
        parser.error('--results 仅用于 html 模式；--topics 不用于 screen 模式。')
    require_pyldavis()  # 缺依赖时在昂贵训练前报错。
    result = (run_selected_topics(args.topics, args.output_dir) if args.mode == 'selected'
              else run_candidate_stability(args.output_dir or HTML_CONFIG['output_dir']))
    try:
        export_html_report(result['output_dir'])
    except Exception as error:
        # HTML 错误不修改模型成功状态；保存失败原因，之后可用 html 模式重试。
        save_json({'status': 'failed', 'error': f'{type(error).__name__}: {error}'},
                  Path(result['output_dir']) / 'html_export_error.json')
        print(f"训练和 Stability 结果已保留，HTML 导出失败: {type(error).__name__}: {error}")
        raise


if __name__ == '__main__':
    main()
