# -*- coding: utf-8 -*-
"""候选 K 与十 seed 主题稳定性，独立新文件，原 main_op_all.py 不变。

全量 TF-IDF 训练；每 seed 取原 composite 前3 K 与原 C_v 拐点 K 的并集。
自定义追加 K 与自动候选合并，一并保存模型并完成关键词及文档稳定性评估。
五 seed 平均 C_v 寻优 no_below/no_above，与后续候选 K 共享本次运行的训练缓存。
完全相同的词编号、语料和参数只拟合一次，名义阈值网格及原筛选规则保持不变。
每候选 K 完成十 seed，导出完整主题词表，以 LDA 概率 Top20 计算 Jaccard/Hungarian/Stability。
候选模型另行输出文档主主题、ARI/AMI与对齐后的完整分布稳定性，合并供人工初筛。
perplexity 是原训练 BOW 上的诊断值；diversity/Stability 不额外加入 composite。
新脚本只提供人工选择依据，不自动决定最终 K。
"""
import csv
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from itertools import combinations
from math import comb
from numbers import Real
from pathlib import Path

import numpy as np

STABILITY_CONFIG = {'min_topics': 2,
 'max_topics': 30,
 'seeds': [10, 42, 123, 256, 512, 1024, 1314, 2024, 2025, 2026],
 'text_column': 'kw_v2_new',
 'top_composite_count': 3,
 'additional_candidate_k': [4,5,6,16,17,18,19,20],  # 手动追加候选；[] 仅使用自动候选
 'metric_top_n': 20,       # diversity/overlap 保留原 Top-10 口径
 'stability_top_n': 20,    # TF-IDF 训练的 LDA 每主题按词概率取前20
 'coherence_top_n': 20,
 'coherence_window_size': 110,
 'coherence_processes': 5,
 'reuse_coherence_statistics': True,  # 同一文本/词典/窗口只统计一次词频和共现
 'tfidf_optimize': False,  # 完整流程：True 搜索最高平均 C_v 阈值；False 使用 fallback 阈值
 'retry_failed_screening': 1,
 'retry_failed_candidates': 1,
 'make_plots': True,
 'output_dir': './lda_results_candidate_stability/'}

COMMON_PARAMS = {'passes': 10, 'chunksize': 2000, 'alpha': 'auto', 'eta': 'auto', 'iterations': 1000}

COMPOSITE_WEIGHTS = {'coherence': 0.7, 'dispersion': 0.15, 'overlap': 0.15}

# method/adaptive/grid_* 仅用于直接调用兼容 helper，不控制完整流程的 C_v 搜索。
TFIDF_DISPERSION_PARAMS = {'method': 'fixed',
 'no_below': 3,
 'no_above': 0.6,
 'fallback_no_below': 3,
 'fallback_no_above': 0.6,
 'no_below_type': 'document',
 'no_below_rate': 0.004,
 'grid_proportions': [0.01, 0.06, 0.11, 0.16, 0.21, 0.26, 0.31, 0.36, 0.41, 0.46],
 'grid_no_above_values': [0.5, 0.6, 0.7, 0.8, 0.9],
 'grid_min_vocab_size': 20}

INPUT_DATA_PATH = 'D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/wos_origin_20260303_kwfromab_v2_clean_update20261021_kw_v2_two_stage.xlsx'

ORIGINAL_SOURCE_SHA256 = '888e75e3b168e012f69cf3cc2831e7743024a6ca4d474590db7c0e50e3a27e91'

THRESHOLD_SEARCH_CONFIG = {
    'seeds': [10, 42, 123, 256, 512],
    'min_topics': 5,
    'max_topics': 30,
    'no_below_values': [3, 4, 5, 6, 7, 8, 9, 10],
    'no_above_values': [0.6, 0.65, 0.7, 0.75, 0.8],
#   算完发现3和0.6coherence score最优
#    'no_below_values': [3],
#    'no_above_values': [0.6],
    'output_dir': './lda_results_threshold_search/',
}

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
    
    使用自然对数，JS散度范围为0到ln(2)，不是以2为底的JS距离。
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
    
    # 自然对数JS散度越大，主题分布差异越大。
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


def load_keyword_texts(input_path, column):
    """训练和阈值搜索共享同一关键词读取、切分与文档数检查。"""
    import pandas as pd
    raw = pd.read_excel(input_path).fillna('')
    if column not in raw.columns:
        raise ValueError(f'输入缺少关键词列 {column}')
    texts = [[word.strip() for word in value.split(';') if word.strip()]
             if isinstance(value, str) else [] for value in raw[column].tolist()]
    if len(texts) < 10:
        raise ValueError('文档不足10条。')
    return texts


def validate_tfidf_thresholds(below, above):
    if (not isinstance(below, (int, np.integer)) or isinstance(below, bool) or below < 1
            or not isinstance(above, Real) or isinstance(above, bool) or not 0 < above <= 1):
        raise ValueError('TF-IDF 阈值必须满足整数 no_below >= 1、0 < no_above <= 1。')


def build_tfidf_corpus(texts, dictionary):
    """保留原文档顺序及空文档，返回生成训练语料的同一个 TF-IDF 模型。"""
    from gensim import models
    bow = [dictionary.doc2bow(text) for text in texts]
    tfidf_model = models.TfidfModel(bow)
    return bow, tfidf_model[bow], tfidf_model


def train_tfidf_with_dispersion_optimization(df, col, period_name, optimize=True,
                                            no_below=None, no_above=None, return_model=False):
    """显式阈值优先于所选 TF-IDF 模式及关闭优化时的回退阈值。"""
    texts = df[col].tolist()
    dictionary = corpora.Dictionary(texts)
    if no_below is not None and no_above is not None:
        below, above = no_below, no_above
    elif optimize:
        below, above = optimize_tfidf_for_dispersion(texts)
    else:
        below = TFIDF_DISPERSION_PARAMS['fallback_no_below']
        above = TFIDF_DISPERSION_PARAMS['fallback_no_above']
    below = below if no_below is None else no_below
    above = above if no_above is None else no_above
    validate_tfidf_thresholds(below, above)
    dictionary.filter_extremes(no_below=below, no_above=above)
    if not len(dictionary):
        raise ValueError('TF-IDF 过滤后词典为空，请调整阈值或检查关键词。')
    print(f'{period_name} TF-IDF: no_below={below}, no_above={above}, 词汇数={len(dictionary)}')
    corpus, corpus_tfidf, tfidf_model = build_tfidf_corpus(texts, dictionary)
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
                 'log_perplexity', 'error', 'training_reused', 'training_signature', 'training_source']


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


def additional_candidate_k(config):
    """校验追加 K，限制在初筛范围内，返回去重且排序的列表；兼容旧运行配置。"""
    values = config.get('additional_candidate_k', [])
    if not isinstance(values, (list, tuple)) or any(
            type(k) is not int or not config['min_topics'] <= k <= config['max_topics'] for k in values):
        raise ValueError('additional_candidate_k 必须是初筛 min_topics..max_topics 范围内的整数列表。')
    return sorted(set(values))


def validate_seeds(seeds, count):
    if (not isinstance(seeds, (list, tuple)) or len(seeds) != count
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(set(seeds)) != count):
        raise ValueError(f'需要 {count} 个互不相同的合法整数 seed。')


def lda_training_params():
    """筛选和寻优使用相同 LDA 参数，并拒绝与实验控制项重复的 kwargs。"""
    reserved = {'corpus', 'id2word', 'num_topics', 'random_state'} & set(COMMON_PARAMS)
    if reserved:
        raise ValueError(f'训练参数与固定实验控制项冲突: {sorted(reserved)}')
    for key in ('passes', 'chunksize', 'iterations'):
        if key in COMMON_PARAMS and (type(COMMON_PARAMS[key]) is not int or COMMON_PARAMS[key] < 1):
            raise ValueError(f'{key} 必须为正整数。')
    return {'per_word_topics': True, **COMMON_PARAMS}


def training_digest(value):
    """完整内容签名：保留文档/词编号/浮点权重顺序，不按词典大小猜测等价。"""
    def encode(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.dtype) or (isinstance(item, type) and issubclass(item, np.generic)):
            return {'numpy_dtype': np.dtype(item).str}
        raise TypeError(f'训练签名不支持 {type(item).__name__}')
    digest = hashlib.sha256()
    encoder = json.JSONEncoder(sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                               allow_nan=False, default=encode)
    for chunk in encoder.iterencode(value):
        digest.update(chunk.encode('utf-8'))
    return digest.hexdigest()


class TrainingReuseCache:
    """仅本次运行使用；模型完整保存到私有临时目录，不读取历史模型。"""

    def __init__(self, root):
        self.root = Path(root)
        self.contexts = {}
        self.stats = Counter()
        self.errors = []
        self.report_path = None

    def prepare(self, texts, dictionary):
        params = lda_training_params()
        scoring = {key: STABILITY_CONFIG[key] for key in
                   ('coherence_top_n', 'coherence_window_size', 'coherence_processes',
                    'reuse_coherence_statistics', 'metric_top_n', 'stability_top_n')}
        # 同词编号、原文本与构造器参数时，直接使用同一份实际 TF-IDF 语料。
        source_key = training_digest({'texts': texts, 'token2id': dictionary.token2id,
                                      'params': params, 'scoring': scoring,
                                      'composite_weights': COMPOSITE_WEIGHTS})
        if source_key in self.contexts:
            self.stats['corpus_reuses'] += 1
            return self.contexts[source_key]
        bow, transformed, tfidf_model = build_tfidf_corpus(texts, dictionary)
        tfidf = [list(doc) for doc in transformed]
        signature = training_digest({'source': source_key, 'bow': bow, 'tfidf': tfidf})
        coherence_model, error = None, ''
        try:
            coherence_model = prepare_coherence_statistics(texts, dictionary)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        context = {'signature': signature, 'dictionary': dictionary, 'bow': bow, 'tfidf': tfidf,
                   'tfidf_model': tfidf_model, 'texts': texts, 'params': params,
                   'coherence_model': coherence_model, 'coherence_cache_error': error,
                   'models': {}}
        self.contexts[source_key] = context
        self.stats['effective_corpora'] += 1
        return context

    def fit(self, context, seed, k, model_type, *, need_model, phase, source):
        key = (seed, k)
        signature = training_digest({'context': context['signature'], 'seed': seed, 'K': k})
        entry = context['models'].get(key)
        if entry is not None and (not need_model or entry['model_path'] is not None):
            try:
                model = model_type.load(entry['model_path']) if need_model else None
                self.stats[phase + '_reuses'] += 1
                return model, entry, True
            except Exception as exc:
                # 缓存加载失败只影响提速，移除后回到原参数拟合，避免重复加载坏缓存。
                self.errors.append({'signature': signature, 'operation': 'load',
                                    'error': f'{type(exc).__name__}: {exc}'})
                context['models'].pop(key, None)
        self.stats['lda_fits'] += 1
        self.stats[phase + '_fits'] += 1
        model = model_type(corpus=context['tfidf'], id2word=context['dictionary'],
                          num_topics=k, random_state=seed, **context['params'])
        coherence = calculate_coherence(model, context['texts'], context['dictionary'],
                                        context['coherence_model'])
        model_path = None
        if phase == 'threshold':
            directory = self.root / context['signature'] / f'seed_{seed}' / f'K_{k}'
            path = directory / 'lda_model.gensim'
            try:
                directory.mkdir(parents=True, exist_ok=True)
                # 在后续 log_perplexity 可能推进模型 RNG 前保存，保持原训练后状态。
                model.save(str(path))
                model_path = str(path)
            except Exception as exc:
                # 保存失败不改变阈值评分；后续需要模型时重新拟合。
                self.errors.append({'signature': signature, 'operation': 'save',
                                    'error': f'{type(exc).__name__}: {exc}'})
        entry = {'coherence': coherence, 'model_path': model_path,
                 'signature': signature, 'source': source}
        context['models'][key] = entry
        return model, entry, False

    def discard(self, context, seed, k):
        entry = context['models'].pop((seed, k), None)
        if entry is not None and entry['model_path'] is not None:
            directory, root = Path(entry['model_path']).parent.resolve(), self.root.resolve()
            if directory == root or not directory.is_relative_to(root):
                raise ValueError('缓存清理路径超出本次私有缓存。')
            try:
                if directory.exists():
                    shutil.rmtree(directory)
                self.stats['released_raw_models'] += 1
            except OSError as exc:
                self.errors.append({'signature': entry['signature'], 'operation': 'remove',
                                    'error': f'{type(exc).__name__}: {exc}'})

    def retain(self, winner):
        """排名结束后不再需要输家语料和模型，进入候选阶段前立即释放。"""
        for context in self.contexts.values():
            if context is not winner:
                for seed, k in list(context['models']):
                    self.discard(context, seed, k)
                self.stats['released_corpora'] += 1
        self.contexts = {key: value for key, value in self.contexts.items() if value is winner}

    def report(self):
        return {'scope': 'current_run_only', 'counts': dict(self.stats), 'cache_errors': self.errors}

    def write_report(self):
        if self.report_path is not None:
            try:
                save_json(self.report(), self.report_path)
            except OSError as exc:
                print(f'训练复用日志写入失败: {exc}')


def validate_stability_config(config):
    validate_seeds(config['seeds'], 10)
    if (type(config['min_topics']) is not int or type(config['max_topics']) is not int
            or not 2 <= config['min_topics'] <= config['max_topics']):
        raise ValueError('主题数必须满足整数 2 <= min_topics <= max_topics。')
    additional_candidate_k(config)
    fixed_counts = {'metric_top_n': 20, 'stability_top_n': 20, 'top_composite_count': 3}
    if any(type(config[key]) is not int or config[key] != value for key, value in fixed_counts.items()):
        raise ValueError('要求指标 Top-10、Stability Top-20 与 composite 前3个 K。')
    if (type(config['coherence_top_n']) is not int or config['coherence_top_n'] < 2
            or type(config['coherence_window_size']) is not int or config['coherence_window_size'] < 2
            or type(config['coherence_processes']) is not int or config['coherence_processes'] < 1):
        raise ValueError('C_v 的 Top-N、窗口和进程数无效。')
    for key in ('reuse_coherence_statistics', 'tfidf_optimize', 'make_plots'):
        if type(config[key]) is not bool:
            raise ValueError(f'{key} 必须为布尔值。')
    for key in ('retry_failed_screening', 'retry_failed_candidates'):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError(f'{key} 必须为非负整数。')
    if set(COMPOSITE_WEIGHTS) != {'coherence', 'dispersion', 'overlap'} or not all(
            np.isfinite(value) and value >= 0 for value in COMPOSITE_WEIGHTS.values()):
        raise ValueError('原 composite 权重必须为有限非负数。')
    if not any(COMPOSITE_WEIGHTS.values()):
        raise ValueError('composite 权重不能全为零。')
    lda_training_params()


def valid_score(row):
    try:
        return (row.get('status') == 'success' and all(np.isfinite(row[key]) for key in METRIC_NAMES)
                and row['perplexity'] > 0)
    except (KeyError, TypeError, ValueError):
        return False


def nominate_candidates(grid_scores, config):
    """自动提名与自定义追加 K 取并集；失败的追加 K 也保留，以便下游补齐。"""
    additional = additional_candidate_k(config)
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
    union, automatic_union = set(), set()
    for seed in config['seeds']:
        available = [cells[seed, k] for k in topic_numbers
                     if (seed, k) in cells and valid_score(cells[seed, k])]
        top_rows = sorted(available, key=lambda row: (-row['composite'], row['n_topics']))[:config['top_composite_count']]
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
        automatic_union.update(selected)
        for k in additional:
            selected.add(k)
            row = cells.get((seed, k), {})
            success = valid_score(row)
            nominations.append({'random_seed': seed, 'n_topics': k, 'source': 'manual',
                                'rank': None, 'composite': row['composite'] if success else None,
                                'coherence': row['coherence'] if success else None})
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
            'automatic_candidate_K': sorted(automatic_union), 'additional_candidate_K': additional,
            'nominations': nominations,
            'per_seed': summaries, 'marginal_gains': marginal_rows}


def topic_word_sets(topics, expected_count=None):
    sets = [set(topic['words']) for topic in topics]
    if not sets or any(not words for words in sets):
        raise ValueError('主题词集合不能为空。')
    if expected_count is not None and any(len(words) != expected_count for words in sets):
        raise ValueError(f'Stability 每个主题必须恰好包含 {expected_count} 个不同词。')
    ids = [topic['topic_id'] for topic in topics]
    if ids != list(range(len(topics))):
        raise ValueError('主题必须按连续 topic_id=0..K-1 保存。')
    return sets


def match_topics(topics_a, topics_b, solver=None):
    """最大化主题词集合的 Jaccard 总和；不按 topic_id 硬对齐。"""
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
    stability_topics = []
    expected_pairs = len(config['seeds']) * (len(config['seeds']) - 1) // 2
    for k in sorted(candidate_k):
        available = [seed for seed in config['seeds']
                     if (seed, k) in model_cells and valid_score(model_cells[seed, k]['score'])]
        word_sets = {}
        for seed in available:
            cell = model_cells[seed, k]
            if len(cell['topics']) != k:
                raise ValueError(f'K={k}, seed={seed} 的主题数与元数据不一致。')
            selected_topics = cell['stability_topics']
            if len(selected_topics) != k:
                raise ValueError(f'K={k}, seed={seed} 的 Stability 主题数量不一致。')
            word_sets[seed] = topic_word_sets(selected_topics, config['stability_top_n'])
            for topic in selected_topics:
                for rank, (word, probability) in enumerate(zip(topic['words'], topic['probabilities']), 1):
                    stability_topics.append({'n_topics': k, 'random_seed': seed, 'topic_id': topic['topic_id'],
                                             'rank': rank, 'word': word, 'probability': probability})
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
               'stability_top_n': config['stability_top_n'],
               'stability_word_selection': 'topic_probability_from_tfidf_trained_lda',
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
    write_csv(output_dir / 'candidate_stability_topics_top20.csv', stability_topics,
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


def save_topic_word_files(topics, directory, stem):
    """JSON 保存词与概率数组，CSV 逐主题流式写入，避免展开整个实验词表。"""
    save_json(topics, Path(directory) / f'{stem}.json')
    with (Path(directory) / f'{stem}.csv').open('w', encoding='utf-8-sig', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(['topic_id', 'rank', 'word', 'probability'])
        for topic in topics:
            writer.writerows((topic['topic_id'], rank, word, probability)
                             for rank, (word, probability) in enumerate(zip(topic['words'], topic['probabilities']), 1))


def save_all_topic_words(model, dictionary, directory):
    """输出过滤后完整词表；指标和 Stability 的选词不使用这个全词表数组。"""
    save_topic_word_files(extract_topics(model, top_n=len(dictionary)), directory, 'topics_all_words')


def export_candidate_all_words(candidate_k, cells, config, output_dir):
    """逐模型流式汇总所有词，避免把整个网格的词表展开为大量 Python 字典。"""
    output_dir = Path(output_dir)
    columns = ['n_topics', 'random_seed', 'topic_id', 'rank', 'word', 'probability']
    with (output_dir / 'candidate_topics_all_words.csv').open('w', encoding='utf-8-sig', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        for k in sorted(candidate_k):
            for seed in config['seeds']:
                if not valid_score(cells[seed, k]['score']):
                    continue
                source_path = output_dir / 'models' / f'K_{k}' / f'seed_{seed}' / 'topics_all_words.csv'
                with source_path.open(encoding='utf-8-sig', newline='') as source:
                    writer.writerows({'n_topics': k, 'random_seed': seed, **row} for row in csv.DictReader(source))
                output.flush()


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


def calculate_coherence(model, texts, dictionary, coherence_model=None):
    """寻优与正式评估共享 C_v 参数、缓存绑定及非有限值检查。"""
    cfg = STABILITY_CONFIG
    if coherence_model is None:
        coherence_model = CoherenceModel(model=model, texts=texts, dictionary=dictionary,
            coherence='c_v', topn=cfg['coherence_top_n'], window_size=cfg['coherence_window_size'],
            processes=cfg['coherence_processes'])
    else:
        coherence_model.model = model  # 公共 setter 自动更新主题，保留覆盖完整词典的统计
    coherence = float(coherence_model.get_coherence())
    if not np.isfinite(coherence):
        raise ValueError('C_v 为非有限数值。')
    return coherence


def evaluate_original_protocol(model, texts, dictionary, corpus_bow, topics, coherence_model=None,
                               coherence_value=None):
    """保留原 C_v/JS/overlap/训练 BOW 诊断困惑度与未归一化 composite。"""
    coherence = (calculate_coherence(model, texts, dictionary, coherence_model)
                 if coherence_value is None else float(coherence_value))
    matrix = model.get_topics() + 1e-10
    matrix = matrix / matrix.sum(axis=1, keepdims=True)
    dispersion = float(calculate_topic_dispersion_js(matrix))
    keywords = [topic['words'] for topic in topics]
    top_n = STABILITY_CONFIG['metric_top_n']
    overlap = float(calculate_topic_overlap(keywords, top_n=top_n))
    diversity = len(set(word for words in keywords for word in words[:top_n])) / (model.num_topics * top_n)
    log_perplexity = float(model.log_perplexity(corpus_bow))
    perplexity = float(np.exp2(-log_perplexity))
    composite = (coherence * COMPOSITE_WEIGHTS['coherence']
                 + dispersion * COMPOSITE_WEIGHTS['dispersion'] - overlap * COMPOSITE_WEIGHTS['overlap'])
    return {'coherence': coherence, 'dispersion': dispersion, 'overlap': overlap,
            'diversity': float(diversity), 'perplexity': perplexity,
            'log_perplexity': log_perplexity, 'composite': float(composite)}


def fit_cached_model(seed, k, texts, dictionary, bow, tfidf, cache_root, attempt=1, coherence_model=None,
                     training_cache=None, training_context=None):
    directory = Path(cache_root) / f'seed_{seed}' / f'K_{k}'
    directory.mkdir(parents=True, exist_ok=True)
    row = {'random_seed': seed, 'n_topics': k, 'attempt': attempt, 'status': 'failed', 'error': ''}
    cell = {'score': row, 'topics': [], 'stability_topics': [], 'cache_dir': str(directory)}
    try:
        params = lda_training_params()
        coherence_value = None
        if training_cache is None:
            model = LdaModel(corpus=tfidf, id2word=dictionary, num_topics=k, random_state=seed, **params)
        else:
            model, entry, reused = training_cache.fit(training_context, seed, k, LdaModel,
                need_model=True, phase='screening', source='candidate_screening')
            coherence_value = entry['coherence']
            row.update(training_reused=reused, training_signature=entry['signature'],
                       training_source=entry['source'])
        cell['topics'] = extract_topics(model, STABILITY_CONFIG['metric_top_n'])
        cell['stability_topics'] = extract_topics(model, STABILITY_CONFIG['stability_top_n'])
        quality = evaluate_original_protocol(model, texts, dictionary, bow, cell['topics'],
            coherence_model=coherence_model, coherence_value=coherence_value)
        row.update(quality)
        invalid = [name for name, value in quality.items() if not np.isfinite(value)]
        if invalid:
            raise ValueError(f'非有限评分: {invalid}')
        model.save(str(directory / 'lda_model.gensim'))
        row['status'] = 'success'
        save_json({'random_seed': seed, 'n_topics': k, 'attempt': attempt, 'metrics': row,
                   'metric_top_n': STABILITY_CONFIG['metric_top_n'],
                   'stability_top_n': STABILITY_CONFIG['stability_top_n'],
                   'stability_word_selection': 'topic_probability_from_tfidf_trained_lda',
                   'training_reuse': {key: row.get(key) for key in
                                     ('training_reused', 'training_signature', 'training_source')},
                   'training_params': params, 'learned_alpha': model.alpha, 'learned_eta': model.eta},
                  directory / 'model_info.json')
        save_topic_word_files(cell['topics'], directory, 'topics_top10')
        save_topic_word_files(cell['stability_topics'], directory, 'stability_topics_top20')
        save_all_topic_words(model, dictionary, directory)
        if training_cache is not None:
            # 已导出的完整模型用于后续评估，不再保留原始训练副本。
            training_cache.discard(training_context, seed, k)
    except Exception as error:
        if training_cache is not None:
            # 完整评估/导出失败仍按原重试策略重训，不复用失败单元格。
            training_cache.discard(training_context, seed, k)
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


DOCUMENT_TOPIC_COLUMNS = ['n_topics', 'random_seed', 'document_id', 'document_index', 'excel_row',
                          'status', 'dominant_topic_id', 'pyldavis_topic', 'dominant_topic_probability', 'topic_tie',
                          'top3_count', 'top3_topic_ids', 'top3_topic_probabilities', 'top3_topic_keywords',
                          'top3_probability_mass', 'remaining_probability_mass',
                          'top1_top2_probability_gap', 'top3_boundary_tie']

TOP3_METRICS = ('top3_jaccard', 'top3_overlap_fraction', 'top3_exact_match', 'top3_adjusted_jaccard')
DOCUMENT_PAIR_COLUMNS = ['n_topics', 'seed_a', 'seed_b', 'documents', 'ari', 'ami',
                         'active_topics_a', 'active_topics_b', 'distribution_stability',
                         'aligned_main_topic_agreement', *TOP3_METRICS, 'top3_error', 'error']
DOCUMENT_COMPLETE_FLAGS = ('document_assignment_complete_10_seed',
                           'document_distribution_complete_10_seed', 'document_top3_complete_10_seed')


@lru_cache(maxsize=128)
def top3_chance_jaccard(k):
    """两个独立均匀 Top-min(3,K) 子集的 Jaccard 期望。"""
    n = min(3, k)
    return sum(comb(n, x) * comb(k-n, n-x) / comb(k, n) * x / (2*n-x)
               for x in range(max(0, 2*n-k), n+1))


def top_document_topics(theta, top_n=3):
    """概率降序；并列时按原topic ID升序，保持与主主题argmax一致。"""
    theta = np.asarray(theta, dtype=float)
    if (theta.ndim != 2 or theta.shape[1] < 1 or not np.isfinite(theta).all()
            or np.any(theta < 0) or not np.allclose(theta.sum(axis=1), 1, atol=1e-8, rtol=1e-6)):
        raise ValueError('主题概率必须是有限非负且逐行归一化的二维矩阵。')
    return np.argsort(-theta, axis=1, kind='stable')[:, :min(top_n, theta.shape[1])]


def compare_document_top3(theta_a, theta_b, alignment):
    """按原关键词匹配比较Top3集合；先取原始Top3，再映射编号，避免并列重排。"""
    a, b = np.asarray(theta_a, dtype=float), np.asarray(theta_b, dtype=float)
    if a.shape != b.shape or a.ndim != 2 or not len(a):
        raise ValueError('Top3比较需要同形、非空的文档主题矩阵。')
    return compare_top3_selections(top_document_topics(a), top_document_topics(b), alignment, a.shape[1])


def compare_top3_selections(ids_a, ids_b, alignment, k):
    """复用每个模型的原始 Top3，映射在选词之后，保持原编号并列规则。"""
    if (len(alignment) != k or sorted(x for x, y in alignment) != list(range(k))
            or sorted(y for x, y in alignment) != list(range(k))):
        raise ValueError('Top3比较需要完整一对一主题匹配。')
    b_to_a = np.empty(k, dtype=int)
    for topic_a, topic_b in alignment:
        b_to_a[topic_b] = topic_a
    ids_b = b_to_a[ids_b]
    n = ids_a.shape[1]
    intersection = (ids_a[:, :, None] == ids_b[:, None, :]).any(axis=2).sum(axis=1)
    jaccard = intersection / (2 * n - intersection)
    # 两个独立均匀n子集的超几何基线，避免小K的Top3天然更容易重合。
    chance = top3_chance_jaccard(k)
    return {'top3_jaccard': jaccard, 'top3_overlap_fraction': intersection / n,
            'top3_exact_match': (intersection == n).astype(float),
            'top3_adjusted_jaccard': (jaccard-chance)/(1-chance) if k > n else None}, chance


def read_result_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))

def write_document_topics(data, path, k, seed):
    """导出主主题与Top3原始概率；空文档保留空值，编号不受过滤影响。"""
    indices, total = data['document_indices'], data['total_documents']
    theta = np.asarray(data['doc_topic_dists'], dtype=float)
    if (type(total) is not int or total < 1 or any(type(i) is not int or not 0 <= i < total for i in indices)
            or indices != sorted(set(indices)) or theta.shape != (len(indices), k)
            or not np.isfinite(theta).all() or np.any(theta < 0) or np.any(theta > 1)
            or not np.allclose(theta.sum(axis=1), 1, rtol=1e-6, atol=1e-8)):
        raise ValueError('文档序号映射或文档主题概率无效。')
    rows = dict(zip(indices, theta))
    ranked = dict(zip(indices, top_document_topics(theta)))
    keywords = data.get('topic_keywords', {})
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
                ids = ranked[index]
                mass = float(probabilities[ids].sum())
                row.update(top3_count=len(ids), top3_topic_ids=json.dumps(ids.tolist()),
                           top3_topic_probabilities=json.dumps(probabilities[ids].tolist()),
                           top3_topic_keywords=json.dumps([keywords.get(int(t), keywords.get(str(t), []))
                                                          for t in ids], ensure_ascii=False),
                           top3_probability_mass=mass, remaining_probability_mass=max(0., 1-mass),
                           top1_top2_probability_gap=float(probabilities[ids[0]]-probabilities[ids[1]]) if k > 1 else None,
                           top3_boundary_tie=bool(k > len(ids) and
                               np.count_nonzero(probabilities >= probabilities[ids[-1]]) > len(ids)))
            writer.writerow(row)
    return total

def compare_document_topics(theta_a, theta_b, alignment=None, assignment_metrics=None):
    """ARI/AMI不依赖编号；软分布使用原关键词匹配对齐，不优化文档分数。"""
    from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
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
    from scipy.special import rel_entr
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

def load_topic_matches(result_dir):
    """只读取一次完整关键词匹配，供各 K 的文档分析共享。"""
    matches = {}
    match_file = Path(result_dir) / 'topic_matches.csv'
    if match_file.exists():
        for row in read_result_csv(match_file):
            key = int(row['n_topics']), int(row['seed_a']), int(row['seed_b'])
            matches.setdefault(key, []).append((int(row['topic_a']), int(row['topic_b'])))
    return matches


def analyze_document_stability(result_dir, payload, document_models, output, *,
                               matches=None, write_reports=True, append_per_document=False):
    """固定K比较十seed的45组文档结果，独立于现有关键词Stability。"""
    result_dir, output = Path(result_dir), Path(output)
    if matches is None:
        matches = load_topic_matches(result_dir)
    summaries, pair_rows = [], []
    doc_columns = ['n_topics', 'document_id', 'document_index', 'excel_row', 'status',
                   'successful_seeds', 'model_pairs', 'distribution_pairs', 'complete_10_seed',
                   'distribution_stability_mean', 'distribution_stability_std',
                   'aligned_main_topic_agreement', 'partial_distribution_stability_mean',
                   'partial_aligned_main_topic_agreement', 'top3_pairs', 'top3_complete_10_seed',
                   *[name + suffix for name in TOP3_METRICS
                     for suffix in ('_mean', '_std', '_partial_mean', '_partial_std')]]
    mode, encoding = ('a', 'utf-8') if append_per_document else ('w', 'utf-8-sig')
    with (output / 'document_stability_per_document.csv').open(mode, encoding=encoding, newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=doc_columns)
        if not append_per_document:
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
            n = min(3, k)
            chance = top3_chance_jaccard(k)
            summary.update(document_top3_count=n, document_top3_chance_jaccard=chance,
                           document_top3_informative=k > n)
            values = {'document_ari': [], 'document_ami': [], 'document_distribution_stability': [],
                      **{'document_' + name: [] for name in TOP3_METRICS}}
            top3_scores = {name: [] for name in TOP3_METRICS}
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
                ranked = {seed: top_document_topics(models[seed]['theta']) for seed in seeds}
                for seed_a, seed_b in combinations(seeds, 2):
                    a, b = models[seed_a]['theta'], models[seed_b]['theta']
                    metrics, _, _ = compare_document_topics(a, b)
                    row = {'n_topics': k, 'seed_a': seed_a, 'seed_b': seed_b,
                           'documents': len(indices), **metrics, 'error': '', 'top3_error': ''}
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
                        try:
                            per_document, _ = compare_top3_selections(ranked[seed_a], ranked[seed_b], alignment, k)
                            for name, scores in per_document.items():
                                if scores is not None:
                                    row[name] = float(np.mean(scores))
                                    values['document_' + name].append(row[name])
                                    top3_scores[name].append(scores)
                        except Exception as error:
                            row['top3_error'] = f'{type(error).__name__}: {error}'
                    except Exception as error:
                        row['error'] = f'{type(error).__name__}: {error}'
                    pair_rows.append(row)
            except Exception as error:
                summary['document_error'] = f'{type(error).__name__}: {error}'
            hard_complete = (len(seeds) == 10 and set(seeds) == expected_seeds
                             and len(values['document_ari']) == 45 and not summary['document_error'])
            soft_complete = hard_complete and len(soft) == 45
            top3_pairs = len(top3_scores['top3_jaccard'])
            top3_complete = hard_complete and top3_pairs == 45
            summary.update(document_model_pairs=len(values['document_ari']), document_distribution_pairs=len(soft),
                           document_assignment_complete_10_seed=bool(hard_complete),
                           document_distribution_complete_10_seed=bool(soft_complete),
                           document_top3_pairs=top3_pairs,
                           document_top3_complete_10_seed=bool(top3_complete))
            for metric, scores in values.items():
                complete = (top3_complete if metric.startswith('document_top3_') else
                            soft_complete if metric == 'document_distribution_stability' else hard_complete)
                mean, std = sample_stats(scores)
                summary[metric + '_mean'] = mean if complete else None
                summary[metric + '_std'] = std if complete else None
                summary['partial_' + metric + '_mean'] = mean if not complete else None
                summary['partial_' + metric + '_std'] = std if not complete else None
            if len(soft) < len(values['document_ari']) and not summary['document_error']:
                summary['document_error'] = '部分主题匹配缺失或无效；请查看document_stability_pairs.csv。'
            if top3_pairs < len(soft) and not summary['document_error']:
                summary['document_error'] = '部分Top3比较失败；请查看document_stability_pairs.csv中的top3_error。'
            summaries.append(summary)
            # 模型文档集合不一致时不生成猜测的逐文档结果。
            if seeds and all(d['indices'] == indices and d['total'] == total for d in models.values()):
                positions = {doc: position for position,doc in enumerate(indices)}
                soft_array, agree_array = np.asarray(soft), np.asarray(agree)
                top3_arrays = {name: np.asarray(scores) for name, scores in top3_scores.items() if scores}
                for index in range(total):
                    row = {'n_topics': k, 'document_id': index+1, 'document_index': index, 'excel_row': index+2,
                           'status': 'excluded_empty_document', 'successful_seeds': len(seeds),
                           'model_pairs': len(values['document_ari']), 'distribution_pairs': len(soft),
                           'complete_10_seed': bool(soft_complete), 'top3_pairs': top3_pairs,
                           'top3_complete_10_seed': bool(top3_complete)}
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
                        for name, scores in top3_arrays.items():
                            mean, std = sample_stats(scores[:, positions[index]])
                            row.update({name + '_mean': mean if top3_complete else None,
                                        name + '_std': std if top3_complete else None,
                                        name + '_partial_mean': mean if not top3_complete else None,
                                        name + '_partial_std': std if not top3_complete else None})
                    writer.writerow(row)
    if not write_reports:
        return {'summaries': summaries, '_pair_rows': pair_rows}
    return write_document_stability_results(result_dir, output, summaries, pair_rows)


def write_document_stability_results(result_dir, output, summaries, pair_rows, errors=None):
    """正式训练与缓存重评共享一次最终汇总，逐 K 分析不再生成临时报告。"""
    result_dir, output = Path(result_dir), Path(output)
    match_file = result_dir / 'topic_matches.csv'
    write_csv(output / 'document_stability_summary.csv', summaries)
    write_csv(output / 'document_stability_pairs.csv', pair_rows, DOCUMENT_PAIR_COLUMNS)
    originals = {int(row['n_topics']): row for row in read_result_csv(result_dir / 'candidate_metrics_summary.csv')}
    write_csv(output / 'candidate_metrics_with_document_stability.csv',
              [{**originals.get(row['n_topics'], {}), **row} for row in summaries])
    result = {'summaries': summaries, 'assignment_metrics': ['ARI', 'AMI (arithmetic)'],
              'distribution_metric': 'mean_document(1-sqrt(JS_divergence_base2)) after original keyword Hungarian alignment',
              'top3_metrics': {'jaccard': 'intersection/union of aligned Top-min(3,K) sets; rank ignored',
                  'overlap_fraction': 'intersection/min(3,K)', 'exact_match': 'fraction of identical aligned sets',
                  'adjusted_jaccard': '(J-E[J])/(1-E[J]); uniform independent subsets; may be negative; undefined for K<=3',
                  'ties': 'original topic ID ascending; select before alignment; boundary ties exported',
                  'probabilities': 'original full-distribution probabilities, not renormalized within Top3',
                  'comparison_note': 'raw Top3 overlap increases naturally at small K; K<=3 sets always identical; '
                                     'chance correction is a combinatorial baseline, not a statistical test'},
              'alignment_source': str(match_file), 'alignment_sha256': file_sha256(match_file) if match_file.exists() else None,
              'document_note': 'same original document IDs; empty documents excluded; per-document ARI is not defined',
              'sd_note': '45 pairs share models; descriptive sample SD only, not an independent-sample CI',
              'degeneracy_note': 'ARI/AMI may equal1 for identical collapsed partitions; inspect active_topics and keyword quality'}
    if errors is not None:
        result['inference_errors'] = errors
        save_json(errors, output / 'document_analysis_errors.json')
    save_json(result, output / 'document_stability_results.json')
    return result

def infer_document_topics(model, bow, tfidf):
    """在原TF-IDF语料上推断完整概率，保留原文档编号和模型随机状态。"""
    if len(bow) != len(tfidf):
        raise ValueError('BOW与TF-IDF文档数量不一致。')
    indices = [i for i in range(len(bow)) if bow[i] and tfidf[i]]
    if not indices:
        raise ValueError('没有可推断主题的非空文档。')
    state = model.random_state.get_state()
    try:
        gamma, _ = model.inference([tfidf[i] for i in indices], collect_sstats=False)
    finally:
        model.random_state.set_state(state)
    gamma = np.asarray(gamma, dtype=float)
    if (gamma.shape != (len(indices), model.num_topics) or not np.isfinite(gamma).all()
            or np.any(gamma < 0) or np.any(gamma.sum(axis=1) <= 0)):
        raise ValueError('模型返回的文档主题概率无效。')
    return {'n_topics': model.num_topics, 'document_indices': indices, 'total_documents': len(bow),
            'doc_topic_dists': gamma / gamma.sum(axis=1, keepdims=True),
            'protocol': 'inference on original training TF-IDF; empty BOW/TF-IDF documents excluded'}


def analyze_candidate_documents(candidate_k, cells, config, dictionary, bow, tfidf, output_dir,
                                saved_result_dir=None):
    """只读取候选模型，不重新训练；逐K汇总，避免同时保存所有K的概率矩阵。"""
    if not candidate_k:
        raise ValueError('文档稳定性评估需要非空候选 K 列表。')
    output_dir = Path(output_dir)
    all_summaries, all_pairs, errors = [], [], []
    matches = load_topic_matches(output_dir)
    topic_columns = [c for c in DOCUMENT_TOPIC_COLUMNS if c != 'pyldavis_topic']
    with csv_log(output_dir / 'document_topics.csv', topic_columns) as append_topic:
        for index, k in enumerate(candidate_k):
            document_models = {}
            for seed in config['seeds']:
                if not valid_score(cells[seed, k]['score']):
                    continue
                directory = output_dir / 'models' / f'K_{k}' / f'seed_{seed}'
                try:
                    if saved_result_dir is None:
                        model_path = directory / 'lda_model.gensim'
                        model = LdaModel.load(str(model_path))
                        if model.num_topics != k or model.id2word.token2id != dictionary.token2id:
                            raise ValueError('候选模型主题数或词典不一致。')
                        data = infer_document_topics(model, bow, tfidf)
                        data.update(random_seed=seed, model_sha256=file_sha256(model_path))
                        del model
                    else:
                        cache = Path(saved_result_dir) / 'models' / f'K_{k}' / f'seed_{seed}' / 'document_topic_distributions.json'
                        data = json.loads(cache.read_text(encoding='utf-8'))
                        if data.get('n_topics') != k or data.get('random_seed') != seed:
                            raise ValueError('文档概率缓存的K/seed不一致。')
                        directory.mkdir(parents=True, exist_ok=True)
                    data['topic_keywords'] = {topic['topic_id']: topic['words'] for topic in cells[seed, k]['topics']}
                    write_document_topics(data, directory / 'document_topics.csv', k, seed)
                    save_json(data, directory / 'document_topic_distributions.json')
                    for row in read_result_csv(directory / 'document_topics.csv'):
                        append_topic({c: row[c] for c in topic_columns})
                    document_models[k, seed] = {'indices': data['document_indices'],
                        'total': data['total_documents'], 'theta': np.asarray(data['doc_topic_dists'], dtype=float)}
                    del data
                except Exception as error:
                    errors.append({'n_topics': k, 'random_seed': seed,
                                   'error': f'{type(error).__name__}: {error}'})
            # 逐K计算并追加逐文档结果，概率矩阵在下一个K时释放。
            result = analyze_document_stability(output_dir, {'ks': [k], 'models': [
                {'k': k, 'seed': seed} for seed in config['seeds']]}, document_models, output_dir,
                matches=matches, write_reports=False, append_per_document=index > 0)
            all_summaries.extend(result['summaries'])
            all_pairs.extend(result['_pair_rows'])
    return write_document_stability_results(output_dir, output_dir, all_summaries, all_pairs, errors)


def reassess_saved_documents(result_dir):
    """旧运行仅重读完整概率缓存，写入新目录，不重新训练或覆盖原结果。"""
    result_dir = Path(result_dir).resolve()
    snapshot = json.loads((result_dir / 'experiment_config.json').read_text(encoding='utf-8'))
    config = snapshot['config']
    # 缓存重评只依赖已保存的概率、主题词和seed，不验证当前训练参数或新增配置项。
    validate_seeds(config['seeds'], 10)
    summaries = read_result_csv(result_dir / 'candidate_metrics_summary.csv')
    ks = sorted(int(row['n_topics']) for row in summaries)
    cells = {(seed, k): {'score': {'status': 'failed'}, 'topics': []} for k in ks for seed in config['seeds']}
    for row in read_result_csv(result_dir / 'candidate_model_scores.csv'):
        seed, k = int(row['random_seed']), int(row['n_topics'])
        if (seed, k) in cells:
            score = dict(row)
            for name in METRIC_NAMES:
                score[name] = float(row[name]) if row[name] else None
            cells[seed, k]['score'] = score
    topics = {}
    for row in read_result_csv(result_dir / 'candidate_topics_top10.csv'):
        seed, k, t = int(row['random_seed']), int(row['n_topics']), int(row['topic_id'])
        topics.setdefault((seed, k, t), []).append((int(row['rank']), row['word']))
    for (seed, k, t), words in sorted(topics.items()):
        cells[seed, k]['topics'].append({'topic_id': t, 'words': [w for _, w in sorted(words)]})
    output = result_dir / 'document_top3_analysis' / ('run_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    output.mkdir(parents=True, exist_ok=False)
    for name in ('candidate_metrics_summary.csv', 'topic_matches.csv'):
        (output / name).write_bytes((result_dir / name).read_bytes())
    save_json({'source_run': str(result_dir), 'config': config, 'source_sha256': file_sha256(__file__),
               'probabilities': 'saved document_topic_distributions.json; no training or new inference',
               'original_summary_sha256': file_sha256(result_dir / 'candidate_metrics_summary.csv')},
              output / 'document_reassessment_config.json')
    result = analyze_candidate_documents(ks, cells, config, None, None, None, output, saved_result_dir=result_dir)
    print(f'Top3重评输出: {output}')
    print(f"成功读取模型数: {sum(s['document_successful_seeds'] for s in result['summaries'])}; "
          f"读取失败数: {len(result['inference_errors'])}。不完整指标留空，请查看错误日志。")
    return {'output_dir': str(output), **result}


def run_candidate_stability(output_base=None, threshold_output_base=None):
    """阈值与候选筛选共享私有模型缓存，成功或异常退出都清理本次缓存。"""
    if not STABILITY_CONFIG['tfidf_optimize']:
        return _run_candidate_stability(output_base, threshold_output_base)
    base = Path(STABILITY_CONFIG['output_dir'] if output_base is None else output_base).resolve()
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='_training_reuse_', dir=base) as root:
        cache = TrainingReuseCache(root)
        try:
            return _run_candidate_stability(output_base, threshold_output_base, training_cache=cache)
        finally:
            cache.write_report()


def _run_candidate_stability(output_base=None, threshold_output_base=None, *, training_cache=None):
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
    if training_cache is not None:
        training_cache.report_path = output_dir / 'training_reuse_summary.json'
    input_sha256 = file_sha256(INPUT_DATA_PATH)
    texts = load_keyword_texts(INPUT_DATA_PATH, config['text_column'])
    threshold_search = None
    selected_below, selected_above = None, None
    if config['tfidf_optimize']:
        search_kwargs = {} if training_cache is None else {'training_cache': training_cache}
        threshold_search = run_threshold_search(output_base=threshold_output_base,
                                               texts=texts, input_sha256=input_sha256, **search_kwargs)
        if file_sha256(INPUT_DATA_PATH) != input_sha256:
            raise RuntimeError('阈值搜索期间输入文件发生变化，请使用同一份数据重新运行。')
        selected_below = threshold_search['best']['no_below']
        selected_above = threshold_search['best']['no_above']
        print(f'后续 LDA 固定使用最优阈值: no_below={selected_below}, no_above={selected_above}')
    training_context = threshold_search.get('_training_context') if threshold_search is not None else None
    if training_context is not None:
        dictionary, bow, transformed, tfidf_model = (training_context[key] for key in
                                                   ('dictionary', 'bow', 'tfidf', 'tfidf_model'))
        below, above = selected_below, selected_above
    else:
        _, dictionary, bow, transformed, below, above, tfidf_model = train_tfidf_with_dispersion_optimization(
            pd.DataFrame({'tokens': texts}), 'tokens', 'ALL_YEARS',
            optimize=config['tfidf_optimize'], no_below=selected_below,
            no_above=selected_above, return_model=True)
    if len(dictionary) < config['stability_top_n']:
        raise ValueError('过滤词典不足20词，无法使用每主题 Top-20 计算 Stability，请调整词汇过滤阈值。')
    tfidf = [list(doc) for doc in transformed]
    if training_cache is not None and training_context is None:
        training_context = training_cache.prepare(texts, dictionary)
    dictionary.save(str(output_dir / 'dictionary.gensim'))
    # 直接保存生成 transformed 的同一个模型，不重复拟合。
    tfidf_model.save(str(output_dir / 'tfidf_model.gensim'))
    reference_words = {word for doc in texts for word in doc}
    missing = sorted(set(dictionary.token2id) - reference_words)
    if missing:
        raise ValueError(f'C_v 参考文本缺少词典词: {missing[:10]}')
    snapshot = {'config': config, 'common_params': COMMON_PARAMS, 'tfidf_config': TFIDF_DISPERSION_PARAMS,
                'composite_weights': COMPOSITE_WEIGHTS,
                'composite_formula': 'coherence_weight*Cv + dispersion_weight*JS - overlap_weight*overlap',
                'effective_tfidf': {'no_below': below, 'no_above': above},
                'threshold_search': None if threshold_search is None else {
                    'output_dir': threshold_search['output_dir'],
                    'best': threshold_search['best'],
                    'seeds': list(threshold_search.get('seeds', THRESHOLD_SEARCH_CONFIG['seeds'])),
                    'selection': 'maximum mean C_v across five seeds within configured (thresholds, K) grid; selected corpus and matching trained models reused downstream; candidate K rules unchanged'},
                'input_data': str(Path(INPUT_DATA_PATH).resolve()), 'input_sha256': input_sha256,
                'source_sha256': file_sha256(__file__), 'original_source_sha256': ORIGINAL_SOURCE_SHA256,
                'documents': len(texts), 'vocab_size': len(dictionary),
                'coherence_reference': 'original full tokenized keyword texts; no held-out split',
                'training_corpus': 'TF-IDF over original full corpus',
                'perplexity_reference': 'original training BOW; diagnostic for TF-IDF-trained LDA, not held-out prediction',
                'stability_definition': 'mean of 45 model-pair mean matched Top-20 Jaccard scores',
                'stability_word_selection': 'per-topic LDA probability Top-20 from TF-IDF-trained LDA; not a second TF-IDF weighting',
                'topic_word_export': 'all words in the filtered training vocabulary; probability descending',
                'stability_sd_note': 'model pairs share models; descriptive SD only, no SE/CI from 45 independent samples',
                'cache_note': 'temporary screening models; candidate directories renamed with all Gensim sidecars',
                'coherence_statistics_reused': config['reuse_coherence_statistics'],
                'document_stability': {'assignment': 'ARI/AMI (arithmetic)',
                    'distribution': 'mean_document(1-JS_distance_base2); original Top20 keyword matching',
                    'top3': 'aligned set Jaccard, overlap fraction, exact match, uniform-chance adjusted Jaccard; raw probabilities',
                    'scope': 'candidate K only; 10 seeds, 45 pairs; no retraining'},
                'versions': {name: version(name) for name in ('numpy', 'pandas', 'gensim', 'scipy', 'scikit-learn')}}
    save_json(snapshot, output_dir / 'experiment_config.json')
    coherence_model, coherence_cache_error = None, None
    if training_context is not None:
        coherence_model = training_context['coherence_model']
        coherence_cache_error = training_context['coherence_cache_error'] or None
    else:
        try:
            coherence_model = prepare_coherence_statistics(texts, dictionary)
        except Exception as error:
            coherence_cache_error = f'{type(error).__name__}: {error}'
    if coherence_cache_error:
        print(f'C_v 统计缓存未启用，回到原逐模型计算: {coherence_cache_error}')
    snapshot['coherence_statistics_reused'] = coherence_model is not None
    snapshot['coherence_cache_error'] = coherence_cache_error
    reuse_kwargs = ({} if training_cache is None else
                    {'training_cache': training_cache, 'training_context': training_context})
    save_json(snapshot, output_dir / 'experiment_config.json')
    topic_numbers = list(range(config['min_topics'], config['max_topics'] + 1))
    grid_scores, cells = [], {}
    grid_topic_path = output_dir / 'screening_topics_all_words.jsonl'
    with tempfile.TemporaryDirectory(prefix='_screening_', dir=output_dir) as cache_root:
        with grid_topic_path.open('w', encoding='utf-8') as topic_file, \
                csv_log(output_dir / 'training_attempts.csv', SCORE_COLUMNS + ['phase']) as append_attempt:
            def record_attempt(cell, phase):
                append_attempt({**cell['score'], 'phase': phase})
                all_topics = (json.loads((Path(cell['cache_dir']) / 'topics_all_words.json').read_text(encoding='utf-8'))
                              if valid_score(cell['score']) else [])
                topic_file.write(json.dumps({'random_seed': cell['score']['random_seed'],
                    'n_topics': cell['score']['n_topics'], 'attempt': cell['score']['attempt'],
                    'phase': phase, 'status': cell['score']['status'], 'topics': all_topics}, ensure_ascii=False) + '\n')
                topic_file.flush()

            with csv_log(output_dir / 'grid_scores.csv', SCORE_COLUMNS) as append_grid:
                for seed in config['seeds']:
                    for k in topic_numbers:
                        cell = fit_cached_model(seed, k, texts, dictionary, bow, tfidf, cache_root,
                                                coherence_model=coherence_model, **reuse_kwargs)
                        record_attempt(cell, 'screening')
                        for retry in range(config['retry_failed_screening']):
                            if valid_score(cell['score']):
                                break
                            cell = fit_cached_model(seed, k, texts, dictionary, bow, tfidf, cache_root,
                                                    cell['score']['attempt'] + 1, coherence_model=coherence_model, **reuse_kwargs)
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
                                                cell['score']['attempt'] + 1, coherence_model=coherence_model, **reuse_kwargs)
                        record_attempt(cell, 'candidate_backfill')
                        if valid_score(cell['score']):
                            break
                    cells[seed, k] = cell
                    retried_candidates.add((seed, k))
            write_csv(output_dir / 'grid_scores.csv', grid_scores, SCORE_COLUMNS)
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
        export_candidate_all_words(nomination['candidate_K'], cells, config, output_dir)
        summaries = analyze_candidate_stability(nomination['candidate_K'], cells, config,
                                                 output_dir, solver=linear_sum_assignment)
    for row in summaries:
        row['candidate_union_complete'] = nomination['candidate_union_complete']
        row['manually_added'] = row['n_topics'] in nomination['additional_candidate_K']
        sources = [item for item in nomination['nominations'] if item['n_topics'] == row['n_topics']]
        row['nominating_seeds'] = sorted(set(item['random_seed'] for item in sources if item['source'] != 'manual'))
        row['top3_nomination_count'] = sum(item['source'] == 'composite_top3' for item in sources)
        row['knee_nomination_count'] = sum(item['source'] == 'coherence_knee' for item in sources)
    write_csv(output_dir / 'candidate_metrics_summary.csv', summaries)
    save_json({'candidate_K': nomination['candidate_K'],
               'automatic_candidate_K': nomination['automatic_candidate_K'],
               'additional_candidate_K': nomination['additional_candidate_K'],
               'stability_top_n': config['stability_top_n'],
               'stability_word_selection': 'topic_probability_from_tfidf_trained_lda',
               'candidate_union_complete': nomination['candidate_union_complete'], 'summaries': summaries,
               'automatic_final_K': None, 'manual_selection_required': True}, output_dir / 'stability_results.json')
    document_result = analyze_candidate_documents(nomination['candidate_K'], cells, config,
        dictionary, bow, tfidf, output_dir)
    if training_cache is not None:
        report = training_cache.report()
        save_json(report, output_dir / 'training_reuse_summary.json')
        snapshot['training_reuse'] = report
        save_json(snapshot, output_dir / 'experiment_config.json')
        counts = report['counts']
        print(f"实际 LDA 拟合 {counts.get('lda_fits', 0)} 次；阈值复用 {counts.get('threshold_reuses', 0)} 次；"
              f"后续筛选复用 {counts.get('screening_reuses', 0)} 次。")
    if document_result['inference_errors'] or any(
            not all(row[key] for key in DOCUMENT_COMPLETE_FLAGS) for row in document_result['summaries']):
        print('部分文档分析未完成；请查看 document_stability_summary.csv、document_stability_pairs.csv '
              '及 document_analysis_errors.json。不完整主指标已留空。')
    if config['make_plots']:
        plot_stability_results(grid_scores, nomination, summaries, output_dir)
    print(f'\n候选 K 并集: {nomination["candidate_K"]}')
    print(f'自定义追加 K: {nomination["additional_candidate_K"]}')
    print(f'结果已保存到 {output_dir}；请结合主题词、指标和 Stability 人工选择最终 K。')
    print('初筛综合表: candidate_metrics_with_document_stability.csv（含ARI/AMI、完整分布及Top3稳定性）')
    return {'output_dir': str(output_dir), 'nomination': nomination, 'summary': summaries,
            'document_summary': document_result['summaries']}





def rank_threshold_results(rows):
    """仅完整五 seed 的组合参与排名；同均值优先较小样本标准差。"""
    eligible = [row for row in rows if row['status'] == 'complete']
    return sorted(eligible, key=lambda row: (-row['coherence_mean'], row['coherence_sd'],
        row['n_topics'], row['no_below'], row['no_above']))


def run_threshold_search(output_base=None, search_config=None, input_path=None, *, texts=None,
                         input_sha256=None, training_cache=None):
    """以全量 TF-IDF 训练、原始关键词文本 C_v，联合搜索过滤阈值与 K。"""
    if training_cache is None:
        with tempfile.TemporaryDirectory(prefix='lda_threshold_reuse_') as root:
            cache = TrainingReuseCache(root)
            try:
                result = run_threshold_search(output_base, search_config, input_path, texts=texts,
                    input_sha256=input_sha256, training_cache=cache)
            finally:
                cache.write_report()
            result.pop('_training_context', None)
            return result
    global CoherenceModel
    from gensim import corpora
    from gensim.models import LdaModel, CoherenceModel

    cfg = dict(THRESHOLD_SEARCH_CONFIG if search_config is None else search_config)
    seeds = cfg['seeds']
    validate_seeds(seeds, 5)
    params = lda_training_params()
    if (type(cfg['min_topics']) is not int or type(cfg['max_topics']) is not int
            or not 2 <= cfg['min_topics'] <= cfg['max_topics']):
        raise ValueError('无效 K 范围。')
    if (not cfg['no_below_values'] or not cfg['no_above_values']
            or any(type(v) is not int or v < 1 for v in cfg['no_below_values'])
            or any(not isinstance(v, Real) or isinstance(v, bool) or not 0 < v <= 1 for v in cfg['no_above_values'])
            or len(set(cfg['no_below_values'])) != len(cfg['no_below_values'])
            or len(set(cfg['no_above_values'])) != len(cfg['no_above_values'])):
        raise ValueError('阈值网格必须非空、合法且无重复。')
    source = Path(INPUT_DATA_PATH if input_path is None else input_path).resolve()
    input_sha256 = file_sha256(source) if input_sha256 is None else input_sha256
    if texts is None:
        texts = load_keyword_texts(source, STABILITY_CONFIG['text_column'])
    if len(texts) < 10:
        raise ValueError('文档不足10条。')
    if file_sha256(source) != input_sha256:
        raise RuntimeError('阈值搜索输入文件发生变化，请使用同一份数据重新运行。')
    output = Path(cfg['output_dir'] if output_base is None else output_base).resolve()
    output = output / ('run_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    output.mkdir(parents=True, exist_ok=False)
    if training_cache.report_path is None:
        training_cache.report_path = output / 'training_reuse_summary.json'
    save_json({'search_config': cfg, 'common_params': COMMON_PARAMS,
        'coherence_config': {k: STABILITY_CONFIG[k] for k in
            ('coherence_top_n', 'coherence_window_size', 'coherence_processes', 'reuse_coherence_statistics')},
        'input_data': str(source), 'input_sha256': input_sha256,
        'source_sha256': file_sha256(__file__), 'documents': len(texts),
        'training_corpus': 'full-corpus TF-IDF; empty documents retained',
        'coherence_reference': 'original full tokenized texts; no held-out split',
        'ranking': 'five successful seeds required; mean C_v descending, sample SD ascending, K/below/above ascending'},
        output / 'search_config.json')
    columns = ['no_below', 'no_above', 'n_topics', 'random_seed', 'attempt',
               'vocab_size', 'empty_documents', 'status', 'coherence', 'error',
               'training_reused', 'training_signature', 'training_source']
    summary_columns = ['no_below', 'no_above', 'n_topics', 'vocab_size', 'empty_documents',
                       'successful_seeds', 'status', 'coherence_mean', 'coherence_sd', 'error']
    summaries, diagnostics, contexts = [], [], {}
    ks = range(cfg['min_topics'], cfg['max_topics'] + 1)
    with csv_log(output / 'search_attempts.csv', columns) as append, \
            csv_log(output / 'search_summary.csv', summary_columns) as append_summary:
        for below in cfg['no_below_values']:
            for above in cfg['no_above_values']:
                dictionary = corpora.Dictionary(texts)
                dictionary.filter_extremes(no_below=below, no_above=above)
                base = {'no_below': below, 'no_above': above, 'vocab_size': len(dictionary)}
                min_vocab_size = max(STABILITY_CONFIG['coherence_top_n'], STABILITY_CONFIG['stability_top_n'])
                if len(dictionary) < min_vocab_size:
                    for k in ks:
                        summary = {**base, 'n_topics': k, 'successful_seeds': 0,
                            'status': 'skipped', 'coherence_mean': None, 'coherence_sd': None,
                            'error': f'过滤后词典不足 coherence/Stability Top-N 所需的 {min_vocab_size} 词'}
                        summaries.append(summary)
                        append_summary(summary)
                    continue
                context = training_cache.prepare(texts, dictionary)
                contexts[below, above] = context
                dictionary, bow, tfidf = (context[key] for key in ('dictionary', 'bow', 'tfidf'))
                base['empty_documents'] = sum(not doc for doc in tfidf)
                coherence_model = context['coherence_model']
                diagnostic = {**base, 'coherence_cache_error': context['coherence_cache_error'],
                              'training_context_signature': context['signature']}
                diagnostic['coherence_statistics_reused'] = coherence_model is not None
                diagnostics.append(diagnostic)
                save_json(diagnostics, output / 'threshold_diagnostics.json')
                for k in ks:
                    scores = []
                    for seed in seeds:
                        for attempt in range(1, STABILITY_CONFIG['retry_failed_screening'] + 2):
                            row = {**base, 'n_topics': k, 'random_seed': seed,
                                   'attempt': attempt, 'status': 'failed', 'coherence': None, 'error': ''}
                            try:
                                _, entry, reused = training_cache.fit(context, seed, k, LdaModel,
                                    need_model=False, phase='threshold',
                                    source={'no_below': below, 'no_above': above})
                                row.update(status='success', coherence=entry['coherence'],
                                           training_reused=reused, training_signature=entry['signature'],
                                           training_source=entry['source'])
                            except Exception as error:
                                row['error'] = f'{type(error).__name__}: {error}'
                            append(row)
                            print(f"below={below}, above={above}, K={k}, seed={seed}: {row['status']}, C_v={row['coherence']}")
                            if row['status'] == 'success':
                                scores.append(row['coherence'])
                                break
                    complete = len(scores) == len(seeds)
                    summary = {**base, 'n_topics': k, 'successful_seeds': len(scores),
                        'status': 'complete' if complete else 'incomplete',
                        'coherence_mean': float(np.mean(scores)) if complete else None,
                        'coherence_sd': float(np.std(scores, ddof=1)) if complete else None,
                        'error': '' if complete else '部分 seed 失败；不参与排名'}
                    summaries.append(summary)
                    append_summary(summary)
    ranked = rank_threshold_results(summaries)
    write_csv(output / 'search_ranking.csv', [dict(rank=i, **row) for i, row in enumerate(ranked, 1)],
              ['rank', 'no_below', 'no_above', 'n_topics', 'vocab_size', 'empty_documents',
               'successful_seeds', 'status', 'coherence_mean', 'coherence_sd', 'error'])
    best = ranked[0] if ranked else None
    if file_sha256(source) != input_sha256:
        raise RuntimeError('阈值搜索期间输入文件发生变化，请使用同一份数据重新运行。')
    save_json({'best': best, 'seeds': seeds, 'complete_combinations': len(ranked),
               'scope': 'best within configured grid; full-corpus coherence'}, output / 'best_parameters.json')
    save_json(training_cache.report(), output / 'training_reuse_summary.json')
    print(f'阈值寻优结果: {output}')
    if best is None:
        raise RuntimeError('没有五 seed 全部成功的组合；请查看搜索日志。')
    training_cache.retain(contexts[best['no_below'], best['no_above']])
    print(f'最优参数: {best}')
    return {'output_dir': str(output), 'best': best, 'ranking': ranked, 'seeds': list(seeds),
            '_training_context': contexts[best['no_below'], best['no_above']]}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='候选K、关键词和文档Top3稳定性分析')
    parser.add_argument('--document-results', type=Path, help='从已有运行的文档概率缓存重评，不重新训练')
    parser.add_argument('--search-thresholds', action='store_true', help='五 seed 阈值寻优后继续完整 LDA 训练（跳过交互确认）')
    parser.add_argument('--output-base', type=Path, help='阈值寻优结果根目录')
    parser.add_argument('--additional-k', type=int, nargs='*', metavar='K',
                        help='覆盖配置中的追加候选 K，与自动候选合并；仅写此选项可清空追加列表')
    args = parser.parse_args()
    if args.search_thresholds and args.document_results is not None:
        parser.error('--search-thresholds 与 --document-results 不能同时使用')
    if args.document_results is not None and args.output_base is not None:
        parser.error('--output-base 仅指定阈值搜索目录，不能用于 --document-results')
    if args.search_thresholds and not STABILITY_CONFIG['tfidf_optimize']:
        parser.error('--search-thresholds 需要 tfidf_optimize=True')
    if args.additional_k is not None:
        if args.document_results is not None:
            parser.error('--additional-k 不能用于 --document-results；旧缓存重评无法新增模型')
        STABILITY_CONFIG['additional_candidate_k'] = args.additional_k
        try:
            additional_candidate_k(STABILITY_CONFIG)
        except ValueError as error:
            parser.error(str(error))
    if args.output_base is not None:
        args.output_base = args.output_base.resolve()
    if args.document_results is not None:
        args.document_results = args.document_results.resolve()
    os.chdir(Path(__file__).resolve().parent)
    print('LDA candidate K + Top-20 keyword Stability + document Top3 Stability')
    if args.search_thresholds:
        run_candidate_stability(threshold_output_base=args.output_base)
    elif args.document_results is not None:
        reassess_saved_documents(args.document_results)
    elif input('是否开始完整候选筛选与 Stability 分析？(y/n): ').strip().lower() == 'y':
        run_candidate_stability(threshold_output_base=args.output_base)
