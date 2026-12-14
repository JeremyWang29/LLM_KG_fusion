# -*- coding: utf-8 -*-
"""
Created on Mon Jan 26 14:23:51 2026

@author: 57806
"""

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter, defaultdict
import matplotlib.cm as cm
import os
from scipy.sparse import csr_matrix, lil_matrix
from joblib import Parallel, delayed

def efficient_pathfinder_pruning(G, r=float('inf'), weight='weight', max_path_length=None, n_jobs=1):
    """
    高效Pathfinder剪枝算法 - 增加路径长度判断
    
    参数:
    G: 网络图
    r: Minkowski参数
    weight: 边权重属性
    max_path_length: 最大允许的路径长度（中间节点数），None表示无限制
    n_jobs: 并行任务数
    """
    if G.number_of_edges() == 0:
        return G.copy()
    
    nodes = list(G.nodes())
    n = len(nodes)
    if n == 0:
        return G.copy()
    
    node_index = {node: i for i, node in enumerate(nodes)}
    
    # 使用LIL格式构建距离矩阵
    dist_matrix = lil_matrix((n, n), dtype=np.float64)
    dist_matrix[:, :] = np.inf
    
    # 对角线设置为0
    for i in range(n):
        dist_matrix[i, i] = 0
    
    # 构建直接距离矩阵
    for u, v, data in G.edges(data=True):
        i, j = node_index[u], node_index[v]
        weight_val = max(data.get(weight, 1), 0.001)
        dist_matrix[i, j] = 1.0 / weight_val
    
    # 转换为密集矩阵
    dist_dense = dist_matrix.toarray()
    
    # 新增：路径长度记录矩阵（记录路径中的中间节点数量）
    path_length_matrix = np.full((n, n), 0)  # 直接路径长度为0
    
    print(f"开始Pathfinder计算，节点数: {n}, 最大路径长度限制: {max_path_length}")
    
    # 修改后的Floyd-Warshall算法，增加路径长度判断
    if n <= 500:
        # 中等规模：标准Floyd-Warshall，增加路径长度判断
        for k in range(n):
            for i in range(n):
                if i == k or dist_dense[i, k] == np.inf:
                    continue
                for j in range(n):
                    if j == k or j == i:
                        continue
                    
                    # 新增：路径长度判断
                    current_path_length = max(path_length_matrix[i, k], path_length_matrix[k, j]) + 1
                    if max_path_length is not None and current_path_length > max_path_length:
                        continue  # 跳过超过长度限制的路径
                    
                    if r == float('inf'):
                        via_k_dist = max(dist_dense[i, k], dist_dense[k, j])
                    else:
                        via_k_dist = (dist_dense[i, k]**r + dist_dense[k, j]**r) ** (1/r)
                    
                    if via_k_dist < dist_dense[i, j]:
                        dist_dense[i, j] = via_k_dist
                        path_length_matrix[i, j] = current_path_length  # 记录路径长度
                        
    else:
        # 大规模网络：使用分块处理，同样增加路径长度判断
        dist_dense = _block_floyd_warshall_with_path_length(dist_dense, r, 
                                                           max_path_length, block_size=100)
    
    # 构建剪枝后的图
    G_pf = G.__class__()
    G_pf.add_nodes_from(G.nodes(data=True))
    
    edges_preserved = 0
    for u, v, data in G.edges(data=True):
        i, j = node_index[u], node_index[v]
        direct_dist = 1.0 / max(data.get(weight, 1), 0.001)
        current_shortest = dist_dense[i, j]
        
        # 浮点数比较使用容差
        if abs(direct_dist - current_shortest) < 1e-10:
            G_pf.add_edge(u, v, **data)
            edges_preserved += 1
    
    reduction_pct = ((G.number_of_edges() - edges_preserved) / G.number_of_edges()) * 100
    print(f"Pathfinder剪枝完成: {G.number_of_edges()}边 → {edges_preserved}边 "
          f"(减少{reduction_pct:.1f}%)")
    
    # 输出路径长度统计
    if max_path_length is not None:
        avg_path_length = np.mean(path_length_matrix[path_length_matrix > 0])
        max_actual_length = np.max(path_length_matrix)
        print(f"路径长度统计: 平均{avg_path_length:.2f}, 最大{max_actual_length}")
    
    return G_pf

def _block_floyd_warshall_with_path_length(dist_matrix, r, max_path_length, block_size=100):
    """
    分块Floyd-Warshall算法，增加路径长度判断
    """
    n = dist_matrix.shape[0]
    path_length_matrix = np.full((n, n), 0)
    
    for k in range(0, n, block_size):
        k_end = min(k + block_size, n)
        
        # 更新当前块
        for k_idx in range(k, k_end):
            for i in range(n):
                if i == k_idx or dist_matrix[i, k_idx] == np.inf:
                    continue
                for j in range(n):
                    if j == k_idx or j == i:
                        continue
                    
                    # 路径长度判断
                    current_path_length = max(path_length_matrix[i, k_idx], 
                                           path_length_matrix[k_idx, j]) + 1
                    if max_path_length is not None and current_path_length > max_path_length:
                        continue
                    
                    if r == float('inf'):
                        via_dist = max(dist_matrix[i, k_idx], dist_matrix[k_idx, j])
                    else:
                        via_dist = (dist_matrix[i, k_idx]**r + dist_matrix[k_idx, j]**r) ** (1/r)
                    
                    if via_dist < dist_matrix[i, j]:
                        dist_matrix[i, j] = via_dist
                        path_length_matrix[i, j] = current_path_length
    
    return dist_matrix

def sparse_pathfinder_pruning(G, weight='weight', max_hops=None):
    """
    稀疏矩阵版本的Pathfinder，针对超大规模网络优化
    增加路径长度（跳数）限制
    
    参数:
    G: 网络图
    weight: 边权重属性
    max_hops: 最大允许的跳数（路径长度），None表示无限制
    """
    nodes = list(G.nodes())
    n = len(nodes)
    node_index = {node: i for i, node in enumerate(nodes)}
    
    print(f"使用近似Pathfinder算法处理大规模网络，最大跳数限制: {max_hops}")
    
    G_pf = G.__class__()
    G_pf.add_nodes_from(G.nodes(data=True))
    
    # 转换为无向图进行近似计算
    G_undir = G.to_undirected()
    
    # 对每个节点计算最短路径树，增加跳数限制
    for i, node in enumerate(nodes):
        if i % 100 == 0:
            print(f"处理节点 {i}/{n}")
        
        try:
            # 计算单源最短路径，增加跳数限制
            if max_hops is not None:
                # 使用BFS限制跳数
                shortest_paths = {}
                visited = {node: 0}  # 记录每个节点的跳数
                queue = [(node, 0)]  # (当前节点, 跳数)
                
                while queue:
                    current, hops = queue.pop(0)
                    if hops > max_hops:
                        continue
                    
                    for neighbor in G_undir.neighbors(current):
                        if neighbor not in visited or visited[neighbor] > hops + 1:
                            visited[neighbor] = hops + 1
                            # 计算路径权重（累计）
                            if neighbor == node:
                                shortest_paths[neighbor] = 0
                            else:
                                # 这里简化处理，实际应该计算路径总权重
                                edge_weight = G_undir[current][neighbor].get(weight, 1)
                                shortest_paths[neighbor] = shortest_paths.get(current, 0) + edge_weight
                            queue.append((neighbor, hops + 1))
            else:
                # 无跳数限制，使用原Dijkstra算法
                shortest_paths = nx.single_source_dijkstra_path_length(
                    G_undir, node, weight=weight)
            
            # 保留直接边，如果它是某些节点对之间的唯一最短路径
            for neighbor in G.neighbors(node):
                if neighbor in shortest_paths:
                    # 检查跳数限制
                    if max_hops is not None:
                        # 获取实际跳数
                        actual_hops = _get_actual_hops(G_undir, node, neighbor, max_hops)
                        if actual_hops is None or actual_hops > max_hops:
                            continue
                    
                    # 检查是否存在其他更短路径
                    direct_weight = 1.0 / max(G[node][neighbor].get(weight, 1), 0.001)
                    if abs(shortest_paths[neighbor] - direct_weight) < 1e-10:
                        G_pf.add_edge(node, neighbor, **G[node][neighbor])
        except Exception as e:
            print(f"处理节点 {node} 时出错: {e}")
            # 如果算法失败，保留所有出边
            for neighbor in G.neighbors(node):
                G_pf.add_edge(node, neighbor, **G[node][neighbor])
    
    return G_pf

def _get_actual_hops(G, source, target, max_hops):
    """
    获取两个节点之间的实际跳数（BFS实现）
    """
    try:
        # 使用BFS查找最短路径跳数
        visited = set()
        queue = [(source, 0)]  # (当前节点, 跳数)
        
        while queue:
            current, hops = queue.pop(0)
            if current == target:
                return hops
            if hops >= max_hops:
                continue
                
            visited.add(current)
            for neighbor in G.neighbors(current):
                if neighbor not in visited:
                    queue.append((neighbor, hops + 1))
        return None  # 未找到路径
    except:
        return None

def enhanced_sparse_pathfinder(G, weight='weight', max_hops=None, method='bfs'):
    """
    增强的稀疏Pathfinder算法，提供多种路径长度限制策略
    
    参数:
    G: 网络图
    weight: 边权重属性
    max_hops: 最大跳数限制
    method: 计算方法 ('bfs', 'dijkstra', 'approximate')
    """
    nodes = list(G.nodes())
    n = len(nodes)
    
    print(f"使用增强Pathfinder算法，节点数: {n}, 最大跳数: {max_hops}, 方法: {method}")
    
    G_pf = G.__class__()
    G_pf.add_nodes_from(G.nodes(data=True))
    
    # 根据方法选择不同的实现
    if method == 'bfs' and max_hops is not None:
        return _bfs_based_pruning(G, weight, max_hops)
    elif method == 'dijkstra':
        return _dijkstra_based_pruning(G, weight, max_hops)
    else:
        return _approximate_pruning(G, weight, max_hops)

def _bfs_based_pruning(G, weight, max_hops):
    """
    基于BFS的剪枝算法，严格限制跳数
    """
    G_pf = G.__class__()
    G_pf.add_nodes_from(G.nodes(data=True))
    
    for node in G.nodes():
        # 使用BFS计算有限跳数内的可达节点
        distances = {}
        queue = [(node, 0, 0)]  # (当前节点, 跳数, 累计权重)
        distances[node] = (0, 0)  # (跳数, 权重)
        
        while queue:
            current, hops, total_weight = queue.pop(0)
            if hops >= max_hops:
                continue
                
            for neighbor in G.neighbors(current):
                edge_weight = G[current][neighbor].get(weight, 1)
                new_hops = hops + 1
                new_weight = total_weight + edge_weight
                
                # 如果找到更短的路径或第一次访问
                if (neighbor not in distances or 
                    new_weight < distances[neighbor][1] or 
                    (new_weight == distances[neighbor][1] and new_hops < distances[neighbor][0])):
                    
                    distances[neighbor] = (new_hops, new_weight)
                    queue.append((neighbor, new_hops, new_weight))
        
        # 保留直接边，如果是有限跳数内的最短路径
        for neighbor in G.neighbors(node):
            if neighbor in distances:
                direct_weight = G[node][neighbor].get(weight, 1)
                # 检查直接边是否是最短路径
                if distances[neighbor][0] == 1 and distances[neighbor][1] == direct_weight:
                    G_pf.add_edge(node, neighbor, **G[node][neighbor])
    
    return G_pf

def _dijkstra_based_pruning(G, weight, max_hops):
    """
    基于Dijkstra的剪枝算法，考虑跳数限制
    """
    G_pf = G.__class__()
    G_pf.add_nodes_from(G.nodes(data=True))
    
    for node in G.nodes():
        try:
            # 计算单源最短路径
            shortest_paths = nx.single_source_dijkstra_path_length(G, node, weight=weight)
            
            for neighbor in G.neighbors(node):
                if neighbor in shortest_paths:
                    # 如果有跳数限制，检查路径跳数
                    if max_hops is not None:
                        try:
                            # 获取实际路径
                            path = nx.shortest_path(G, node, neighbor, weight=weight)
                            if len(path) - 1 > max_hops:  # 跳数 = 路径长度 - 1
                                continue
                        except:
                            continue
                    
                    # 检查直接边是否是最短路径
                    direct_weight = G[node][neighbor].get(weight, 1)
                    if abs(shortest_paths[neighbor] - direct_weight) < 1e-10:
                        G_pf.add_edge(node, neighbor, **G[node][neighbor])
                        
        except Exception as e:
            print(f"处理节点 {node} 时出错: {e}")
            # 出错时保留直接边
            for neighbor in G.neighbors(node):
                G_pf.add_edge(node, neighbor, **G[node][neighbor])
    
    return G_pf

def _approximate_pruning(G, weight, max_hops):
    """
    近似剪枝算法，平衡精度和效率
    """
    G_pf = G.__class__()
    G_pf.add_nodes_from(G.nodes(data=True))
    
    # 简单的启发式方法：基于节点度和权重过滤
    for u, v, data in G.edges(data=True):
        edge_weight = data.get(weight, 1)
        
        # 如果有跳数限制，进行简单估计
        if max_hops is not None:
            # 基于节点度的简单启发式
            u_degree = G.degree(u)
            v_degree = G.degree(v)
            if u_degree > 100 or v_degree > 100:  # 高度数节点可能不需要长路径
                continue
        
        # 基于权重的过滤
        if edge_weight >= np.percentile([d.get(weight, 1) for u, v, d in G.edges(data=True)], 50):
            G_pf.add_edge(u, v, **data)
    
    return G_pf

def adaptive_pathfinder_with_length_control(G, weight='weight', max_path_length=None, n_jobs=1):
    """
    自适应Pathfinder剪枝 - 增加路径长度控制
    """
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    
    print(f"网络规模: {n_nodes}节点, {n_edges}边, 最大路径长度限制: {max_path_length}")
    
    if n_nodes <= 300:
        print("使用精确Pathfinder算法（带路径长度限制）")
        return efficient_pathfinder_pruning(G, weight=weight, 
                                          max_path_length=max_path_length, n_jobs=n_jobs)
    elif n_nodes <= 2000:
        print("使用优化Pathfinder算法（带路径长度限制）")
        return efficient_pathfinder_pruning(G, weight=weight, 
                                          max_path_length=max_path_length, n_jobs=1)
    else:
        print("使用稀疏近似Pathfinder算法")
        return enhanced_sparse_pathfinder(G, weight=weight, max_hops = 2, method = 'approximate')


def pathfinder_pruning(G, r=float('inf'), q=None, weight='weight'):
    """
    Pathfinder算法剪枝函数[3,4](@ref)
    保留网络中最关键的连接，删除冗余边
    
    参数:
    G: 网络图对象
    r: Minkowski度量参数，r=∞时使用三角形不等式
    q: 路径最大长度，None表示无限制
    weight: 边权重属性名
    
    返回:
    G_pf: 剪枝后的图
    """
    if G.number_of_edges() == 0:
        return G.copy()
    
    # 获取所有节点
    nodes = list(G.nodes())
    n = len(nodes)
    node_index = {node: i for i, node in enumerate(nodes)}
    
    # 初始化距离矩阵（使用权重倒数，因为权重表示强度，而距离表示成本）
    dist_matrix = np.full((n, n), np.inf)
    np.fill_diagonal(dist_matrix, 0)
    
    # 构建直接距离矩阵
    for u, v, data in G.edges(data=True):
        i, j = node_index[u], node_index[v]
        # 将权重转换为距离：权重越大，距离越小
        weight_val = data.get(weight, 1)
        # 避免除零错误，使用小的权重值
        if weight_val <= 0:
            weight_val = 0.001
        dist_matrix[i, j] = 1.0 / weight_val
    
    # Pathfinder算法核心：使用Floyd-Warshall计算最短路径[3](@ref)
    # 当r=∞时，使用三角形不等式：w(i,j) ≤ max(w(i,k), w(k,j))
    if r == float('inf'):
        # 使用Floyd-Warshall算法的变体
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    # 三角形不等式：选择路径中的最大距离
                    via_k_dist = max(dist_matrix[i, k], dist_matrix[k, j])
                    if via_k_dist < dist_matrix[i, j]:
                        dist_matrix[i, j] = via_k_dist
    else:
        # 通用的Minkowski度量（计算量较大，一般不使用）
        for k in range(n):
            for i in range(n):
                if i == k or dist_matrix[i, k] == np.inf:
                    continue
                for j in range(n):
                    if j == k or dist_matrix[k, j] == np.inf:
                        continue
                    # Minkowski距离
                    via_k_dist = (dist_matrix[i, k]**r + dist_matrix[k, j]**r) ** (1/r)
                    if via_k_dist < dist_matrix[i, j]:
                        dist_matrix[i, j] = via_k_dist
    
    # 构建剪枝后的图
    G_pf = G.__class__()
    G_pf.add_nodes_from(G.nodes(data=True))
    
    # 只保留在最短路径中的边
    for u, v, data in G.edges(data=True):
        i, j = node_index[u], node_index[v]
        direct_dist = 1.0 / data.get(weight, 1)
        
        # 如果直接距离等于最短路径距离，保留该边
        if np.abs(direct_dist - dist_matrix[i, j]) < 1e-10:
            G_pf.add_edge(u, v, **data)
    
    print(f"Pathfinder剪枝完成: {G.number_of_edges()}边 → {G_pf.number_of_edges()}边 "
          f"(减少{((1 - G_pf.number_of_edges() / G.number_of_edges()) * 100):.1f}%)")
    
    return G_pf

def hybrid_pruning_with_length(G, method='pathfinder', weight='weight', 
                              alpha=0.5, max_path_length=None):
    """
    混合剪枝策略 - 支持路径长度控制
    """
    if method == 'pathfinder':
        return adaptive_pathfinder_with_length_control(G, weight=weight, 
                                                     max_path_length=max_path_length)
    elif method == 'mst':
        return mst_pruning(G, weight=weight)
    elif method == 'hybrid':
        G_pf = adaptive_pathfinder_with_length_control(G, weight=weight, 
                                                      max_path_length=max_path_length)
        if G_pf.number_of_edges() > G_pf.number_of_nodes() * 3:
            print("应用二次MST剪枝...")
            return mst_pruning(G_pf, weight=weight)
        return G_pf
    else:
        print(f"未知剪枝方法: {method}, 返回原图")
        return G

def mst_pruning(G, weight='weight'):
    """
    最小生成树剪枝算法[3](@ref)
    更快速但更激进的剪枝方法，只保留n-1条边
    
    参数:
    G: 网络图对象
    weight: 边权重属性名
    
    返回:
    G_mst: 最小生成树图
    """
    if G.number_of_nodes() == 0 or not nx.is_connected(G.to_undirected()):
        # 如果不连通，对每个连通分量分别处理
        G_mst = G.__class__()
        G_mst.add_nodes_from(G.nodes(data=True))
        
        undirected_G = G.to_undirected()
        for component in nx.connected_components(undirected_G):
            subgraph = G.subgraph(component)
            if len(component) > 1:
                # 对连通分量生成MST
                mst_edges = nx.minimum_spanning_tree(subgraph.to_undirected(), weight=weight).edges()
                for u, v in mst_edges:
                    if G.has_edge(u, v):
                        G_mst.add_edge(u, v, **G[u][v])
                    elif G.has_edge(v, u):
                        G_mst.add_edge(v, u, **G[v][u])
        print(f"MST剪枝完成: {G.number_of_edges()}边 → {G_mst.number_of_edges()}边")
        return G_mst
    
    # 连通图的情况
    mst_edges = nx.minimum_spanning_tree(G.to_undirected(), weight=weight).edges()
    
    G_mst = G.__class__()
    G_mst.add_nodes_from(G.nodes(data=True))
    
    for u, v in mst_edges:
        if G.has_edge(u, v):
            G_mst.add_edge(u, v, **G[u][v])
        elif G.has_edge(v, u):
            G_mst.add_edge(v, u, **G[v][u])
    
    print(f"MST剪枝完成: {G.number_of_edges()}边 → {G_mst.number_of_edges()}边")
    return G_mst

def hybrid_pruning(G, method='pathfinder', weight='weight', alpha=0.5):
    """
    混合剪枝策略 - 修复版本
    """
    if method == 'pathfinder':
        return adaptive_pathfinder_with_length_control(G, weight=weight)
    elif method == 'mst':
        return mst_pruning(G, weight=weight)
    elif method == 'hybrid':
        # 先Pathfinder后MST
        G_pf = adaptive_pathfinder_with_length_control(G, weight=weight)
        if G_pf.number_of_edges() > G_pf.number_of_nodes() * 3:
            print("应用二次MST剪枝...")
            return mst_pruning(G_pf, weight=weight)
        return G_pf
    else:
        print(f"未知剪枝方法: {method}, 返回原图")
        return G

def build_citation_network(df, source_col='source_kw', target_col='target_kw', separator=';', 
                          pruning_method=None, pruning_alpha=0.5):
    """
    构建引文网络函数（增加剪枝功能）
    """
    G = nx.DiGraph()
    
    # 遍历每一行数据
    for index, row in df.iterrows():
        source_keywords = str(row[source_col]).split(separator)
        target_keywords = str(row[target_col]).split(separator)
        
        # 去除空字符串和前后空格
        source_keywords = [kw.strip() for kw in source_keywords if kw.strip()]
        target_keywords = [kw.strip() for kw in target_keywords if kw.strip()]
        
        # 创建所有可能的引用关系（排除自引用）
        for source_kw in source_keywords:
            for target_kw in target_keywords:
                if source_kw != target_kw:
                    if G.has_edge(source_kw, target_kw):
                        G[source_kw][target_kw]['weight'] += 1
                    else:
                        G.add_edge(source_kw, target_kw, weight=1)
    
    # 应用剪枝算法
    if pruning_method and G.number_of_edges() > 0:
        print(f"应用剪枝算法: {pruning_method}")
        original_edges = G.number_of_edges()
        G = hybrid_pruning(G, method=pruning_method, weight='weight', alpha=pruning_alpha)
        
        # 剪枝后统计
        remaining_edges = G.number_of_edges()
        reduction_pct = ((original_edges - remaining_edges) / original_edges) * 100
        print(f"剪枝效果: {original_edges} → {remaining_edges} 边 "
              f"(减少{reduction_pct:.1f}%)")
    
    return G

# 在calculate_network_metrics函数后添加网络简化统计函数
def analyze_pruning_effect(G_original, G_pruned):
    """
    分析剪枝效果
    """
    print("\n" + "="*50)
    print("剪枝效果分析报告")
    print("="*50)
    
    # 基础统计
    original_nodes = G_original.number_of_nodes()
    original_edges = G_original.number_of_edges()
    pruned_nodes = G_pruned.number_of_nodes()
    pruned_edges = G_pruned.number_of_edges()
    
    print(f"节点数量: {original_nodes} → {pruned_nodes} "
          f"({(pruned_nodes/original_nodes*100):.1f}%)")
    print(f"边数量: {original_edges} → {pruned_edges} "
          f"({(pruned_edges/original_edges*100):.1f}%)")
    
    # 网络密度变化
    density_original = nx.density(G_original)
    density_pruned = nx.density(G_pruned)
    print(f"网络密度: {density_original:.4f} → {density_pruned:.4f}")
    
    # 连通性分析
    if G_original.is_directed():
        wcc_original = list(nx.weakly_connected_components(G_original))
        wcc_pruned = list(nx.weakly_connected_components(G_pruned))
        print(f"弱连通分量: {len(wcc_original)} → {len(wcc_pruned)}")
    
    # 度分布变化
    in_degree_original = [d for n, d in G_original.in_degree()]
    in_degree_pruned = [d for n, d in G_pruned.in_degree()]
    
    print(f"平均入度: {np.mean(in_degree_original):.2f} → {np.mean(in_degree_pruned):.2f}")
    print(f"最大入度: {np.max(in_degree_original)} → {np.max(in_degree_pruned)}")
    
    return {
        'original_nodes': original_nodes,
        'original_edges': original_edges,
        'pruned_nodes': pruned_nodes,
        'pruned_edges': pruned_edges,
        'density_original': density_original,
        'density_pruned': density_pruned
    }



def calculate_network_metrics(G):
    """
    计算网络各项指标[1,2,4](@ref)
    """
    metrics = {}
    
    # 基础度指标
    metrics['in_degree'] = dict(G.in_degree())
    metrics['out_degree'] = dict(G.out_degree())
    metrics['degree'] = dict(G.degree())
    
    # 加权度指标（考虑边权重）
    metrics['weighted_in_degree'] = dict(G.in_degree(weight='weight'))
    metrics['weighted_out_degree'] = dict(G.out_degree(weight='weight'))
    
    # 各种中心性指标[2,4](@ref)
    metrics['in_degree_centrality'] = nx.in_degree_centrality(G)
    metrics['out_degree_centrality'] = nx.out_degree_centrality(G)
    metrics['degree_centrality'] = nx.degree_centrality(G)
    metrics['betweenness_centrality'] = nx.betweenness_centrality(G)
    metrics['closeness_centrality'] = nx.closeness_centrality(G)
    
    # 特征向量中心性（可能需要处理收敛问题）
    try:
        metrics['eigenvector_centrality'] = nx.eigenvector_centrality(G, max_iter=1000)
    except:
        metrics['eigenvector_centrality'] = {node: 0 for node in G.nodes()}
    
    # PageRank算法计算重要性[5](@ref)
    metrics['pagerank'] = nx.pagerank(G, weight='weight')
    
    return metrics

def identify_key_themes(metrics, top_n=10):
    """
    识别关键主题[7](@ref)
    """
    key_themes = {}
    
    # 按不同指标排序识别关键主题
    indicators = {
        '被引次数最多(入度)': 'in_degree',
        '引用次数最多(出度)': 'out_degree', 
        '度中心性最高': 'degree_centrality',
        '介数中心性最高': 'betweenness_centrality',
        'PageRank值最高': 'pagerank'
    }
    
    for indicator_name, metric_key in indicators.items():
        sorted_items = sorted(metrics[metric_key].items(), key=lambda x: x[1], reverse=True)[:top_n]
        key_themes[indicator_name] = sorted_items
    
    return key_themes

def analyze_evolution_patterns(G, metrics):
    """
    分析演化规律[6,8](@ref)
    """
    evolution_analysis = {}
    
    # 1. 识别基础性主题（高入度，低出度）- 被广泛引用的基础主题
    foundation_themes = []
    for node in G.nodes():
        in_deg = metrics['in_degree'][node]
        out_deg = metrics['out_degree'][node]
        if in_deg > 10 and out_deg > 1:
            # 计算引用比率：被引/引用
            citation_ratio = in_deg / (in_deg + out_deg)
            if citation_ratio > 0.7 and in_deg >= np.percentile(list(metrics['in_degree'].values()), 50):
                foundation_themes.append((node, in_deg, out_deg, citation_ratio))
    
    foundation_themes.sort(key=lambda x: x[3], reverse=True)
    evolution_analysis['foundation_themes'] = foundation_themes[:10]
    
    # 2. 识别新兴主题（高出度，低入度）- 广泛引用其他主题但较少被引
    emerging_themes = []
    for node in G.nodes():
        in_deg = metrics['in_degree'][node]
        out_deg = metrics['out_degree'][node]
        if out_deg > 10 and in_deg > 5:
            emergence_ratio = out_deg / (in_deg + out_deg)
            if emergence_ratio > 0.7 and out_deg >= np.percentile(list(metrics['out_degree'].values()), 50):
                emerging_themes.append((node, in_deg, out_deg, emergence_ratio))
    
    emerging_themes.sort(key=lambda x: x[3], reverse=True)
    evolution_analysis['emerging_themes'] = emerging_themes[:10]
    
    # 3. 识别桥梁主题（高中介中心性）- 连接不同主题群落
    bridge_themes = sorted(metrics['betweenness_centrality'].items(), 
                          key=lambda x: x[1], reverse=True)[:10]
    evolution_analysis['bridge_themes'] = bridge_themes
    
    # 4. 识别核心主题（综合指标）
    composite_scores = {}
    for node in G.nodes():
        # 综合评分公式（可调整权重）
        score = (metrics['pagerank'][node] * 0.3 +
                metrics['betweenness_centrality'][node] * 0.3 +
                metrics['degree_centrality'][node] * 0.2 +
                metrics['eigenvector_centrality'][node] * 0.2)
        composite_scores[node] = score
    
    core_themes = sorted(composite_scores.items(), key=lambda x: x[1], reverse=True)[:10]
    evolution_analysis['core_themes'] = core_themes
    
    return evolution_analysis

def visualize_network_with_metrics(G, metrics, figsize=(20, 16), save_path=None, dpi=300, 
                                  layout_algorithm='barnesHut', show_labels=True, 
                                  notebook=True, height="800px", width="100%"):
    """
    使用PyVis实现交互式网络可视化 - 修复版
    核心优化：
    1. 自动修复保存路径（强制.html扩展名）
    2. 布局设置仅执行1次，优先使用字典方式（避免'set'属性错误）
    3. 节点大小：归一化 + 幂函数(0.25) + 动态范围[30, 300]（差异显著增强）
    4. 层级布局自动关闭物理引擎
    5. 完善错误处理与用户提示
    
    参数说明同原函数
    """
    import numpy as np
    import networkx as nx
    import os
    import json
    from pyvis.network import Network
    from textwrap import fill
    
    # ==================== 1. 路径预处理（关键修复） ====================
    if save_path:
        # 确保是.html文件（用户可能误传目录）
        if not save_path.lower().endswith('.html'):
            save_path = os.path.join(save_path.rstrip('/\\'), 'network_visualization.html')
            print(f"⚠️ 路径修正：自动添加文件名 → {save_path}")
        # 创建目录
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        # 二次校验扩展名（防止PyVis报invalid file type）
        if not save_path.lower().endswith('.html'):
            raise ValueError(f"❌ 保存路径必须是.html文件！当前路径: {save_path}")
    
    # ==================== 2. 筛选节点（保留前500） ====================
    if G.number_of_nodes() > 300:
        degrees = dict(G.degree())
        top_300_nodes = sorted(degrees.keys(), key=lambda x: degrees[x], reverse=True)[:300]
        G_filtered = G.subgraph(top_300_nodes)
        print(f"✅ 网络已筛选：{G.number_of_nodes()}节点 → {G_filtered.number_of_nodes()}节点")
    else:
        G_filtered = G
        print(f"ℹ️ 网络节点数({G.number_of_nodes()}) ≤ 300，使用完整网络")
    
    # 筛选后的指标
    metrics_filtered = {}
    for key, value_dict in metrics.items():
        if isinstance(value_dict, dict):
            metrics_filtered[key] = {node: value_dict[node] for node in G_filtered.nodes() if node in value_dict}
        else:
            metrics_filtered[key] = value_dict
    
    # ==================== 3. 创建PyVis网络对象 ====================
    net = Network(
        height=height,
        width=width,
        notebook=notebook,
        directed=G.is_directed(),
        bgcolor="#ffffff",
        font_color="#333333"
    )
    
    # ==================== 4. 布局设置（仅1次！字典优先） ====================
    layout_options = {
        "physics": {
            "enabled": True,
            "stabilization": {"iterations": 100},
            "minVelocity": 0.75
        }
    }
    
    if layout_algorithm == 'hierarchical':
        layout_options["layout"] = {
            "hierarchical": {
                "enabled": True,
                "levelSeparation": 150,
                "nodeSpacing": 100,
                "direction": "UD",
                "sortMethod": "hubsize"
            }
        }
        layout_options["physics"]["enabled"] = False  # 层级布局必须关闭物理引擎
        print("⚙️ 布局：层级布局 (hierarchical)")
    elif layout_algorithm == 'barnes_hut':
        layout_options["physics"]["barnesHut"] = {
            "gravitationalConstant": -8000,
            "centralGravity": 0.3,
            "springLength": 95,
            "damping": 0.09
        }
        layout_options["physics"]["solver"] = "barnesHut"
        print("⚙️ 布局：Barnes-Hut (barnes_hut)")
    else:  # forceAtlas2 (默认)
        layout_options["physics"]["forceAtlas2Based"] = {
            "gravitationalConstant": -50,
            "centralGravity": 0.01,
            "springLength": 100,
            "damping": 0.4
        }
        layout_options["physics"]["solver"] = "forceAtlas2Based"
        print("⚙️ 布局：ForceAtlas2 (force)")
    
    # 安全设置布局（优先字典，失败则JSON字符串）
    try:
        net.set_options(layout_options)  # PyVis ≥0.3.0 原生支持字典
    except Exception as e:
        print(f"⚠️ 布局设置回退: {e}，尝试JSON字符串...")
        try:
            net.set_options(json.dumps(layout_options))
        except Exception as e2:
            print(f"⚠️ 仍失败，使用PyVis默认物理引擎: {e2}")
    
    # ==================== 5. 计算节点属性（关键优化：节点大小） ====================
    nodes = list(G_filtered.nodes())
    
    # PageRank → 节点大小（归一化 + 幂函数拉伸 + 扩大动态范围）
    pagerank_values = [metrics_filtered['pagerank'].get(node, 0) for node in nodes]
    if max(pagerank_values) > min(pagerank_values):
        pr_arr = np.array(pagerank_values)
        pr_norm = (pr_arr - pr_arr.min()) / (pr_arr.max() - pr_arr.min() + 1e-9)  # 防除零
        # 核心优化：指数0.25显著放大差异，范围[30, 300]（原[20,100]）
        node_sizes = (20 + 170 * (pr_norm ** 0.25)).astype(int).tolist()
        print(f"📊 节点大小范围: {min(node_sizes)} ～ {max(node_sizes)} (幂指数=0.25)")
    else:
        node_sizes = [60] * len(nodes)
        print("⚠️ PageRank无差异，所有节点统一大小=60")
    
    # 介数中心性 → 节点颜色
    betweenness_values = [metrics_filtered['betweenness_centrality'].get(node, 0) for node in nodes]
    betweenness_min = min(betweenness_values) if betweenness_values else 0
    betweenness_max = max(betweenness_values) if betweenness_values else 1
    
    def get_color_based_on_betweenness(value, min_val, max_val):
        """橙(低) → 白(中) → 蓝(高) 渐变"""
        if max_val <= min_val:
            return "#FF8C00"
        norm = (value - min_val) / (max_val - min_val + 1e-9)
        # 橙(#FF8C00) → 白(#FFFFFF) → 蓝(#1E90FF)
        if norm < 0.5:
            r = 255
            g = int(140 + (255 - 140) * norm * 2)
            b = int(0 + (255 - 0) * norm * 2)
        else:
            adj = (norm - 0.5) * 2
            r = int(255 * (1 - adj))
            g = int(255 * (1 - adj * 0.6))  # 保留部分绿色通道
            b = int(255 * adj)
        return f"#{r:02x}{g:02x}{b:02x}"
    
    # ==================== 6. 添加节点（字体=节点直径18% + 强化描边） ====================
    # 预计算关键阈值与范围
    pagerank_threshold = np.percentile(pagerank_values, 80) if pagerank_values else 0
    min_pr = min(pagerank_values) if pagerank_values else 0
    max_pr = max(pagerank_values) if pagerank_values else 1
    
    print(f"🔤 标签策略：仅PageRank前20%节点显示标签（阈值={pagerank_threshold:.6f}）")
    print(f"🎨 颜色方案：PageRank高→深蓝 | 低→浅蓝")
    print(f"✏️  核心修复：字体 = 节点直径(2*size) × 18% | 范围[22, 100]px | 3px白描边")
    
    for i, node in enumerate(nodes):
        node_id = str(node)
        pagerank = pagerank_values[i]
        size = node_sizes[i]  # PyVis中size=半径！
        
        # ===== 节点颜色：PageRank深蓝→浅蓝渐变 =====
        if max_pr > min_pr:
            norm_pr = (pagerank - min_pr) / (max_pr - min_pr + 1e-9)
            color_ratio = 1 - norm_pr
            r = int(135 * color_ratio)
            g = int(206 * color_ratio)
            b = int(139 + 96 * color_ratio)
            color = f"#{r:02x}{g:02x}{b:02x}"
        else:
            color = "#4169E1"
        
        # ===== 核心修复：字体大小 = 节点直径 × 18%（科学比例）=====
        label = None
        font_config = {'face': 'Arial', 'size': 14}
        
        if show_labels and pagerank >= pagerank_threshold:
            node_str = str(node)
            # 超大字体需极紧凑换行（4-5字符/行）
            label = fill(node_str, width=4) if len(node_str) > 4 else node_str
            
            # ✅ 关键修复：基于实际绘制直径计算（size=半径 → 直径=2*size）
            node_diameter = 2 * size  # 真实渲染直径（像素）
            font_size = int(node_diameter * 0.18)  # 18%比例：视觉黄金比例
            
            # 严格限制PyVis有效范围（12-100px），小节点保底22px
            font_size = max(22, min(100, font_size))
            
            # ✅ 强化描边：3px白边应对超大字体
            font_config = {
                'size': font_size,
                'face': 'Arial',
                'bold': True,
                'color': '#000000',
                'strokeWidth': 3,        # 3像素描边（字体越大描边越需加粗）
                'strokeColor': '#ffffff',
                'align': 'center'
            }
        
        # 悬停标题
        betweenness = metrics_filtered['betweenness_centrality'].get(node, 0)
        title = (f"节点: {node}<br>"
                 f"PageRank: {pagerank:.6f} {'⭐' if pagerank >= pagerank_threshold else ''}<br>"
                 f"介数中心性: {betweenness:.6f}<br>"
                 f"度: {G_filtered.degree(node)}<br>"
                 )  # 调试信息
        
        net.add_node(
            node_id,
            label=label,
            title=title,
            size=size,
            color=color,
            borderWidth=2.5,
            borderColor='#ffffff',
            font=font_config
        )
    # ==================== 7. 添加边（仅显示权重大于10的边） ====================
    # 筛选权重大于10的边
    heavy_edges = [(u, v, data) for u, v, data in G_filtered.edges(data=True) 
                   if data.get('weight', 0) > 10]
    print(f"🔗 共筛选出 {len(heavy_edges)} 条权重大于10的边（总边数: {G_filtered.number_of_edges()}）")
    
    if heavy_edges:
        # 仅对筛选后的边计算归一化宽度（避免受小权重边干扰）
        heavy_weights = [data.get('weight', 1.0) for _, _, data in heavy_edges]
        weight_min = min(heavy_weights)
        weight_max = max(heavy_weights)
        
        for u, v, data in heavy_edges:
            weight = data.get('weight', 1.0)
            # 归一化宽度（仅基于heavy_edges范围）
            if weight_max > weight_min:
                norm_w = (weight - weight_min) / (weight_max - weight_min + 1e-9)
                width = 1.0 + norm_w * 6.0  # 范围[1.0, 7.0]，突出权重差异
            else:
                width = 3.5  # 所有heavy边权重相同
            
            # 核心修改：仅添加权重大于100的边，透明度60%（alpha=0.6）
            net.add_edge(
                str(u), str(v),
                width=width,
                color='rgba(100, 100, 100, 0.6)',  # 灰色 + 60%透明度
                title=f"权重: {weight:.0f}"  # 整数显示更清晰
            )
        print(f"✅ 已添加 {len(heavy_edges)} 条边（宽度范围: {1.0:.1f}～{7.0:.1f}）")
    else:
        print("⚠️ 无权重大于100的边，网络中将不显示任何连接线")
    
    # ==================== 8. 保存与返回 ====================
    if save_path:
        try:
            net.save_graph(save_path)
            print(f"✅ 交互式网络图已成功保存至:\n   {os.path.abspath(save_path)}")
            print(f"💡 提示：用浏览器打开该HTML文件查看交互式图表")
        except Exception as e:
            error_msg = f"❌ 保存失败: {type(e).__name__}: {str(e)}"
            print(error_msg)
            raise RuntimeError(error_msg) from e
    
    # 返回结果
    if notebook:
        return net
    else:
        if save_path:
            print(f"\n📌 请用浏览器打开: {save_path}")
        return net, G_filtered, metrics_filtered


def save_network_statistics(G, metrics, save_path):
    """
    保存网络统计信息到文本文件
    """
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("关键词引文网络统计信息\n")
        f.write("=" * 50 + "\n")
        f.write(f"节点数量: {G.number_of_nodes()}\n")
        f.write(f"边数量: {G.number_of_edges()}\n")
        f.write(f"网络密度: {nx.density(G):.4f}\n\n")
        
        f.write("节点中心性指标排名 (前10):\n")
        f.write("-" * 30 + "\n")
        
        # PageRank排名
        f.write("\n1. PageRank排名:\n")
        pagerank_sorted = sorted(metrics['pagerank'].items(), 
                               key=lambda x: x[1], reverse=True)[:10]
        for i, (node, value) in enumerate(pagerank_sorted, 1):
            f.write(f"   {i:2d}. {node}: {value:.4f}\n")
        
        # 介数中心性排名
        f.write("\n2. 介数中心性排名:\n")
        betweenness_sorted = sorted(metrics['betweenness_centrality'].items(), 
                                  key=lambda x: x[1], reverse=True)[:10]
        for i, (node, value) in enumerate(betweenness_sorted, 1):
            f.write(f"   {i:2d}. {node}: {value:.4f}\n")
        
        # 度中心性排名
        f.write("\n3. 度中心性排名:\n")
        degree_sorted = sorted(metrics['degree_centrality'].items(), 
                             key=lambda x: x[1], reverse=True)[:10]
        for i, (node, value) in enumerate(degree_sorted, 1):
            f.write(f"   {i:2d}. {node}: {value:.4f}\n")

def create_comprehensive_visualization(G, metrics, base_save_path, dpi=300):
    """
    创建综合可视化，包括不同布局的多个图片
    """
    # 移除文件扩展名获取基础路径
    base_name = os.path.splitext(base_save_path)[0]
    
    # 1. 使用spring布局的可视化
    print("生成spring布局可视化...")
    visualize_network_with_metrics(G, metrics, 
                                  save_path=f"{base_name}_spring.png",
                                  dpi=dpi,
                                  layout_algorithm='spring')
    
    # 2. 使用圆形布局的可视化（适用于小规模网络）
    if G.number_of_nodes() <= 50:
        print("生成圆形布局可视化...")
        visualize_network_with_metrics(G, metrics,
                                      save_path=f"{base_name}_circular.png",
                                      dpi=dpi,
                                      layout_algorithm='circular')
    
    # 3. 保存统计信息
    print("保存网络统计信息...")
    save_network_statistics(G, metrics, f"{base_name}_statistics.txt")
    
    # 4. 创建简化版可视化（不显示标签，适用于大型网络）
    if G.number_of_nodes() > 30:
        print("生成简化版可视化...")
        visualize_network_with_metrics(G, metrics,
                                      save_path=f"{base_name}_simple.png",
                                      dpi=dpi,
                                      show_labels=False)

def generate_comprehensive_report(G, metrics, key_themes, evolution_analysis):
    """
    生成综合分析报告[7,8](@ref)
    """
    print("=" * 80)
    print("关键词引文网络综合分析报告")
    print("=" * 80)
    
    print(f"\n1. 网络基本统计信息")
    print(f"   节点数量: {G.number_of_nodes()}")
    print(f"   边数量: {G.number_of_edges()}")
    print(f"   网络密度: {nx.density(G):.4f}")
    
    # 修复：检查图的连通性后再计算直径
    if G.is_directed():
        # 对于有向图，检查弱连通性
        if nx.is_weakly_connected(G):
            # 计算弱连通情况下的直径（转换为无向图）
            undirected_G = G.to_undirected()
            if nx.is_connected(undirected_G):
                print(f"   网络直径（基于弱连通）: {nx.diameter(undirected_G)}")
            else:
                print("   网络不连通，无法计算直径")
        else:
            print("   网络不是弱连通，无法计算直径")
            
        # 强连通分量分析
        sccs = list(nx.strongly_connected_components(G))
        largest_scc = max(sccs, key=len)
        print(f"   强连通分量数量: {len(sccs)}")
        print(f"   最大强连通分量包含节点数: {len(largest_scc)}")
        
    else:
        # 对于无向图
        if nx.is_connected(G):
            print(f"   网络直径: {nx.diameter(G)}")
        else:
            print("   网络不连通，无法计算直径")
    
    print(f"\n2. 关键主题识别")
    
    for indicator_name, themes in key_themes.items():
        print(f"\n   {indicator_name}:")
        for i, (theme, value) in enumerate(themes[:5], 1):
            print(f"     {i}. {theme}: {value:.4f}")
    
    print(f"\n3. 主题演化规律分析")
    
    print(f"\n   基础性主题 (被广泛引用的核心主题):")
    for i, (theme, in_deg, out_deg, ratio) in enumerate(evolution_analysis['foundation_themes'][:5], 1):
        print(f"     {i}. {theme} (被引: {in_deg}, 引用: {out_deg}, 比率: {ratio:.3f})")
    
    print(f"\n   新兴主题 (广泛引用其他主题):")
    for i, (theme, in_deg, out_deg, ratio) in enumerate(evolution_analysis['emerging_themes'][:5], 1):
        print(f"     {i}. {theme} (被引: {in_deg}, 引用: {out_deg}, 比率: {ratio:.3f})")
    
    print(f"\n   桥梁主题 (连接不同群落):")
    for i, (theme, value) in enumerate(evolution_analysis['bridge_themes'][:5], 1):
        print(f"     {i}. {theme}: {value:.4f}")
    
    print(f"\n   综合核心主题:")
    for i, (theme, value) in enumerate(evolution_analysis['core_themes'][:5], 1):
        print(f"     {i}. {theme}: {value:.4f}")
    
    # 生成主题演化建议
    print(f"\n4. 主题演化趋势建议")
    
    if evolution_analysis['emerging_themes']:
        emerging_theme = evolution_analysis['emerging_themes'][0][0]
        print(f"   • 重点关注新兴主题 '{emerging_theme}'，可能代表新的研究方向")
    
    if evolution_analysis['foundation_themes']:
        foundation_theme = evolution_analysis['foundation_themes'][0][0]
        print(f"   • 基础主题 '{foundation_theme}' 是该领域的知识基础，应深入掌握")
    
    if evolution_analysis['bridge_themes']:
        bridge_theme = evolution_analysis['bridge_themes'][0][0]
        print(f"   • 桥梁主题 '{bridge_theme}' 连接不同研究领域，具有创新潜力")

def export_metrics_to_dataframe(G, metrics, key_themes, evolution_analysis):
    """
    将指标导出为DataFrame，便于进一步分析
    """
    data = []
    for node in G.nodes():
        node_data = {
            '主题': node,
            '入度': metrics['in_degree'][node],
            '出度': metrics['out_degree'][node],
            '总度': metrics['degree'][node],
            '加权入度': metrics['weighted_in_degree'][node],
            '加权出度': metrics['weighted_out_degree'][node],
            '入度中心性': metrics['in_degree_centrality'][node],
            '出度中心性': metrics['out_degree_centrality'][node],
            '度中心性': metrics['degree_centrality'][node],
            '介数中心性': metrics['betweenness_centrality'][node],
            '接近中心性': metrics['closeness_centrality'][node],
            '特征向量中心性': metrics['eigenvector_centrality'][node],
            'PageRank': metrics['pagerank'][node]
        }
        data.append(node_data)
    
    df_metrics = pd.DataFrame(data)
    return df_metrics

# 主执行函数
def main_analysis(df, source_col='source_kw', target_col='target_kw', photo_path="", 
                 separator=';', pruning_method=None, pruning_alpha=0.5):
    """
    主分析函数（增加剪枝功能）
    """
    print("开始构建引文网络...")
    G_original = build_citation_network(df, source_col, target_col, separator)
    
    # 应用剪枝
    if pruning_method:
        G = build_citation_network(df, source_col, target_col, separator, 
                               pruning_method, pruning_alpha)
        # 分析剪枝效果
        pruning_stats = analyze_pruning_effect(G_original, G)
    else:
        G = G_original
        print("未应用剪枝算法")
    
    print("计算网络指标...")
    metrics = calculate_network_metrics(G)
    
    print("识别关键主题...")
    key_themes = identify_key_themes(metrics)
    
    print("分析演化规律...")
    evolution_analysis = analyze_evolution_patterns(G, metrics)
    
    print("生成分析报告...")
    generate_comprehensive_report(G, metrics, key_themes, evolution_analysis)
    
    print("导出指标数据...")
    df_metrics = export_metrics_to_dataframe(G, metrics, key_themes, evolution_analysis)
    
    return G, metrics, key_themes, evolution_analysis, df_metrics

# 示例使用
if __name__ == "__main__":
    # 创建示例数据
    
    df = pd.read_excel("D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/cited_filtered_data20260129_top10_cited.xlsx")

    df
    print("原始数据:")
    print(df)
    print("\n" + "="*60 + "\n")
    
    # 执行完整分析
    G, metrics, key_themes, evolution_analysis, df_metrics = main_analysis(df[['source_kw','target_kw']],photo_path = 'D:/research/2025/LLM赋能KG/文献数据/wos/citespace/photo' )
    

    df_metrics.to_excel("D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/kwfromab_metrics_20260202.xlsx", index=False)
    # 显示前10个主题的指标
   
    net, G_filtered, metrics_filtered = visualize_network_with_metrics(G, metrics, save_path="D:/research/2025/LLM赋能KG/文献数据/wos/citespace/photo/net.html",layout_algorithm='force',show_labels=True, notebook=False)   
    
    print("\n前10个主题的详细指标:")
    print(df_metrics.head(10).round(4))
    
    # 先将分号分隔的字符串转换为列表
    df['source_kw'] = df['source_kw'].str.split(';')
    df['target_kw'] = df['target_kw'].str.split(';')

    # 使用explode()将列表拆分成多行
    df_exploded = df.explode('source_kw').explode('target_kw')

    # 重置索引
    df_exploded = df_exploded.reset_index(drop=True)
    
    df_exploded['source_kw'] = df_exploded['source_kw'].str.strip()
    df_exploded['target_kw'] = df_exploded['target_kw'].str.strip()
    
    df_exploded
    agg_result = df_exploded.groupby(['source_kw', 'target_kw']).size().reset_index(name='count')
    print("\n使用count()方法的结果:")
    print(agg_result)
    
    agg_result['count_normalized'] = (agg_result['count'] - agg_result['count'].mean()) / agg_result['count'].std()
    agg_result.to_excel("D:/research/2025/LLM赋能KG/文献数据/wos/数据清洗/kw_weight_20260202.xlsx", index=False)
    