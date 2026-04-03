import numpy as np
import torch
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from sklearn.cluster import KMeans, SpectralClustering, AgglomerativeClustering
from sklearn.preprocessing import normalize
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import seaborn as sns
import os

def evaluate_clustering(emb, labels, num_classes, device, method='kmeans', save_path=None):
    """
    评估节点聚类的NMI和ARI指标,支持多种聚类算法
    
    Args:
        emb: torch.Tensor [num_nodes, hidden_dim]
            节点的嵌入表示
        labels: torch.Tensor [num_nodes, num_classes]
            节点的真实标签(one-hot编码)
        num_classes: int
            类别数量
        device: torch.device
            计算设备
        method: str
            聚类方法,可选 'kmeans', 'spectral', 'agglomerative'
        save_path: str
            可视化结果保存路径,如果为None则不保存
            
    Returns:
        results: dict
            包含NMI和ARI的字典
    """
    # 将嵌入和标签移到CPU
    emb = emb.cpu().numpy()
    # 将one-hot编码转换为类别索引
    true_labels = torch.argmax(labels, dim=1).cpu().numpy()
    
    # 归一化嵌入
    emb = normalize(emb, norm='l2', axis=1)
    
    # 根据选择的方法进行聚类
    if method == 'kmeans':
        clusterer = KMeans(n_clusters=num_classes, random_state=42)
    elif method == 'spectral':
        clusterer = SpectralClustering(n_clusters=num_classes, random_state=42)
    elif method == 'agglomerative':
        clusterer = AgglomerativeClustering(n_clusters=num_classes)
    else:
        raise ValueError(f"不支持的聚类方法: {method}")
    
    pred_labels = clusterer.fit_predict(emb)
    
    # 计算评估指标
    nmi = normalized_mutual_info_score(true_labels, pred_labels)
    ari = adjusted_rand_score(true_labels, pred_labels)
    
    # 保存可视化结果
    if save_path is not None:
        visualize_clustering(emb, true_labels, pred_labels, save_path)
    
    return {
        'nmi': nmi,
        'ari': ari,
        'pred_labels': pred_labels
    }

def visualize_clustering(emb, true_labels, pred_labels, save_path):
    """
    使用t-SNE降维并可视化聚类结果
    
    Args:
        emb: np.ndarray [num_nodes, hidden_dim]
            节点嵌入
        true_labels: np.ndarray [num_nodes]
            真实标签
        pred_labels: np.ndarray [num_nodes]
            预测标签
        save_path: str
            保存路径
    """
    # 创建保存目录
    os.makedirs(save_path, exist_ok=True)
    
    # t-SNE降维
    tsne = TSNE(n_components=2, random_state=42)
    emb_2d = tsne.fit_transform(emb)
    
    # 绘制真实标签分布
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    sns.scatterplot(x=emb_2d[:, 0], y=emb_2d[:, 1], hue=true_labels, palette='deep')
    plt.title('True Labels Distribution')
    
    # 绘制预测标签分布
    plt.subplot(1, 2, 2)
    sns.scatterplot(x=emb_2d[:, 0], y=emb_2d[:, 1], hue=pred_labels, palette='deep')
    plt.title('Predicted Labels Distribution')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'clustering_visualization.png'))
    plt.close()

def compare_clustering_methods(emb, labels, num_classes, device, save_path=None, methods=None):
    """
    比较不同聚类方法的性能
    
    Args:
        emb: torch.Tensor [num_nodes, hidden_dim]
            节点嵌入
        labels: torch.Tensor [num_nodes, num_classes]
            节点标签
        num_classes: int
            类别数量
        device: torch.device
            计算设备
        save_path: str
            结果保存路径
        methods: List[str]
            要评估的聚类方法列表，默认为['kmeans', 'spectral', 'agglomerative']
            
    Returns:
        results: dict
            各方法的评估结果
    """
    if methods is None:
        methods = ['kmeans', 'spectral', 'agglomerative']
    
    results = {}
    
    for method in methods:
        method_save_path = os.path.join(save_path, method) if save_path else None
        results[method] = evaluate_clustering(emb, labels, num_classes, device, 
                                           method=method, save_path=method_save_path)
    
    # 打印比较结果
    print("\n聚类方法比较结果:")
    print("-" * 50)
    print(f"{'Method':<15} {'NMI':<10} {'ARI':<10}")
    print("-" * 50)
    for method, metrics in results.items():
        print(f"{method:<15} {metrics['nmi']:.4f}    {metrics['ari']:.4f}")
    print("-" * 50)
    
    return results 