import torch
import numpy as np
from self_tools.cluster_eval import compare_clustering_methods
from self_tools.data_tools import load_data
import argparse
import os
import glob
from tqdm import tqdm
from module.gtc import GTC
import json
import datetime

def load_model_config(model_path):
    """从模型文件名中解析数据集和实验ID"""
    filename = os.path.basename(model_path)
    parts = filename.split('_')
    dataset = parts[1]
    exp_id = parts[2].split('.')[0]
    return dataset, exp_id

def get_latest_model(dataset):
    """获取指定数据集编号最大的模型文件"""
    pattern = f'../data/GTC_{dataset}_*.pkl'
    model_files = glob.glob(pattern)
    if not model_files:
        return None
    
    # 提取文件编号并按编号排序
    model_files_with_nums = []
    for file in model_files:
        filename = os.path.basename(file)
        parts = filename.split('_')
        try:
            exp_id = int(parts[2].split('.')[0])
            model_files_with_nums.append((file, exp_id))
        except (IndexError, ValueError):
            continue
    
    # 按编号从大到小排序
    model_files_with_nums.sort(key=lambda x: x[1], reverse=True)
    
    if not model_files_with_nums:
        return None
    
    latest_file, exp_id = model_files_with_nums[0]
    print(f"选择编号最大的文件: {latest_file} (编号: {exp_id})")
    
    return latest_file

def check_model_compatibility(model, state_dict):
    """检查模型参数是否兼容"""
    model_keys = set(model.state_dict().keys())
    state_dict_keys = set(state_dict.keys())
    
    # 检查缺失的键
    missing_keys = model_keys - state_dict_keys
    if missing_keys:
        print(f"警告: 模型缺少以下参数: {missing_keys}")
        return False
    
    # 检查多余的键
    unexpected_keys = state_dict_keys - model_keys
    if unexpected_keys:
        print(f"警告: 模型包含以下多余参数: {unexpected_keys}")
        return False
    
    # 检查维度是否匹配
    for key in model_keys:
        if key in state_dict:
            if model.state_dict()[key].shape != state_dict[key].shape:
                print(f"警告: 参数 {key} 的维度不匹配")
                print(f"模型维度: {model.state_dict()[key].shape}")
                print(f"状态字典维度: {state_dict[key].shape}")
                return False
    
    return True

def get_dataset_params(dataset):
    """根据数据集返回对应的参数配置"""
    if dataset == "dblp":
        return {
            'hidden_dim': 64,
            'feat_drop': 0.4,
            'tau': 0.9,
            'lam': 0.1,
            't_pe_dim': 45,
            't_n_layers': 5,
            't_n_heads': 3,
            't_dropout': 0.1,
            't_attention_dropout': 0.1,
            'gnn_branch_layer_num': 3
        }
    elif dataset == "freebase":
        return {
            'hidden_dim': 64,
            'feat_drop': 0.6,
            'tau': 0.5,
            'lam': 0.7,
            't_pe_dim': 20,
            't_n_layers': 1,
            't_n_heads': 2,
            't_dropout': 0.1,
            't_attention_dropout': 0.7,
            'gnn_branch_layer_num': 4
        }
    elif dataset == "acm":
        return {
            'hidden_dim': 64,
            'feat_drop': 0.2,
            'tau': 0.7,
            'lam': 0.4,
            't_pe_dim': 40,
            't_n_layers': 6,
            't_n_heads': 6,
            't_dropout': 0.1,
            't_attention_dropout': 0.1,
            'gnn_branch_layer_num': 2
        }
    else:
        raise ValueError(f"不支持的数据集: {dataset}")

def test_clustering(args):
    """
    测试模型pkl文件的聚类性能
    
    Args:
        args: 命令行参数
    """
    # 获取数据集对应的参数
    dataset_params = get_dataset_params(args.dataset)
    
    # 获取模型文件
    if args.model_path:
        model_files = [args.model_path]
    elif args.latest:
        latest_model = get_latest_model(args.dataset)
        if latest_model is None:
            raise FileNotFoundError(f"未找到数据集 {args.dataset} 的模型文件")
        model_files = [latest_model]
        print(f"使用最新的模型文件: {latest_model}")
    else:
        pattern = f'../data/GTC_{args.dataset}_*.pkl' if args.exp_id is None else f'../data/GTC_{args.dataset}_{args.exp_id}.pkl'
        model_files = glob.glob(pattern)
    
    if not model_files:
        raise FileNotFoundError(f"未找到匹配的模型文件")
    
    # 加载数据
    dgl_graph, category, all_node_idx, train_idx_list, val_idx_list, test_idx_list, \
    h_dict, labels, P, num_classes, pos = load_data(
        data_name=args.dataset, 
        data_dir='../data/', 
        t_hops=args.t_hops,
        cache_sub_dir='cache-opensource'
    )
    
    # 获取节点特征
    fea_evalue = dgl_graph.nodes[category].data['multi_hop_feature']
    if torch.cuda.is_available() and args.device > -1:
        fea_evalue = fea_evalue.cuda()
    
    # 创建结果保存目录
    if args.output_dir:
        save_dir = args.output_dir
    else:
        save_dir = f'../results/clustering/{args.dataset}'
        
    if args.with_timestamp:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = f'{save_dir}_{timestamp}'
        
    os.makedirs(save_dir, exist_ok=True)
    
    # 批量处理模型文件
    all_results = {}
    
    for model_path in tqdm(model_files, desc="处理模型文件"):
        dataset, exp_id = load_model_config(model_path)
        
        # 使用数据集特定的参数创建模型
        model = GTC(
            hidden_dim=dataset_params['hidden_dim'],
            feats_dim_list=[h_dict[key].shape[-1] for key in h_dict.keys()],
            feat_drop=dataset_params['feat_drop'],
            P=P,
            tau=dataset_params['tau'],
            lam=dataset_params['lam'],
            t_hops=args.t_hops,
            t_n_class=num_classes,
            t_input_dim=h_dict[category].shape[1],
            t_pe_dim=dataset_params['t_pe_dim'],
            t_n_layers=dataset_params['t_n_layers'],
            t_num_heads=dataset_params['t_n_heads'],
            t_dropout_rate=dataset_params['t_dropout'],
            t_attention_dropout_rate=dataset_params['t_attention_dropout'],
            rel_names=dgl_graph.etypes,
            category=category,
            gnn_branch_layer_num=dataset_params['gnn_branch_layer_num']
        )
        
        # 加载模型状态字典
        state_dict = torch.load(model_path)
        
        # 检查模型兼容性
        if not check_model_compatibility(model, state_dict):
            print(f"警告: 模型 {model_path} 的参数不匹配，跳过此模型")
            continue
        
        # 加载状态字典
        model.load_state_dict(state_dict, strict=False)  # 使用strict=False允许部分加载
        model.eval()
        
        if torch.cuda.is_available() and args.device > -1:
            model = model.cuda()
        
        # 获取节点嵌入
        with torch.no_grad():
            embeddings = model.get_embeds(multi_hop_features=fea_evalue.permute(1, 0, 2, 3))
        
        # 设置保存路径
        if args.output_prefix:
            save_path = os.path.join(save_dir, f'{args.output_prefix}_exp_{exp_id}')
        else:
            save_path = os.path.join(save_dir, f'exp_{exp_id}')
        
        # 比较不同聚类方法
        results = compare_clustering_methods(
            emb=embeddings,
            labels=labels,
            num_classes=num_classes,
            device=torch.device(f"cuda:{args.device}" if torch.cuda.is_available() and args.device > -1 else "cpu"),
            save_path=save_path,
            methods=args.clustering_methods
        )
        
        all_results[exp_id] = results
    
    # 打印并保存汇总结果
    summary_filename = f'{args.output_prefix}_summary.txt' if args.output_prefix else 'summary.txt'
    
    print(f"\n数据集 {args.dataset} 的聚类评估结果汇总:")
    with open(os.path.join(save_dir, summary_filename), 'w') as f:
        # 添加评估信息头
        header = f"评估时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        header += f"数据集: {args.dataset}\n"
        if args.exp_id:
            header += f"实验ID: {args.exp_id}\n"
        header += f"T-hops: {args.t_hops}\n"
        header += f"设备: {'GPU:'+str(args.device) if torch.cuda.is_available() and args.device > -1 else 'CPU'}\n"
        header += "-" * 50 + "\n"
        
        f.write(header)
        print(header)
        
        for exp_id, results in all_results.items():
            print(f"\n实验 {exp_id}:")
            f.write(f"\n实验 {exp_id}:\n")
            for method, metrics in results.items():
                print(f"{method.upper()}:")
                print(f"  NMI: {metrics['nmi']:.4f}")
                print(f"  ARI: {metrics['ari']:.4f}")
                f.write(f"{method.upper()}:\n")
                f.write(f"  NMI: {metrics['nmi']:.4f}\n")
                f.write(f"  ARI: {metrics['ari']:.4f}\n")
    
    # 计算并打印平均结果
    if len(all_results) > 1:
        print("\n平均结果:")
        with open(os.path.join(save_dir, summary_filename), 'a') as f:
            f.write("\n平均结果:\n")
            for method in results.keys():
                avg_nmi = np.mean([all_results[exp_id][method]['nmi'] for exp_id in all_results])
                avg_ari = np.mean([all_results[exp_id][method]['ari'] for exp_id in all_results])
                std_nmi = np.std([all_results[exp_id][method]['nmi'] for exp_id in all_results])
                std_ari = np.std([all_results[exp_id][method]['ari'] for exp_id in all_results])
                
                print(f"{method.upper()}:")
                print(f"  NMI: {avg_nmi:.4f} ± {std_nmi:.4f}")
                print(f"  ARI: {avg_ari:.4f} ± {std_ari:.4f}")
                f.write(f"{method.upper()}:\n")
                f.write(f"  NMI: {avg_nmi:.4f} ± {std_nmi:.4f}\n")
                f.write(f"  ARI: {avg_ari:.4f} ± {std_ari:.4f}\n")
    
    print(f"\n评估结果已保存到: {os.path.join(save_dir, summary_filename)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='测试模型聚类性能')
    parser.add_argument('--dataset', type=str, default='dblp', help='数据集名称')
    parser.add_argument('--device', type=int, default=0, help='GPU设备号')
    parser.add_argument('--t_hops', type=int, default=3, help='Transformer的跳数')
    parser.add_argument('--exp_id', type=str, default=None, help='实验ID，如不指定则处理所有实验')
    parser.add_argument('--model_path', type=str, default=None, help='指定模型文件路径')
    parser.add_argument('--latest', action='store_true', help='使用最新的模型文件')
    # 新增参数
    parser.add_argument('--output_dir', type=str, default=None, help='输出目录路径')
    parser.add_argument('--output_prefix', type=str, default=None, help='输出文件前缀')
    parser.add_argument('--with_timestamp', action='store_true', help='在输出目录中添加时间戳')
    parser.add_argument('--clustering_methods', type=str, nargs='+', default=['kmeans', 'spectral', 'agglomerative'], 
                     choices=['kmeans', 'spectral', 'agglomerative'], help='要使用的聚类方法')
    
    args = parser.parse_args()
    test_clustering(args) 