#!/usr/bin/env python 
# -*- coding: utf-8 -*- 
# @Time : 2023/3/21 15:20
# @Site :
# @File : main.py
# @Software: PyCharm
import os
import sys
import tempfile
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch.nn.functional as F

# 设置临时目录
project_tmp = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tmp')
if not os.path.exists(project_tmp):
    os.makedirs(project_tmp)
tempfile.tempdir = project_tmp

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# # BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# print(BASE_DIR)
# sys.path.append(BASE_DIR)
import sys
import os
curPath = os.path.abspath(os.path.dirname(__file__))
rootPath = os.path.split(curPath)[0]
sys.path.append(rootPath)
import numpy
import numpy as np
import torch
from dgl.dataloading import DataLoader
from dgl.dataloading import NeighborSampler
from module import GTC
import datetime
import random
from self_tools.data_tools import load_data, get_batch_pos
from self_tools.evaluate import evaluate_for_test, evaluate_for_train
from self_tools.params import set_params

args = set_params()
if torch.cuda.is_available() and args.device > -1:
    device = torch.device("cuda:0")
    torch.cuda.set_device(args.device)
else:
    device = torch.device("cpu")

## name of intermediate document ##

own_str = args.dataset
exp_num = 10


def make(config, dgl_graph, feats_dim_list, P, h_dict, category, all_node_idx,
         num_classes, mini_batch_flag=True):
    """
    the fuction of building the model, train_loader and optimizer
    :param config:
    :param dgl_graph:
    :param feats_dim_list:
    :param P:
    :param meta_path_adj:
    :param h_dict:
    :param category:
    :param all_node_idx:
    :param num_classes:
    :param mini_batch_flag:
    :return: model，train_loader,optimizer
    """
    print("seed ", config.seed)
    print("Dataset: ", config.dataset)
    print("The number of gnn_branch_num: ", config.gnn_branch_layer_num)
    # build the GTC model
    model = GTC(config.hidden_dim, feats_dim_list, config.feat_drop, P, config.tau, config.lam,
                t_hops=config.t_hops, t_n_class=num_classes, t_input_dim=h_dict[category].shape[1],
                t_pe_dim=config.t_pe_dim, t_n_layers=config.t_n_layers, t_num_heads=config.t_n_heads,
                t_dropout_rate=config.t_dropout,
                t_attention_dropout_rate=config.t_attention_dropout, rel_names=dgl_graph.etypes, category=category,
                gnn_branch_layer_num=config.gnn_branch_layer_num)
    # build the optimizer for GTC
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.l2_coef)

    # NeighborSampler and corresponding graph DataLoader for mini_batch training~
    # for more details for NeighborSampler and DataLoader, please see https://docs.dgl.ai/guide/minibatch.html#guide-minibatch
    fanouts = [20]  # first hop sample 20 neighbors for every node
    for i in range(1, config.gnn_branch_layer_num):
        fanouts.append(10)  # 2-gnn_branch_layer_num hop sample 10 neighbors for every node
    sampler = NeighborSampler(fanouts=fanouts)
    all_idx_dict = {category: all_node_idx}

    train_dataloader_4GTC = DataLoader(graph=dgl_graph, indices=all_idx_dict, graph_sampler=sampler,
                                       batch_size=config.batch_size,
                                       shuffle=True)

    return model, train_dataloader_4GTC, optimizer


def train_flow(model, train_loader, optimizer, config, category, pos, own_str, exp=0):
    cnt_wait = 0
    best = 1e9
    best_t = 0
    print('-' * 60)
    print('train_flow for exp-{}'.format(exp))
    starttime = datetime.datetime.now()
    for epoch in range(config.nb_epochs):
        model.train()
        loss_epoch = 0
        for batch_id, (input_nodes, output_nodes, blocks) in enumerate(train_loader):
            blocks = [block.to(config.device) for block in blocks]
            # for GNN_branch batch data
            if 'h' in blocks[0].srcdata:
                input_fea4GNN = blocks[0].srcdata['h']
            elif 'feature' in blocks[0].srcdata:
                input_fea4GNN = blocks[0].srcdata['feature']
            else:
                print('please specify the feature key!')
                return
            if not isinstance(input_fea4GNN, dict):
                input_fea4GNN = {category: input_fea4GNN}
            # deal with pos for mini-batch
            pos_batch = get_batch_pos(pos=pos, batch_node_id_x=output_nodes[category].numpy()).to(config.device)
            # [num_meta-paths,num_nodes,num_hops,feature_dim}
            multi_hop_features = blocks[-1].dstnodes[category].data['multi_hop_feature'].permute(1, 0, 2, 3)

            loss = model(g=blocks, feats=input_fea4GNN, multi_hop_features=multi_hop_features, pos=pos_batch,
                         mini_batch_flag=True)
            
            # 检查损失是否为NaN或Inf
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"警告: 批次{batch_id}的损失为NaN或Inf，跳过此批次")
                continue
                
            loss_epoch = loss_epoch + loss
            optimizer.zero_grad()
            
            # 添加梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            loss.backward()
            optimizer.step()
            print("exp={}; epoch: {};batch-{}; loss {}".format(exp, epoch, batch_id, loss.data.cpu()))

        print(" epoch: {}; epoch_loss {}".format(epoch, loss_epoch.data.cpu()))
        if loss_epoch < best:
            print('best loss: {}->{}'.format(best, loss_epoch))
            best = loss_epoch
            best_t = epoch
            cnt_wait = 0
            # save better checkpoint~
            torch.save(model.state_dict(), '../data/GTC_' + own_str + '.pkl')
        else:
            cnt_wait += 1
            print('lost not improved~ {}'.format(cnt_wait))
        if cnt_wait >= config.patience:
            print('Early stopping at {} epoch!'.format(epoch))
            break
    print('best epoch is {} !'.format(best_t))
    endtime = datetime.datetime.now()
    time = (endtime - starttime).seconds
    print('Total train time {} s'.format(time))
    print('-' * 40)
    return best_t


def test(model, config, train_idx_list, val_idx_list, test_idx_list, labels, num_classes, fea_evalue, ma_dic_list,
         mi_dic_list, auc_dic_list, run_clustering=True):
    starttime = datetime.datetime.now()
    model.eval()
    emb = model.get_embeds(multi_hop_features=fea_evalue.permute(1, 0, 2, 3))
    
    # 只有当run_clustering为True时才执行聚类评估
    if run_clustering:
        # 使用新的聚类评估模块
        from self_tools.cluster_eval import compare_clustering_methods
        
        # 设置保存路径
        save_path = f'../results/clustering/{config.dataset}'
        
        # 比较不同聚类方法
        clustering_results = compare_clustering_methods(
            emb, labels, num_classes, config.device, save_path=save_path
        )
        
        # 记录最佳结果
        best_nmi = max(results['nmi'] for results in clustering_results.values())
        best_ari = max(results['ari'] for results in clustering_results.values())
        print(f"\n最佳聚类结果: NMI={best_nmi:.4f}, ARI={best_ari:.4f}")
    
    for i in range(len(train_idx_list)):  # for different data splits for testing~
        ma, mi, auc = evaluate_for_train(config.hidden_dim, train_idx_list[i], val_idx_list[i], test_idx_list[i],
                                         labels, num_classes, config.device, config.dataset, config.eva_lr,
                                         config.eva_wd, batch_size=500, patience=config.patience, emb=emb)
        # record the result of this exp
        ma_dic_list['ma_{}'.format(config.ratio[i])].append(ma)
        mi_dic_list['mi_{}'.format(config.ratio[i])].append(mi)
        auc_dic_list['auc_{}'.format(config.ratio[i])].append(auc)
    endtime = datetime.datetime.now()
    time = (endtime - starttime).seconds
    print("Total evaluate time: ", time, "s")
    print('-' * 40)


def pretrain_gan_for_dataset(args, train_loader, model, category):
    """预训练GAN模型
    
    Args:
        args: 参数配置
        train_loader: DataLoader 
            提供批次数据的加载器
            每个批次返回(input_nodes, output_nodes, blocks)
            - input_nodes: Dict[str, tensor] 源节点ID
            - output_nodes: Dict[str, tensor] 目标节点ID 
            - blocks: List[DGLBlock] 计算图的层次结构
        model: GTC模型实例
        category: str 
            目标节点类型(如'paper')
    """
    print(f"Pretraining GAN for {args.dataset}...")
    
    model = model.to(args.device)
    
    # 学习率范围设置
    base_lr = args.gan_lr      # 基础学习率
    min_lr = base_lr * 0.1     # 最小学习率
    max_lr = base_lr * 2.0     # 最大学习率
    
    # 优化器初始化
    optimizer_G = torch.optim.Adam(model.contrast.generator.parameters(), lr=base_lr)
    optimizer_D = torch.optim.Adam(model.contrast.discriminator.parameters(), lr=base_lr)
    
    # 学习率调度器 - 当损失不再下降时降低学习率
    scheduler_G = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_G, mode='min', factor=0.7, patience=3, min_lr=min_lr, verbose=True
    )
    scheduler_D = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_D, mode='min', factor=0.7, patience=3, min_lr=min_lr, verbose=True
    )
    
    # 早停策略参数
    best_loss = float('inf')   # 最佳损失值
    patience_counter = 0       # 早停计数器
    max_patience = 10          # 增加最大容忍轮数
    min_improvement = 1e-4     # 最小改进阈值
    
    loss_history = []
    
    # 训练循环
    for epoch in range(args.gan_pretrain_epochs):
        total_g_loss = 0       # 生成器总损失
        total_d_loss = 0       # 判别器总损失
        total_original_loss = 0  # 原始损失
        batch_count = 0        # 批次计数
        
        # 批次训练
        for batch_id, (input_nodes, output_nodes, blocks) in enumerate(train_loader):
            # 将图块移到GPU
            blocks = [block.to(args.device) for block in blocks]
            
            # 获取真实样本
            multi_hop_features = blocks[-1].dstnodes[category].data['multi_hop_feature'].permute(1, 0, 2, 3)
            multi_hop_features = multi_hop_features.to(args.device)
            
            # 使用transformer获取节点表示作为真实样本
            real_samples = model.get_embeds(multi_hop_features=multi_hop_features).detach()
            batch_size = real_samples.size(0)
            
            # 训练判别器
            optimizer_D.zero_grad()
            # 生成随机噪声
            noise = torch.randn(batch_size, model.hidden_dim).to(args.device)
            # 生成假样本
            fake_samples = model.contrast.generator(noise)
            
            # 创建标签
            real_labels = torch.ones(batch_size, 1).to(args.device)
            fake_labels = torch.zeros(batch_size, 1).to(args.device)
            
            # 判别真实样本
            real_output = model.contrast.discriminator(real_samples)
            d_loss_real = F.binary_cross_entropy(real_output, real_labels)
            
            # 判别生成样本
            fake_output = model.contrast.discriminator(fake_samples.detach())
            d_loss_fake = F.binary_cross_entropy(fake_output, fake_labels)
            
            # 总判别器损失
            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            optimizer_D.step()
            
            # 训练生成器
            optimizer_G.zero_grad()
            noise = torch.randn(batch_size, model.hidden_dim).to(args.device)
            # 计算生成器损失并更新
            g_loss = model.contrast.train_generator(noise)
            g_loss.backward()
            optimizer_G.step()
            
            # 计算原始损失
            original_loss = model.contrast.forward(real_samples, None, None)
            
            # 调整GAN权重
            current_gan_weight = model.contrast.adjust_gan_weight(original_loss, g_loss + d_loss)
            
            # 计算判别器和生成器的损失比例
            d_g_ratio = d_loss.item() / (g_loss.item() + 1e-8)
            
            # 根据损失比例动态调整学习率
            if d_g_ratio > 1.5:  # 判别器太强
                for param_group in optimizer_D.param_groups:
                    param_group['lr'] = max(min_lr, param_group['lr'] * 0.95)
            elif d_g_ratio < 0.7:  # 生成器太强
                for param_group in optimizer_G.param_groups:
                    param_group['lr'] = max(min_lr, param_group['lr'] * 0.95)
            
            # 累计损失
            total_g_loss += g_loss.item()
            total_d_loss += d_loss.item()
            total_original_loss += original_loss.item()
            batch_count += 1
        
        # 计算平均损失
        avg_loss = (total_g_loss + total_d_loss) / batch_count
        loss_history.append(avg_loss)
        
        # 更新学习率调度器
        scheduler_G.step(total_g_loss / batch_count)
        scheduler_D.step(total_d_loss / batch_count)
        
        # 早停检查
        if avg_loss < best_loss - min_improvement:
            best_loss = avg_loss
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= max_patience:
            print(f"Early stopping at epoch {epoch}")
            break
            
        # 打印训练信息
        print(f"Epoch [{epoch}], Loss: {avg_loss:.4f}, "
              f"G_lr: {optimizer_G.param_groups[0]['lr']:.6f}, "
              f"D_lr: {optimizer_D.param_groups[0]['lr']:.6f}, "
              f"GAN Weight: {current_gan_weight:.6f}")


def model_train(args):
    # record the result of each exp
    ma_dic_list = dict.fromkeys(['ma_20', 'ma_40', 'ma_60'])
    for key in ma_dic_list.keys():
        ma_dic_list[key] = []
    mi_dic_list = dict.fromkeys(['mi_20', 'mi_40', 'mi_60'])
    for key in mi_dic_list.keys():
        mi_dic_list[key] = []
    auc_dic_list = dict.fromkeys(['auc_20', 'auc_40', 'auc_60'])
    for key in auc_dic_list.keys():
        auc_dic_list[key] = []
    
    all_embeds = []  # 存储所有实验的嵌入向量
    all_labels = None  # 存储标签（只需存储一次）
    final_num_classes = None  # 存储类别数（只需存储一次）
    final_device = None  # 存储设备信息（只需存储一次）
    final_dataset = None  # 存储数据集名称（只需存储一次）
    
    # 添加权重记录
    weight_history = []
    
    for exp in range(exp_num):
        print('-' * 60)
        print('exp:{}'.format(exp))
        print('-' * 60)
        starttime = datetime.datetime.now()
        if torch.cuda.is_available() and args.device > -1:
            device = torch.device("cuda:0")
            torch.cuda.set_device(args.device)
        else:
            device = torch.device("cpu")
        
        final_device = device
        final_dataset = args.dataset

        # name of intermediate document
        own_str = args.dataset + '_' + str(exp)

        # random seed
        seed = args.seed
        numpy.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

        # load data~
        dgl_graph, category, all_node_idx, train_idx_list, val_idx_list, test_idx_list, \
        h_dict, labels, P, num_classes, pos = load_data(
            data_name=args.dataset, data_dir='../data/', t_hops=args.t_hops,
            cache_sub_dir='cache-opensource')
        
        final_num_classes = num_classes
        if all_labels is None:
            all_labels = labels
        
        feats_dim_list = [h_dict[key].shape[-1] for key in h_dict.keys()]

        # build the model, train_loader and optimizer
        model, train_loader, optimizer = make(args, dgl_graph, feats_dim_list, P, h_dict,
                                              category, all_node_idx, dgl_graph.etypes, num_classes)
        print(model)

        if torch.cuda.is_available() and args.device > -1:
            print('Using CUDA~')
            model.to(device)
            labels = labels.cuda()
            for index in range(len(train_idx_list)):
                train_idx_list[index] = train_idx_list[index].long().cuda()
                val_idx_list[index] = val_idx_list[index].long().cuda()
                test_idx_list[index] = test_idx_list[index].long().cuda()

        # 预训练GAN
        if args.use_gan:
            pretrain_gan_for_dataset(args, train_loader, model, category)
            
            # 获取详细的权重历史
            weight_history = model.contrast.get_weight_history()
            
            # 分析权重分布
            early_weights = [w['weight'] for w in weight_history if w['epoch'] <= 30]
            mid_weights = [w['weight'] for w in weight_history if 30 < w['epoch'] <= 70]
            late_weights = [w['weight'] for w in weight_history if w['epoch'] > 70]
            
            # 计算统计信息
            early_stats = {
                'mean': np.mean(early_weights) if early_weights else 0,
                'std': np.std(early_weights) if early_weights else 0,
                'min': min(early_weights) if early_weights else 0,
                'max': max(early_weights) if early_weights else 0
            }
            
            mid_stats = {
                'mean': np.mean(mid_weights) if mid_weights else 0,
                'std': np.std(mid_weights) if mid_weights else 0,
                'min': min(mid_weights) if mid_weights else 0,
                'max': max(mid_weights) if mid_weights else 0
            }
            
            late_stats = {
                'mean': np.mean(late_weights) if late_weights else 0,
                'std': np.std(late_weights) if late_weights else 0,
                'min': min(late_weights) if late_weights else 0,
                'max': max(late_weights) if late_weights else 0
            }
            
            # 打印详细统计信息
            print("\n权重分析结果:")
            print("早期阶段(1-30轮):")
            print(f"  均值: {early_stats['mean']:.6f}")
            print(f"  标准差: {early_stats['std']:.6f}")
            print(f"  最小值: {early_stats['min']:.6f}")
            print(f"  最大值: {early_stats['max']:.6f}")
            
            print("\n中期阶段(31-70轮):")
            print(f"  均值: {mid_stats['mean']:.6f}")
            print(f"  标准差: {mid_stats['std']:.6f}")
            print(f"  最小值: {mid_stats['min']:.6f}")
            print(f"  最大值: {mid_stats['max']:.6f}")
            
            print("\n后期阶段(>70轮):")
            print(f"  均值: {late_stats['mean']:.6f}")
            print(f"  标准差: {late_stats['std']:.6f}")
            print(f"  最小值: {late_stats['min']:.6f}")
            print(f"  最大值: {late_stats['max']:.6f}")
            
            # 保存详细数据
            weight_data = {
                'early_weights': early_weights,
                'mid_weights': mid_weights,
                'late_weights': late_weights,
                'all_weights': weight_history,
                'early_stats': early_stats,
                'mid_stats': mid_stats,
                'late_stats': late_stats
            }
            
            # 保存为JSON文件以便后续分析
            import json
            with open(f'../data/weight_analysis_{args.dataset}_exp_{exp}.json', 'w') as f:
                json.dump(weight_data, f, indent=4)
            
            # 绘制权重变化图
            import matplotlib.pyplot as plt
            epochs = [w['epoch'] for w in weight_history]
            weights = [w['weight'] for w in weight_history]
            
            plt.figure(figsize=(12, 6))
            plt.plot(epochs, weights, 'b-', label='权重变化')
            plt.axvline(x=30, color='r', linestyle='--', label='早期/中期分界')
            plt.axvline(x=70, color='g', linestyle='--', label='中期/后期分界')
            plt.xlabel('训练轮数')
            plt.ylabel('权重值')
            plt.title(f'{args.dataset}数据集权重变化趋势')
            plt.legend()
            plt.grid(True)
            plt.savefig(f'../data/weight_history_{args.dataset}_exp_{exp}.png')
            plt.close()
        
        # train the model~
        best_t = train_flow(model, train_loader, optimizer, args, category, pos, own_str, exp=exp)
        # test the model~
        print('-' * 40)
        print('test paradigm~')
        print('Loading {}th epoch'.format(best_t))
        # load checkpoint
        model.load_state_dict(torch.load('../data/GTC_' + own_str + '.pkl'))
        fea_evalue = dgl_graph.nodes[category].data['multi_hop_feature'].to(device)
        
        # 在训练中不执行聚类计算
        test(model, args, train_idx_list, val_idx_list, test_idx_list, labels, num_classes, fea_evalue, ma_dic_list,
             mi_dic_list, auc_dic_list, run_clustering=False)
             
        # 保存当前实验的嵌入向量用于最终聚类
        model.eval()
        emb = model.get_embeds(multi_hop_features=fea_evalue.permute(1, 0, 2, 3))
        all_embeds.append(emb)

        endtime = datetime.datetime.now()
        time = (endtime - starttime).seconds
        print("Total time: ", time, "s")

    # 所有实验结束后，执行一次聚类计算（使用所有实验的平均嵌入向量）
    if len(all_embeds) > 0:
        print('-' * 60)
        print('执行最终聚类评估')
        # 计算平均嵌入向量
        avg_emb = torch.stack(all_embeds).mean(dim=0)
        
        # 使用新的聚类评估模块
        from self_tools.cluster_eval import compare_clustering_methods
        
        # 设置保存路径
        save_path = f'../results/clustering/{final_dataset}'
        
        # 比较不同聚类方法
        clustering_results = compare_clustering_methods(
            avg_emb, all_labels, final_num_classes, final_device, save_path=save_path
        )
        
        # 记录最佳结果
        best_nmi = max(results['nmi'] for results in clustering_results.values())
        best_ari = max(results['ari'] for results in clustering_results.values())
        print(f"\n最终最佳聚类结果: NMI={best_nmi:.4f}, ARI={best_ari:.4f}")
        print('-' * 60)

    # print the result
    for key in ma_dic_list.keys():
        lst = ma_dic_list[key]
        print('{}_mean:{},{}_var:{}'.format(key, np.mean(lst), key, np.std(lst)))
        # print('{}:{}'.format(key, lst))

    for key in mi_dic_list.keys():
        lst = mi_dic_list[key]
        print('{}_mean:{},{}_var:{}'.format(key, np.mean(lst), key, np.std(lst)))
        # print('{}:{}'.format(key, lst))

    for key in auc_dic_list.keys():
        lst = auc_dic_list[key]
        print('{}_mean:{},{}_var:{}'.format(key, np.mean(lst), key, np.std(lst)))
        # print('{}:{}'.format(key, lst))


def test_pre_trained_model(args):
    model = torch.load('../data/{}_model.pkl'.format(args.dataset))
    ## random seed ##
    seed = model.seed
    numpy.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    # load data
    dgl_graph, category, all_node_idx, train_idx_list, val_idx_list, test_idx_list, \
    h_dict, labels, P, num_classes, pos = load_data(
        data_name=args.dataset, data_dir='../data/', t_hops=model.t_hops,
        cache_sub_dir='cache-opensource')
    if torch.cuda.is_available() and args.device > -1:
        print('Using CUDA')
        model.to(device)
        labels = labels.cuda()
        for index in range(len(train_idx_list)):
            train_idx_list[index] = train_idx_list[index].long().cuda()
            val_idx_list[index] = val_idx_list[index].long().cuda()
            test_idx_list[index] = test_idx_list[index].long().cuda()

    starttime = datetime.datetime.now()
    model.eval()
    fea_evalue = dgl_graph.nodes[category].data['multi_hop_feature'].to(device)
    
    # 执行标准评估
    for i in range(len(train_idx_list)):
        evaluate_for_test(model.hidden_dim, train_idx_list[i], val_idx_list[i], test_idx_list[i],
                          labels,
                          num_classes, device,
                          args.dataset,
                          args.eva_lr, args.eva_wd, model=model, fea_evalue=fea_evalue,
                          patience=args.patience, batch_size=500)
    
    # 如果需要聚类评估
    if args.run_clustering:
        print('-' * 60)
        print('执行聚类评估')
        emb = model.get_embeds(multi_hop_features=fea_evalue.permute(1, 0, 2, 3))
        
        # 使用聚类评估模块
        from self_tools.cluster_eval import compare_clustering_methods
        
        # 设置保存路径
        save_path = f'../results/clustering/{args.dataset}'
        
        # 比较不同聚类方法
        clustering_results = compare_clustering_methods(
            emb, labels, num_classes, device, save_path=save_path
        )
        
        # 记录最佳结果
        best_nmi = max(results['nmi'] for results in clustering_results.values())
        best_ari = max(results['ari'] for results in clustering_results.values())
        print(f"\n最佳聚类结果: NMI={best_nmi:.4f}, ARI={best_ari:.4f}")
        print('-' * 60)
    
    endtime = datetime.datetime.now()
    time = (endtime - starttime).seconds
    print("Total time: ", time, "s")


if __name__ == '__main__':
    if args.load_from_pretrained:  # test the pretrained model
        test_pre_trained_model(args)
    else:  # train new model
        model_train(args)
