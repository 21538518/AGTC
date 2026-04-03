import argparse
import sys

argv = sys.argv
dataset = argv[1]


def add_gan_params(parser):
    """添加通用的GAN参数和聚类参数"""
    # GAN相关参数
    parser.add_argument('--use_gan', type=bool, default=True)
    parser.add_argument('--gan_pretrain_epochs', type=int, default=50,
                        help='GAN预训练轮数')
    parser.add_argument('--gan_lr', type=float, default=0.0001,
                        help='GAN学习率')
    parser.add_argument('--gan_weight_init', type=float, default=0.01)
    parser.add_argument('--gan_weight', type=float, default=0.1,
                        help='GAN损失权重')
    
    # 聚类相关参数
    parser.add_argument('--run_clustering', action='store_true',
                        help='是否执行聚类评估（默认否）')
    parser.set_defaults(run_clustering=False)
    
    # 预训练模型相关参数
    parser.add_argument('--load_from_pretrained', action='store_true',
                        help='是否加载预训练模型（默认否）')
    parser.set_defaults(load_from_pretrained=False)
    
    return parser


def acm_params():
    parser = argparse.ArgumentParser()
    # parser.add_argument('--load_from_pretrained', action="store_true")
    parser.add_argument('--turn', type=int, default=0)
    parser.add_argument('--dataset', type=str, default="acm")
    parser.add_argument('--ratio', type=int, default=[20, 40, 60])
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--nb_epochs', type=int, default=1000)
    parser.add_argument('--gnn_branch_layer_num', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=512)
    # The parameters of evaluation
    parser.add_argument('--eva_lr', type=float, default=0.01)
    parser.add_argument('--eva_wd', type=float, default=0)

    # The parameters of learning process
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--l2_coef', type=float, default=0)

    # model-specific parameters
    parser.add_argument('--tau', type=float, default=0.7)
    parser.add_argument('--lam', type=float, default=0.4)
    parser.add_argument('--feat_drop', type=float, default=0.2)
    # parser.add_argument('--attn_drop', type=float, default=0.1)
    # parser.add_argument('--sample_rate', nargs='+', type=int, default=[6])
    # transformer related parameters
    #
    parser.add_argument('--t_hops', type=int, default=2,
                        help='Hop of neighbors to be calculated')
    parser.add_argument('--t_pe_dim', type=int, default=40,
                        help='position embedding size')
    parser.add_argument('--t_n_layers', type=int, default=6,
                        help='Number of Transformer layers')
    parser.add_argument('--t_n_heads', type=int, default=6,
                        # parser.add_argument('--t_n_heads', type=int, default=6,
                        help='Number of Transformer heads')
    parser.add_argument('--t_dropout', type=float, default=0.1,
                        help='Dropout')
    parser.add_argument('--t_attention_dropout', type=float, default=0.1,
                        help='Dropout in the attention layer')
    # --------------------------------------------------------------------------------

    parser = add_gan_params(parser)
    args, _ = parser.parse_known_args()
    return args


def dblp_params():
    parser = argparse.ArgumentParser()
    # parser.add_argument('--load_from_pretrained', action="store_true")
    parser.add_argument('--turn', type=int, default=0)
    parser.add_argument('--dataset', type=str, default="dblp")
    parser.add_argument('--ratio', type=int, default=[20, 40, 60])
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--nb_epochs', type=int, default=100)
    parser.add_argument('--gnn_branch_layer_num', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=512)
    # The parameters of evaluation
    parser.add_argument('--eva_lr', type=float, default=0.01)
    parser.add_argument('--eva_wd', type=float, default=0)

    # The parameters of learning process
    parser.add_argument('--patience', type=int, default=10000)
    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--l2_coef', type=float, default=0)

    # model-specific parameters
    parser.add_argument('--tau', type=float, default=0.9)
    parser.add_argument('--lam', type=float, default=0.1)
    parser.add_argument('--feat_drop', type=float, default=0.4)

    # transformer related parameters
    parser.add_argument('--t_hops', type=int, default=1,
                        help='Hop of neighbors to be calculated')
    parser.add_argument('--t_pe_dim', type=int, default=45,
                        help='position embedding size')
    parser.add_argument('--t_n_layers', type=int, default=5,
                        help='Number of Transformer layers')
    parser.add_argument('--t_n_heads', type=int, default=3,
                        # parser.add_argument('--t_n_heads', type=int, default=6,
                        help='Number of Transformer heads')
    parser.add_argument('--t_dropout', type=float, default=0.1,
                        help='Dropout')
    parser.add_argument('--t_attention_dropout', type=float, default=0.1,
                        help='Dropout in the attention layer')
    # --------------------------------------------------------------------------------

    parser = add_gan_params(parser)
    args, _ = parser.parse_known_args()
    return args

def freebase_params():
    parser = argparse.ArgumentParser()
    # parser.add_argument('--load_from_pretrained', action="store_true")
    parser.add_argument('--turn', type=int, default=0)
    parser.add_argument('--dataset', type=str, default="freebase")
    parser.add_argument('--ratio', type=int, default=[20, 40, 60])
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int, default=3838)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--nb_epochs', type=int, default=1000)
    parser.add_argument('--gnn_branch_layer_num', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=256)
    # The parameters of evaluation
    parser.add_argument('--eva_lr', type=float, default=0.01)
    parser.add_argument('--eva_wd', type=float, default=0)

    # The parameters of learning process
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--lr', type=float, default=0.0016)
    parser.add_argument('--l2_coef', type=float, default=0)

    # model-specific parameters
    parser.add_argument('--tau', type=float, default=0.5)
    parser.add_argument('--lam', type=float, default=0.7)
    parser.add_argument('--feat_drop', type=float, default=0.6)

    # transformer related parameters
    parser.add_argument('--t_hops', type=int, default=8,
                        help='Hop of neighbors to be calculated')
    parser.add_argument('--t_pe_dim', type=int, default=20,
                        help='position embedding size')
    parser.add_argument('--t_n_layers', type=int, default=1,
                        help='Number of Transformer layers')
    parser.add_argument('--t_n_heads', type=int, default=2,
                        # parser.add_argument('--t_n_heads', type=int, default=6,
                        help='Number of Transformer heads')
    parser.add_argument('--t_dropout', type=float, default=0.1,
                        help='Dropout')
    parser.add_argument('--t_attention_dropout', type=float, default=0.7,
                        help='Dropout in the attention layer')
    # --------------------------------------------------------------------------------

    # 只保留这一行，它会添加所有GAN相关参数
    parser = add_gan_params(parser)
    args, _ = parser.parse_known_args()
    return args

def academic_params():
    parser = argparse.ArgumentParser()
    # parser.add_argument('--load_from_pretrained', action="store_true")
    parser.add_argument('--turn', type=int, default=0)
    parser.add_argument('--dataset', type=str, default="academic")
    parser.add_argument('--ratio', type=int, default=[20, 40, 60])
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--nb_epochs', type=int, default=1000)
    parser.add_argument('--gnn_branch_layer_num', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=256)
    # The parameters of evaluation
    parser.add_argument('--eva_lr', type=float, default=0.01)
    parser.add_argument('--eva_wd', type=float, default=0)

    # The parameters of learning process
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--lr', type=float, default=0.009)
    parser.add_argument('--l2_coef', type=float, default=0)

    # model-specific parameters
    parser.add_argument('--tau', type=float, default=0.2)
    parser.add_argument('--lam', type=float, default=0.1)
    parser.add_argument('--feat_drop', type=float, default=0.7)

    # transformer related parameters
    parser.add_argument('--t_hops', type=int, default=4,
                        help='Hop of neighbors to be calculated')
    parser.add_argument('--t_pe_dim', type=int, default=20,
                        help='position embedding size')
    parser.add_argument('--t_n_layers', type=int, default=2,
                        help='Number of Transformer layers')
    parser.add_argument('--t_n_heads', type=int, default=4,
                        # parser.add_argument('--t_n_heads', type=int, default=6,
                        help='Number of Transformer heads')
    parser.add_argument('--t_dropout', type=float, default=0.1,
                        help='Dropout')
    parser.add_argument('--t_attention_dropout', type=float, default=0.1,
                        help='Dropout in the attention layer')
    # --------------------------------------------------------------------------------

    # 只保留这一行，它会添加所有GAN相关参数
    parser = add_gan_params(parser)
    args, _ = parser.parse_known_args()
    return args

def imdb_params():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default="imdb")
    parser.add_argument('--ratio', type=int, default=[20, 40, 60])
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--nb_epochs', type=int, default=200)
    parser.add_argument('--gnn_branch_layer_num', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=256)
    
    # 评估参数
    parser.add_argument('--eva_lr', type=float, default=0.01)
    parser.add_argument('--eva_wd', type=float, default=0)
    
    # 学习过程参数
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--l2_coef', type=float, default=0)
    
    # 模型特定参数
    parser.add_argument('--tau', type=float, default=0.8)
    parser.add_argument('--lam', type=float, default=0.5) 
    parser.add_argument('--feat_drop', type=float, default=0.3)
    
    # Transformer相关参数
    parser.add_argument('--t_hops', type=int, default=2,
                        help='计算的邻居跳数')
    parser.add_argument('--t_pe_dim', type=int, default=32,
                        help='位置编码维度')
    parser.add_argument('--t_n_layers', type=int, default=4,
                        help='Transformer层数')
    parser.add_argument('--t_n_heads', type=int, default=4,
                        help='注意力头数')
    parser.add_argument('--t_dropout', type=float, default=0.2,
                        help='Dropout率')
    parser.add_argument('--t_attention_dropout', type=float, default=0.1,
                        help='注意力层的Dropout率')

    # GAN参数
    parser = add_gan_params(parser)
    args, _ = parser.parse_known_args()
    return args

def set_params():
    parser = argparse.ArgumentParser()
    # ... 保留原有所有参数 ...
    
    # 添加控制聚类的参数
    parser.add_argument('--run_clustering', dest='run_clustering', action='store_true',
                      help='是否执行聚类评估（默认否）')
    parser.set_defaults(run_clustering=False)
    
    # 添加针对GAN的参数
    parser.add_argument('--use_gan', dest='use_gan', action='store_true',
                      help='是否使用GAN生成对比样本（默认否）')
    parser.add_argument('--gan_lr', type=float, default=0.001,
                      help='GAN模型学习率')
    parser.add_argument('--gan_pretrain_epochs', type=int, default=50,
                      help='GAN预训练轮数')
    parser.set_defaults(use_gan=False)
    
    if dataset == "acm":
        args = acm_params()
    elif dataset == "dblp":
        args = dblp_params()
    elif dataset == "freebase":
        args = freebase_params()
    elif dataset == "academic":
        args = academic_params()
    elif dataset == "imdb":  # 添加IMDB
        args = imdb_params()
    return args
