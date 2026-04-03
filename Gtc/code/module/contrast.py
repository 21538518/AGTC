import torch
import torch.nn as nn
import torch.nn.functional as F
from self_tools.gan import Generator, Discriminator  # 使用绝对导入


class Contrast(nn.Module):
    def __init__(self, hidden_dim, tau, lam):
        super(Contrast, self).__init__()
        self.hidden_dim = hidden_dim  # 添加hidden_dim属性
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.tau = tau
        self.lam = lam
        
        # 初始化GAN组件
        self.generator = Generator(hidden_dim, hidden_dim*2, hidden_dim)
        self.discriminator = Discriminator(hidden_dim, hidden_dim*2)
        
        # 权重参数
        self.gan_weight = 0.01  # 初始权重设为较小的值
        self.min_gan_weight = 0.001  # 最小权重
        self.max_gan_weight = 0.1    # 最大权重
        self.loss_history = []  # 记录总体损失历史
        self.window_size = 5    # 窗口大小
        
        # 详细的权重记录
        self.weight_history = []  # 记录权重历史
        self.epoch_count = 0      # 记录当前轮数
        self.original_loss_history = []  # 记录原始损失
        self.gan_loss_history = []      # 记录GAN损失
        
        for model in self.proj:
            if isinstance(model, nn.Linear):
                nn.init.xavier_normal_(model.weight, gain=1.414)

    def _contrastive_forward(self, pos, neg, pos_mask=None):
        """Compute contrastive loss only (original GTC objective)."""
        # Ensure dense tensors for downstream ops.
        if pos.is_sparse:
            pos = pos.to_dense()
        if neg is not None and neg.is_sparse:
            neg = neg.to_dense()
        if pos_mask is not None and pos_mask.is_sparse:
            pos_mask = pos_mask.to_dense()

        # Similarity between positive pairs (pos vs pos).
        pos_sim = self.sim(pos, pos)

        # GAN-generated fake samples (used as hard negatives inside contrastive loss).
        noise = torch.randn(pos.size(0), self.hidden_dim, device=pos.device)
        fake_samples = self.generator(noise)
        fake_sim = self.sim(fake_samples, pos)

        if pos_mask is not None:
            pos_sim = pos_sim * pos_mask

        # enhanced_pos matches your code's enhanced_pos construction.
        if pos_mask is not None:
            enhanced_pos = torch.cat([pos_sim, pos_mask * fake_sim], dim=1)
        else:
            enhanced_pos = torch.cat([pos_sim, fake_sim], dim=1)

        # Negative similarities (neg vs neg), masked when pos_mask provided.
        if neg is not None:
            neg_sim = self.sim(neg, neg)
            if pos_mask is not None:
                neg_sim = neg_sim * pos_mask
        else:
            neg_sim = torch.zeros_like(pos_sim)

        loss = self.contrastive_loss(enhanced_pos, neg_sim)
        return loss

    def total_loss(self, pos, neg, pos_mask=None):
        """Total training loss: L_contrast + ω_t * L_GAN (jointly trains G and D in main loop)."""
        # Keep contrastive part identical to forward().
        # (We re-compute fake_samples here so GAN loss can reuse the same fake_samples.)
        if pos.is_sparse:
            pos = pos.to_dense()
        if neg is not None and neg.is_sparse:
            neg = neg.to_dense()
        if pos_mask is not None and pos_mask.is_sparse:
            pos_mask = pos_mask.to_dense()

        batch_size = pos.size(0)

        # Contrastive part
        pos_sim = self.sim(pos, pos)
        noise = torch.randn(batch_size, self.hidden_dim, device=pos.device)
        fake_samples = self.generator(noise)
        fake_sim = self.sim(fake_samples, pos)

        if pos_mask is not None:
            pos_sim = pos_sim * pos_mask

        if pos_mask is not None:
            enhanced_pos = torch.cat([pos_sim, pos_mask * fake_sim], dim=1)
        else:
            enhanced_pos = torch.cat([pos_sim, fake_sim], dim=1)

        if neg is not None:
            neg_sim = self.sim(neg, neg)
            if pos_mask is not None:
                neg_sim = neg_sim * pos_mask
        else:
            neg_sim = torch.zeros_like(pos_sim)

        l_contrast = self.contrastive_loss(enhanced_pos, neg_sim)

        # GAN adversarial part:
        #   L_D = BCE(D(z_real), 1) + BCE(D(z_fake.detach()), 0)
        #   L_G = BCE(D(z_fake), 1)
        # Here z_real is taken from transformer-view embeddings (pos), like your pretraining code.
        ones = torch.ones(batch_size, 1, device=pos.device)
        zeros = torch.zeros(batch_size, 1, device=pos.device)

        # Train discriminator with detached features to avoid sending GAN gradients into encoders.
        real_out = self.discriminator(pos.detach())
        d_loss_real = F.binary_cross_entropy(real_out, ones)

        fake_out_detached = self.discriminator(fake_samples.detach())
        d_loss_fake = F.binary_cross_entropy(fake_out_detached, zeros)

        d_loss = d_loss_real + d_loss_fake

        # Train generator with discriminator frozen (so only G receives gradients from L_G).
        for p in self.discriminator.parameters():
            p.requires_grad = False
        g_out = self.discriminator(fake_samples)
        g_loss = F.binary_cross_entropy(g_out, ones)
        for p in self.discriminator.parameters():
            p.requires_grad = True

        l_gan = d_loss + g_loss

        # ω_t is the adaptive weight learned/updated during GAN pretraining.
        # NOTE: We do not update ω_t here inside the main loop to avoid corrupting the pretrain-only weight statistics.
        total = l_contrast + self.gan_weight * l_gan
        return total
                
    def sim(self, z1, z2):
        # 添加归一化步骤
        z1 = F.normalize(z1, p=2, dim=1)
        z2 = F.normalize(z2, p=2, dim=1)
        
        # 直接计算余弦相似度
        sim_matrix = torch.mm(z1, z2.t())
        
        # 应用温度参数并使用数值稳定的方式计算指数
        sim_matrix = torch.exp(sim_matrix / self.tau)
        return sim_matrix
        
    def train_discriminator(self, real_data, fake_data):
        """训练判别器"""
        batch_size = real_data.size(0)
        
        # 真实样本标签为1，假样本标签为0
        real_labels = torch.ones(batch_size, 1).to(real_data.device)
        fake_labels = torch.zeros(batch_size, 1).to(real_data.device)
        
        # 判别真实样本
        real_output = self.discriminator(real_data)
        d_loss_real = F.binary_cross_entropy(real_output, real_labels)
        
        # 判别生成样本
        fake_output = self.discriminator(fake_data.detach())  # 分离计算图，不优化生成器
        d_loss_fake = F.binary_cross_entropy(fake_output, fake_labels)
        
        # 总判别器损失
        d_loss = d_loss_real + d_loss_fake
        
        return d_loss
    
    def train_generator(self, noise):
        """训练生成器"""
        batch_size = noise.size(0)
        
        # 生成样本
        fake_data = self.generator(noise)
        
        # 对生成的样本进行判别
        output = self.discriminator(fake_data)
        
        # 生成器希望判别器将假样本误分类为真样本
        real_labels = torch.ones(batch_size, 1).to(noise.device)
        
        # 计算生成器损失
        g_loss = F.binary_cross_entropy(output, real_labels)
        
        return g_loss

    def adjust_gan_weight(self, original_loss, gan_loss):
        """自适应权重调整策略"""
        # 记录损失
        self.original_loss_history.append(original_loss.item())
        self.gan_loss_history.append(gan_loss.item())
        
        # 计算损失比例
        loss_ratio = abs(gan_loss.item()) / (abs(original_loss.item()) + 1e-8)
        
        # 记录总损失
        total_loss = original_loss.item() + self.gan_weight * gan_loss.item()
        self.loss_history.append(total_loss)
        
        # 更新轮数计数
        self.epoch_count += 1
        
        if len(self.loss_history) > self.window_size:
            self.loss_history.pop(0)
            
            # 计算损失趋势
            loss_trend = (self.loss_history[-1] - self.loss_history[0]) / (abs(self.loss_history[0]) + 1e-8)
            
            # 根据损失趋势调整权重
            if loss_trend > 0:  # 损失在增加
                adjust_factor = max(0.9, 1 - loss_trend)
                self.gan_weight *= adjust_factor
            else:  # 损失在减小
                if loss_ratio < 1.0:  # GAN损失合理
                    adjust_factor = min(1.1, 1 + abs(loss_trend))
                    self.gan_weight *= adjust_factor
        
        # 确保权重在合理范围内
        self.gan_weight = max(self.min_gan_weight, min(self.max_gan_weight, self.gan_weight))
        
        # 记录当前权重和详细信息
        self.weight_history.append({
            'epoch': self.epoch_count,
            'weight': self.gan_weight,
            'original_loss': original_loss.item(),
            'gan_loss': gan_loss.item(),
            'loss_ratio': loss_ratio,
            'loss_trend': loss_trend if len(self.loss_history) > self.window_size else 0
        })
        
        # 每10轮打印一次详细信息
        if self.epoch_count % 10 == 0:
            print(f"\n[Epoch {self.epoch_count}]")
            print(f"GAN Weight: {self.gan_weight:.6f}")
            print(f"Original Loss: {original_loss.item():.6f}")
            print(f"GAN Loss: {gan_loss.item():.6f}")
            print(f"Loss Ratio: {loss_ratio:.6f}")
            if len(self.loss_history) > self.window_size:
                print(f"Loss Trend: {loss_trend:.6f}")
        
        return self.gan_weight

    def get_weight_history(self):
        """获取详细的权重历史记录"""
        return self.weight_history

    def contrastive_loss(self, pos_sim, neg_sim):
        """计算对比损失
        
        Args:
            pos_sim: 正样本对的相似度矩阵
            neg_sim: 负样本对的相似度矩阵
        """
        # 确保输入是密集张量
        if pos_sim.is_sparse:
            pos_sim = pos_sim.to_dense()
        if neg_sim.is_sparse:
            neg_sim = neg_sim.to_dense()
            
        # 计算分母（所有样本对的相似度之和）
        denominator = pos_sim.sum(dim=1) + neg_sim.sum(dim=1)
        denominator = torch.clamp(denominator, min=1e-7)  # 防止除零
        
        # 计算分子（正样本对的相似度）
        numerator = pos_sim.diag()
        
        # 计算损失
        loss = -torch.log(numerator / denominator).mean()
        
        return loss

    def forward(self, pos, neg, pos_mask=None):
        """前向传播
        
        Args:
            pos: 正样本对
            neg: 负样本对
            pos_mask: 正样本对的掩码，可选
        """
        return self._contrastive_forward(pos, neg, pos_mask=pos_mask)
