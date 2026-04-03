import torch
import torch.nn as nn
import torch.optim as optim
# 1. 使用 GANs 生成更难的负样本
# 概念：
#
# 生成器（Generator）：负责生成负样本。
# 判别器（Discriminator）：负责区分生成的负样本和真实负样本，以提高生成器的生成能力。
# 目标：
#
# 通过生成具有挑战性的负样本，迫使对比学习模型更好地学习区分正样本和负样本，从而提升模型性能。
#
# 2. 具体实现步骤
# 2.1. 设计 GAN 结构
# 生成器（Generator）：接收一些潜在向量（通常是随机噪声）作为输入，生成负样本的特征表示。
# 判别器（Discriminator）：接收真实负样本和生成的负样本作为输入，输出其为真实样本的概率。

# 生成器
class Generator(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(Generator, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, z):
        """
        生成器前向传播函数
        
        Args:
            z: torch.Tensor [batch_size, input_dim]
                随机噪声输入
                
        Returns:
            x: torch.Tensor [batch_size, output_dim]
                生成的样本
        """
        x = self.relu(self.fc1(z))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# 判别器（用于对比损失）
class Discriminator(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(Discriminator, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim//2)
        self.fc3 = nn.Linear(hidden_dim//2, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return self.sigmoid(x)


def train_generator(
    generator,
    discriminator,
    dgl_graph=None,
    h_dict=None,
    labels=None,
    pos=None,
    num_epochs=100,
    lr=0.001,
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    writer=None,
    category=None
):
    """
    训练生成器，优化其目标是使其生成的负样本能够迷惑判别器。
    """
    # 将生成器和判别器转移到指定设备
    generator.to(device)
    discriminator.to(device)

    # 定义优化器
    optimizer = optim.Adam(generator.parameters(), lr=lr)

    # 定义损失函数
    adversarial_loss = nn.BCEWithLogitsLoss()  # 判别器的二元交叉熵损失

    batch_size = 128  # 设置一个合适的批次大小

    for epoch in range(num_epochs):
        generator.train()
        discriminator.eval()  # 固定判别器

        # 生成随机噪声
        z = torch.randn(batch_size, generator.input_dim, device=device)
        
        # 生成假样本
        fake_samples = generator(z)  # 输出维度应该是 [batch_size, hidden_dim]

        # 判别器对生成样本的输出
        discriminator_output_fake = discriminator(fake_samples)

        # 对抗损失：生成器希望判别器将假样本判定为真
        real_labels = torch.ones(batch_size, 1).to(device)
        g_loss = adversarial_loss(discriminator_output_fake, real_labels)

        # 反向传播和优化
        optimizer.zero_grad()
        g_loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{num_epochs}], Generator Loss: {g_loss.item():.4f}")

            if writer:
                writer.add_scalar('Generator/Loss', g_loss.item(), epoch)

    return generator

