import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class GaussianDenoise(nn.Module):
    def __init__(self, down_dim, kernel_size=3):
        super(GaussianDenoise, self).__init__()
        # 高斯卷积核
        self.kernel_size = kernel_size
        self.gaussian_filter = nn.Conv1d(in_channels=down_dim, out_channels=down_dim, kernel_size=kernel_size,
                                         padding=kernel_size // 2, groups=down_dim, bias=False)
        self._init_weights()

    def _init_weights(self):
        # 初始化高斯滤波器的权重为高斯核
        kernel = torch.tensor([[1., 2., 1.], [1., 2., 1.], [1., 2., 1.]], dtype=torch.float32)
        kernel /= kernel.sum()
        self.gaussian_filter.weight.data = kernel.view(1, 1, 9).repeat(self.gaussian_filter.in_channels, 1, 1)

    def forward(self, x):
        x = x.transpose(1, 2)  # [batch_size, seq_len, down_dim] -> [batch_size, down_dim, seq_len]
        x = self.gaussian_filter(x)
        x = x.transpose(1, 2)  # [batch_size, down_dim, seq_len] -> [batch_size, seq_len, down_dim]
        return x


if __name__ == '__main__':
    pass
def swap(a,b):
    temp=a
    a=b
    b=temp

    return a,b
a = 10
b = 20
c,d=swap(a,b)
print(f"c={c},d={d}")