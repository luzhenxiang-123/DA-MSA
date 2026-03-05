import torch.nn as nn
import torch


class up_model(nn.Module):
    def __init__(self, dropout_rate=0.2):
        super(up_model, self).__init__()

        self.s1 = nn.Sequential(
            nn.Linear(50, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        self.s2 = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        self.s3 = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        self.s4 = nn.Sequential(
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )

        self.pool1 = nn.AdaptiveAvgPool1d(output_size=128)
        self.pool2 = nn.AdaptiveAvgPool1d(output_size=256)
        self.pool3 = nn.AdaptiveAvgPool1d(output_size=512)
        self.pool4 = nn.AdaptiveAvgPool1d(output_size=1024)

    def forward(self, x):
        x = x.permute(0, 2, 1)

        x1_1 = self.s1(x)
        x1_cat = torch.cat([x, x1_1], dim=-1)
        x1_cat_pooled = self.pool1(x1_cat)

        x2_1 = self.s2(x1_cat_pooled)
        x2_cat = torch.cat([x1_cat_pooled, x2_1], dim=-1)
        x2_cat_pooled = self.pool2(x2_cat)

        x3_1 = self.s3(x2_cat_pooled)
        x3_cat = torch.cat([x2_cat_pooled, x3_1], dim=-1)
        x3_cat_pooled = self.pool3(x3_cat)

        x_final = self.s4(x3_cat_pooled)
        x_final = torch.cat([x3_cat_pooled, x_final], dim=-1)
        x_final_pooled = self.pool4(x_final)
        return x_final_pooled


class down_model(nn.Module):
    def __init__(self, dropout_rate=0.2):
        super(down_model, self).__init__()
        self.pooling_30 = nn.AdaptiveAvgPool1d(output_size=30)
        self.pooling_20 = nn.AdaptiveAvgPool1d(output_size=20)
        self.pooling_10 = nn.AdaptiveAvgPool1d(output_size=10)

        self.seq_linear50 = nn.Sequential(
            nn.Linear(50, 50),
            nn.Dropout(dropout_rate)
        )
        self.seq_linear_to_30 = nn.Sequential(
            nn.Linear(30, 30),
            nn.Dropout(dropout_rate)
        )
        self.seq_linear_to_20 = nn.Sequential(
            nn.Linear(20, 20),
            nn.Dropout(dropout_rate)
        )
        self.seq_linear_to_10 = nn.Sequential(
            nn.Linear(10, 10),
            nn.Dropout(dropout_rate)
        )

        self.seq_linear1 = nn.Sequential(
            nn.Linear(30, 20),
            nn.Dropout(dropout_rate)
        )
        self.seq_linear2 = nn.Sequential(
            nn.Linear(50, 50),
            nn.Dropout(dropout_rate)
        )
        self.seq_linear3 = nn.Sequential(
            nn.Linear(100, 50),
            nn.Dropout(dropout_rate)
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x1 = self.seq_linear50(x)

        x2 = self.pooling_30(x)
        x2_1 = self.seq_linear_to_30(x2)

        x3 = self.pooling_20(x2)
        x3_1 = self.seq_linear_to_20(x3)

        x4 = self.pooling_10(x3)
        x4_1 = self.seq_linear_to_10(x4)

        x3_2 = torch.cat([x3_1, x4_1], dim=-1)
        x3_3 = self.seq_linear1(x3_2)
        x2_2 = torch.cat([x2_1, x3_3], dim=-1)
        x2_3 = self.seq_linear2(x2_2)
        x1_1 = torch.cat([x1, x2_3], dim=-1)
        x1_f = self.seq_linear3(x1_1)
        return x1_f


class up_dowm_fu(nn.Module):
    def __init__(self, dropout_rate=0.4, use_layer_norm=True, use_residual=False):  # 禁用残差
        super().__init__()
        self.down_model = down_model(dropout_rate=dropout_rate)
        self.up_model = up_model(dropout_rate=dropout_rate)
        self.final_pooling = nn.AdaptiveAvgPool1d(output_size=1024)

        # 正则化参数
        self.dropout_rate = dropout_rate
        self.use_layer_norm = use_layer_norm
        self.use_residual = use_residual  # 设为False

        # 添加dropout层
        self.dropout = nn.Dropout(p=dropout_rate)

        # 添加LayerNorm
        if use_layer_norm:
            self.layer_norm = nn.LayerNorm(1024)
        # 添加可选的残差适配层
        if use_residual:
            self.residual_adapter = nn.Sequential(
                nn.Linear(1024, 1024),
                nn.ReLU(),
                nn.Dropout(dropout_rate * 0.5)  # 残差路径使用更低的dropout
            )

    def forward(self, x, y):
        x = self.up_model(x)
        y = self.down_model(y)

        fusion = torch.cat([x, y], dim=-1)
        fusion = self.final_pooling(fusion)

        # 应用残差连接（如果启用）
        if self.use_residual and hasattr(self, 'residual_adapter'):
            residual = self.residual_adapter(fusion)
            fusion = fusion + residual

        # 应用LayerNorm
        if hasattr(self, 'layer_norm'):
            fusion = self.layer_norm(fusion)

        # 在最终输出前应用dropout
        fusion = self.dropout(fusion)

        return fusion  # 直接返回，不添加复杂的残差连接


if __name__ == '__main__':
    # 测试修复后的代码
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    x = torch.randn(32, 50, 128).to(device)
    y = torch.randn(32, 50, 128).to(device)

    print("测试修复后的版本...")

    # 基础版本
    model_basic = up_dowm_fu(dropout_rate=0.3).to(device)
    a = model_basic(x, y)
    print(f"Basic model output size: {a.size()}")

    print("模型测试完成！维度问题已修复。")