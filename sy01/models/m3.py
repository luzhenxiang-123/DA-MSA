import torch.nn as nn
import torch


class up_model(nn.Module):
    def __init__(self):
        super(up_model, self).__init__()

        self.s1 = nn.Sequential(
            nn.Linear(50, 128),
            nn.ReLU())
        self.s2 = nn.Sequential(nn.Linear(128, 256),
                                nn.ReLU(), )
        self.s3 = nn.Sequential(nn.Linear(256, 512),
                                nn.ReLU())
        self.s4 = nn.Sequential(nn.Linear(512, 1024),
                                nn.ReLU())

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
        # x_final_pooled=x_final_pooled.permute(0, 2, 1)
        return x_final_pooled


class down_model(nn.Module):
    def __init__(self):
        super(down_model, self).__init__()
        self.pooling_30 = nn.AdaptiveAvgPool1d(output_size=30)
        self.pooling_20 = nn.AdaptiveAvgPool1d(output_size=20)
        self.pooling_10 = nn.AdaptiveAvgPool1d(output_size=10)

        self.seq_linear50 = nn.Linear(50, 50)
        self.seq_linear_to_30 = nn.Linear(30, 30)
        self.seq_linear_to_20 = nn.Linear(20, 20)
        self.seq_linear_to_10 = nn.Linear(10, 10)

        #
        self.seq_linear1 = nn.Linear(30, 20)
        self.seq_linear2 = nn.Linear(50, 50)
        self.seq_linear3 = nn.Linear(100, 50)

    def forward(self, x):
        x = x.permute(0, 2, 1)  # 256,50
        x1 = self.seq_linear50(x)  # 256,50

        x2 = self.pooling_30(x)  # 256,30
        x2_1 = self.seq_linear_to_30(x2)  # 256,30

        x3 = self.pooling_20(x2)
        x3_1 = self.seq_linear_to_20(x3)

        x4 = self.pooling_10(x3)
        x4_1 = self.seq_linear_to_10(x4)  # 10

        x3_2 = torch.cat([x3_1, x4_1], dim=-1)  # 30

        x3_3 = self.seq_linear1(x3_2)  # 20
        x2_2 = torch.cat([x2_1, x3_3], dim=-1)  # 50
        x2_3 = self.seq_linear2(x2_2)
        x1_1 = torch.cat([x1, x2_3], dim=-1)  # 100
        x1_f = self.seq_linear3(x1_1)
        # x1_f = x1_f.permute(0, 2, 1)
        return x1_f


class up_dowm_fu(nn.Module):
    def __init__(self):
        super().__init__()
        self.down_model = down_model()
        self.up_model = up_model()
        self.final_pooling = nn.AdaptiveAvgPool1d(output_size=1024)

    def forward(self, x, y):
        x = self.up_model(x)
        y = self.down_model(y)
        fusion = torch.cat([x, y], dim=-1)
        # using  adptive
        fusion = self.final_pooling(fusion)
        return fusion


if __name__ == '__main__':
    x = torch.randn(32, 50, 128)
    y = torch.randn(32, 50, 128)
    up_dowm_fu = up_dowm_fu()
    a = up_dowm_fu(x, y)
    print(a.size())