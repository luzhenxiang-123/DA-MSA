import torch
import torch.nn as nn


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8):
        super(CrossAttention, self).__init__()
        # 投影层：将文本和图像特征映射到相同维度
        self.query_proj_text = nn.Linear(dim, dim)
        self.key_proj_image = nn.Linear(dim, dim)
        self.value_proj_image = nn.Linear(dim, dim)
        self.query_proj_image = nn.Linear(dim, dim)
        self.key_proj_text = nn.Linear(dim, dim)
        self.value_proj_text = nn.Linear(dim, dim)
        # MultiheadAttention 中的头数
        self.num_heads = num_heads
        self.dim = dim
        # 计算注意力得分后做缩放
        self.scale = dim ** -0.5


    def forward(self, text, image):
        # 将输入数据从 [batch_size, seq_len, dim] 转换为 [seq_len, batch_size, dim]
        text = text.permute(1, 0, 2)  # [seq_len, batch_size, dim]
        image = image.permute(1, 0, 2)  # [seq_len, batch_size, dim]
        # **第一步**：文本查询（Query）和图像键（Key）、值（Value）计算注意力
        Q_text = self.query_proj_text(text)  # [seq_len, batch_size, dim]
        K_image = self.key_proj_image(image)  # [seq_len, batch_size, dim]
        V_image = self.value_proj_image(image)  # [seq_len, batch_size, dim]
        # 计算 Q 和 K 的点积来得到注意力得分
        attn_scores_text_image = torch.matmul(Q_text,
                                              K_image.transpose(-2, -1)) * self.scale  # [seq_len, batch_size, seq_len]
        attn_weights_text_image = torch.softmax(attn_scores_text_image, dim=-1)  # [seq_len, batch_size, seq_len]
        weighted_image = torch.matmul(attn_weights_text_image, V_image)  # [seq_len, batch_size, dim]
        # **第二步**：图像查询（Query）和文本键（Key）、值（Value）计算注意力
        Q_image = self.query_proj_image(image)  # [seq_len, batch_size, dim]
        K_text = self.key_proj_text(text)  # [seq_len, batch_size, dim]
        V_text = self.value_proj_text(text)  # [seq_len, batch_size, dim]
        # 计算 Q 和 K 的点积来得到注意力得分
        attn_scores_image_text = torch.matmul(Q_image,
                                              K_text.transpose(-2, -1)) * self.scale  # [seq_len, batch_size, seq_len]
        attn_weights_image_text = torch.softmax(attn_scores_image_text, dim=-1)  # [seq_len, batch_size, seq_len]
        weighted_text = torch.matmul(attn_weights_image_text, V_text)  # [seq_len, batch_size, dim]

        return weighted_text,weighted_image




if __name__ == "__main__":
    pass
