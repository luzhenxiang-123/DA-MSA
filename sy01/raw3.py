from torch import nn
from transformers import BertModel
from torch.nn import CrossEntropyLoss, L1Loss, MSELoss

import torch.utils.checkpoint
import torch

# params
beta = 1e-5

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

Bert_PATH = 'pretrain-model/bert/bert-base-uncased'
from models.transformer import TransformerEncoder
# !!!
from models.id2_transformer import union_model
from models.m3 import up_dowm_fu



class audio_guided(nn.Module):
    def __init__(self):
        super(audio_guided, self).__init__()
        self.abstract_fusion_moudle = up_dowm_fu()

    def forward(self, x, y):
        audio_f = self.abstract_fusion_moudle(x, y)
        return audio_f


class EmibModel(nn.Module):
    def __init__(self, dim,dropout_rate=0.4):
        super(EmibModel, self).__init__()

        self.bert_model = BertModel.from_pretrained(Bert_PATH)
        self.dim = dim

        self.down_dim = 128

        self.down_text = nn.Linear(in_features=self.dim, out_features=self.down_dim)  # [32,50,256]
        self.down_audio = nn.Linear(in_features=74, out_features=self.down_dim)
        self.down_video = nn.Linear(in_features=35, out_features=self.down_dim)

        self.encoder_text = TransformerEncoder(self.down_dim, num_heads=8, layers=3)
        self.encoder_video = TransformerEncoder(self.down_dim, num_heads=8, layers=3)
        self.encoder_audio = TransformerEncoder(self.down_dim, num_heads=8, layers=3)

        self.audio_text = audio_guided()
        self.audio_video = audio_guided()

        # 整合
        self.union_module = union_model(embed_dim=128, num_heads=8, layers=3)

        self.pooling = nn.AdaptiveAvgPool1d(output_size=1)

        self.classifier = nn.Sequential(
            nn.Linear(self.down_dim, 1)
        )

        self._reset_parameters()

    def loss_function(self, y_pred, y_ture):
        loss_fct = L1Loss()

        CE = loss_fct(y_pred, y_ture.long().view(-1, ))

        return beta + CE

    def forward(self, input_ids, attention_mask, audio, video, label_ids):
        text = self.bert_model(input_ids, attention_mask=attention_mask)
        text = text.last_hidden_state  #

        # 将text,audio,video 降维
        text_union = self.down_text(text)  # [32,50,down_dim]
        audio_union = self.down_audio(audio)
        video_union = self.down_video(video)

        # encoder
        text_after_encoder =  self.encoder_text(text_union)
        video_after_encoder = self.encoder_video(video_union)
        audio_after_encoder = self.encoder_audio(audio_union)

        # 只取audio作为补充特征
        audio_add = audio_after_encoder[:, -1, :]
        video_add = video_after_encoder[:, -1, :]
        text_add = text_after_encoder[:, -1, :]

        # [b,s,d]
        audio_video = self.audio_text(audio_after_encoder, video_after_encoder)  # torch.Size([32, 128, 1024]) b,d,s
        audio_text = self.audio_video(audio_after_encoder, text_after_encoder)

        # b,d,s->b,s,d
        audio_video = audio_video.permute(0, 2, 1)  # ([32,1024,  128])
        audio_text = audio_text.permute(0, 2, 1)

        fusion = self.union_module(audio_video, audio_text)  # torch.Size([32, 1024, 128])

        output_after_encoder = fusion.permute(0, 2, 1)
        output = self.pooling(output_after_encoder)
        output = output.permute(0, 2, 1)
        output = output.squeeze(1)  # 16,256
        output = output + audio_add + video_add + text_add

        output = self.classifier(output)

        dict = {
            'output': output,
        }
        return dict

    def _reset_parameters(self):
        # 对 BERT 模型权重不做初始化处理，因为它是预训练模型
        nn.init.xavier_uniform_(self.down_text.weight)
        nn.init.constant_(self.down_text.bias, 0)

        nn.init.xavier_uniform_(self.down_audio.weight)
        nn.init.constant_(self.down_audio.bias, 0)

        nn.init.xavier_uniform_(self.down_video.weight)
        nn.init.constant_(self.down_video.bias, 0)


if __name__ == '__main__':
    model = EmibModel(768)
    pass
#  encoder 3,3,down_dim*3 batch_size=64 dim=512 不行
