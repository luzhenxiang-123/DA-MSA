import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import time
import numpy as np
import os
import logging
from dataset import MELDDataset

from torch.utils.data import DataLoader
from tqdm import tqdm  # 进度条库
from transformers import get_cosine_schedule_with_warmup
######
# from models.idear2.components._AIF import EmibModel
# from models.idear2.p4_3 import EmibModel  # 2025/3/28
# from models.idear2.meld import EmibModel  # 2025/3/28
# from models.idear2.p4_3mosi import EmibModel
# from models.idear2.Fusion_effect.Multiplication import EmibModel
#####

from models.idear3.raw3 import EmibModel
#from models.idear3.raw3 import EmibModelSimpleFusion as EmibModel

from torch.nn import L1Loss, CrossEntropyLoss
from data_utils import get_data_loader_mosei_mosi, get_data_loader_meld
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, f1_score
from datetime import datetime
import random

import torch
import torch.nn as nn

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 初始化日志记录
def setup_logger(log_file_path):
    logger = logging.getLogger("TrainingLogger")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(message)s')

    # 文件处理器
    file_handler = logging.FileHandler(log_file_path)
    file_handler.setFormatter(formatter)

    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger

# 早停
class EarlyStopping:
    def __init__(self, patience, verbose, save_model_path, logger, delta=0.001):
        """
        :param patience:等待多少个epoch没有提升性能才会停止训练
        :param verbose: 是否打印出每次验证集上性能提升或者退化的信息
        :param delta:定义性能提升的阈值，只有当性能改善超过delta才算改善
        """
        self.logger = logger
        self.patience = patience
        self.verbose = verbose
        self.delta = delta
        self.counter = 0  # 记录等待多少个epoch
        self.best_score = None  # 记录最佳性能
        self.early_stop = False  # 是否停止训练
        self.save_model_path = save_model_path

    def __call__(self, val_loss, model):
        if self.best_score is None:
            self.best_score = val_loss
            self.save_checkpoint(val_loss, model)
        elif val_loss > self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                # print(f'等待{self.counter}/{self.patience}个epoch 无性能提升......')
                self.logger.info(f'等待{self.counter}/{self.patience}个epoch 无性能提升......')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.save_checkpoint(val_loss, model)
            self.best_score = val_loss
            self.counter = 0
        return self.early_stop

    def save_checkpoint(self, val_loss, model):
        """
        :param val_loss:
        :param model:
        :return:
        """
        if self.verbose:
            self.logger.info(f'性能提升({self.best_score:.6f} --> {val_loss:.6f}). 保存模型......')
        torch.save(model.state_dict(), self.save_model_path)

def multiclass_acc(preds, truths):
    return np.sum(np.round(preds) == np.round(truths)) / float(len(truths))

# ================= 以下是被注释的旧评估函数（保留原样） =================
# def test_score_model(preds, label):
#     # 1. 确保数据格式正确
#     if isinstance(preds, list):
#         preds = np.array(preds)
#     if isinstance(label, list):
#         label = np.array(label)
#
#     # 2. 计算 MAE (新增) 和 Corr
#     mae = np.mean(np.abs(preds - label))
#     corr = np.corrcoef(preds, label)[0][1]
#
#     # 3. 计算 Acc-7 (保留您原本的逻辑)
#     preds_a7 = np.clip(preds, a_min=-3., a_max=3.)
#     label_a7 = np.clip(label, a_min=-3., a_max=3.)
#     mul_a7 = multiclass_acc(preds_a7, label_a7)
#
#     # 4. === 计算 Non-0 (不含0, 对应“高位”分数) ===
#     # 筛选出标签不为0的索引
#     non_zeros = np.array([i for i, e in enumerate(label) if e != 0], dtype=int)
#
#     # 初始化 Non-0 分数 (防止全是0导致报错)
#     acc_non0 = 0.0
#     f_score_non = 0.0
#
#     if len(non_zeros) > 0:
#         preds_non = preds[non_zeros]
#         label_non = label[non_zeros]
#
#         # Non-0 通常定义： >0 为正， <0 为负
#         preds_non_bin = (preds_non > 0)
#         label_non_bin = (label_non > 0)
#
#         acc_non0 = accuracy_score(label_non_bin, preds_non_bin)
#         f_score_non = f1_score(label_non_bin, preds_non_bin, average='weighted')
#
#     # 5. === 计算 Has-0 (含0, 对应“低位”分数) ===
#     # Has-0 通常定义： >=0 为正， <0 为负
#     binary_preds = (preds >= 0)
#     binary_label = (label >= 0)
#
#     acc2 = accuracy_score(binary_label, binary_preds)
#     f_score = f1_score(binary_label, binary_preds, average='weighted')
#
#     # 6. === 格式化输出 (核心修改) ===
#     # 拼接成 "低位/高位" 的字符串形式，例如 "83.97/85.82"
#     acc2_str = f"{acc2*100:.2f}/{acc_non0*100:.2f}"
#     f1_str   = f"{f_score*100:.2f}/{f_score_non*100:.2f}"
#
#     # 返回值顺序：Acc2字符串, F1字符串, MAE, Corr, Acc7
#     return acc2_str, f1_str, mae, corr, mul_a7

# ================= 以下是被注释的SIMS专用评估函数 =================
# #  核心修改：SIMS 专用评估指标计算函数
# # ==========================================
# def get_sims_metrics(preds, labels):
#     """
#     针对 SIMS 数据集计算 Acc-2, Acc-3, Acc-5, MAE, Corr
#     标签范围假设为 [-1, 1]
#     """
#     preds = np.array(preds)
#     labels = np.array(labels)
#
#     # 1. 回归指标
#     mae = np.mean(np.abs(preds - labels))
#     corr = np.corrcoef(preds, labels)[0][1]
#
#     # 2. Acc-2 (二分类)
#     # 标准做法：剔除 0 (中性)，只比较 >0 (正) 和 <0 (负)
#     non_zeros = labels != 0
#     preds_non_zeros = preds[non_zeros]
#     labels_non_zeros = labels[non_zeros]
#
#     if len(labels_non_zeros) > 0:
#         acc_2 = accuracy_score((labels_non_zeros > 0), (preds_non_zeros > 0))
#         f1_2 = f1_score((labels_non_zeros > 0), (preds_non_zeros > 0), average='weighted')
#     else:
#         acc_2 = 0
#         f1_2 = 0
#
#     # 3. Acc-3 (三分类)
#     # 区间: Negative [-1, -0.1], Neutral (-0.1, 0.1), Positive [0.1, 1]
#     def multiclass_3_map(x):
#         if x < -0.1: return 0 # Negative
#         if x > 0.1: return 2  # Positive
#         return 1              # Neutral
#
#     pred_3 = np.array([multiclass_3_map(x) for x in preds])
#     label_3 = np.array([multiclass_3_map(x) for x in labels])
#     acc_3 = accuracy_score(label_3, pred_3)
#
#     # 4. Acc-5 (五分类)
#     # 区间: StrongNeg [-1, -0.6], WeakNeg (-0.6, -0.2], Neu (-0.2, 0.2), WeakPos [0.2, 0.6), StrongPos [0.6, 1]
#     def multiclass_5_map(x):
#         if x <= -0.6: return 0  # Strong Negative
#         if x <= -0.2: return 1  # Weak Negative
#         if x < 0.2: return 2    # Neutral
#         if x < 0.6: return 3    # Weak Positive
#         return 4                # Strong Positive
#
#     pred_5 = np.array([multiclass_5_map(x) for x in preds])
#     label_5 = np.array([multiclass_5_map(x) for x in labels])
#     acc_5 = accuracy_score(label_5, pred_5)
#
#     return {
#         'mae': mae,
#         'corr': corr,
#         'acc_2': acc_2,
#         'f1_2': f1_2,
#         'acc_3': acc_3,
#         'acc_5': acc_5
#     }

# --- 【修改点 1】MELD 专用评估指标 ---
def get_meld_metrics(preds, labels):
    """
    针对 MELD 数据集计算 Weighted F1 和 Accuracy (7分类)
    """
    preds = np.array(preds)
    labels = np.array(labels)

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='weighted') # MELD 通常看 Weighted F1

    return {
        'acc': acc,
        'f1': f1
    }

# ================= 以下是被注释的旧训练函数（针对不同数据集） =================
# 这是mosei和mosi
# def train(train_dataloaders, test_dataloaders, valid_dataloaders, num_epochs, save_model_path, log_file):
#     logger = setup_logger(log_file)
#
#     max_grad_norm = 0.5       # 控制梯度爆炸
#
#     lambda_list = [1.0]
#     lr = 1e-5
#     weight_decay = 0.05
#     dropout_rate = 0.7
#     enhance_m3 = False  # 暂时禁用m3增强
#     lambda_l1 = 0.01  # 增加L1正则化强度
#
#     logger.info(f'learning rate: {lr}, betas: {0.9, 0.999}, weight_decay: {weight_decay}')
#
#
#     for lambda_l1 in lambda_list:
#         logger.info(f"Starting training with re: {lambda_l1:}")  # .2f
#
#
#         # model = EmibModel(dim=768,
#         #                   dropout_rate=dropout_rate,
#         #                  audio_dim=74,
#         #                  video_dim=35
#         # )
#
#         # 修改后 (MOSI 专用配置)
#         # model = EmibModel(
#         #     dim=768,
#         #     dropout_rate=dropout_rate,
#         #     audio_dim=5,    # <--- 对应您数据里的 5
#         #     video_dim=20    # <--- 对应您数据里的 20
#         # )
#
#          # === 修改后 (CH-SIMS 专用) ===
#         model = EmibModel(
#             dim=768,
#             dropout_rate=dropout_rate,
#             audio_dim=33,    # <--- 填入 25
#             video_dim=709    # <--- 填入 177
#         )
#
#         model = model.to(device)
#
#
#         # --- 启用分层学习率 (Layer-wise LR) ---
# #         BERT_LR = 1e-6    # BERT 核心层的微调学习率
# #         FUSION_LR = lr    # 融合层使用基础学习率 (5e-6)
#
# #         bert_params = list(model.bert_model.named_parameters())
# #         fusion_params = [
# #             (n, p) for n, p in model.named_parameters()
# #             if "bert_model" not in n and p.requires_grad
# #         ]
#
# #         # 定义不同参数组及其学习率
# #         no_decay = ['bias', 'LayerNorm.weight']
# #         optimizer_grouped_parameters = [
# #             # 1. BERT 权重 (低 LR)
# #             {'params': [p for n, p in bert_params if not any(nd in n for nd in no_decay)],
# #              'lr': BERT_LR,
# #              'weight_decay': weight_decay},
# #             # 2. BERT 偏置/LayerNorm (低 LR, 零 weight_decay)
# #             {'params': [p for n, p in bert_params if any(nd in n for nd in no_decay)],
# #              'lr': BERT_LR,
# #              'weight_decay': 0.0},
# #             # 3. 融合层权重 (高 LR)
# #             {'params': [p for n, p in fusion_params if not any(nd in n for nd in no_decay)],
# #              'lr': FUSION_LR,
# #              'weight_decay': weight_decay},
# #             # 4. 融合层偏置 (高 LR, 零 weight_decay)
# #             {'params': [p for n, p in fusion_params if any(nd in n for nd in no_decay)],
# #              'lr': FUSION_LR,
# #              'weight_decay': 0.0}
# #         ]
#
# #         # 使用新的参数组初始化优化器
# #         optimizer = AdamW(optimizer_grouped_parameters, eps=1e-9)
#
#
#
#         # 20
#         early_stopping = EarlyStopping(patience=10, verbose=True, save_model_path=save_model_path, logger=logger)
#
#         optimizer = AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=weight_decay,eps=1e-9)
#
#         steps_per_epoch = len(train_dataloaders)
#         # 总的训练步数
#         total_steps = steps_per_epoch * num_epochs
#
#
#         # 使用更保守的调度
#         scheduler = get_linear_schedule_with_warmup(optimizer,
#                                                     num_warmup_steps=100,
#                                                     num_training_steps=total_steps
#                                                    )
#
#         loss_func = L1Loss()
#         for epoch in range(num_epochs):
#             model.train()
#             preds = []
#             labels = []
#             epoch_loss = 0
#             since = time.time()
#             logger.info('Epoch {}/{}'.format(epoch + 1, num_epochs))
#             logger.info('-' * 10)
#             # 使用 tqdm 包裹 DataLoader 以显示进度条
#             train_dataloader_iter = tqdm(train_dataloaders, desc=f"Training Epoch {epoch + 1}/{num_epochs}")
#
#             for batch in train_dataloader_iter:
#                 label = batch['label'].to(device)
#
#                 # A.2 消融修改：将音频数据替换为零张量
#                 # audio = torch.zeros_like(batch['audio']).to(device)
#
#                 audio = batch['audio'].to(device)
#
#                 # --- A.3 修改：将视频张量替换为零张量 ---
#                 # video = torch.zeros_like(batch['video']).to(device) # 将视频数据归零
#
#                 video = batch['video'].to(device)
#                 input_ids = batch['input_ids'].to(device)
#                 # indexes = batch['input_ids'].view(-1)
#                 attention_mask = batch['attention_mask'].to(device)
#
#                 # ================= 🚑 【核心修复】插入在这里 =================
#                 # 强制将数据转为 float 类型（防止数据类型不匹配）
#                 audio = audio.float()
#                 video = video.float()
#
#                 # 方法：Instance Normalization (减均值，除方差)
#                 # 这能把所有数据强行拉回 [-1, 1] 左右的“舒适区”，防止爆炸
#                 eps = 1e-5 # 防止除以 0
#
#                 # 对 Audio 归一化
#                 a_mean = audio.mean(dim=(1, 2), keepdim=True)
#                 a_std = audio.std(dim=(1, 2), keepdim=True)
#                 audio = (audio - a_mean) / (a_std + eps)
#
#                 # 对 Video 归一化
#                 v_mean = video.mean(dim=(1, 2), keepdim=True)
#                 v_std = video.std(dim=(1, 2), keepdim=True)
#                 video = (video - v_mean) / (v_std + eps)
#
#                 res = model(input_ids, attention_mask, audio, video, label)
#                 output = res['output']
#                 output_loss = loss_func(output.view(-1), label.view(-1))  # fusionloss
#
#
#
#                 # L1 正则化 (修复版本 - 使用均值)
#                 l1_penalty_mean = 0.0
#                 total_elements = 0
#
#                 # 遍历 union_module 内部的所有参数
#                 for name, param in model.union_module.named_parameters():
#                 # for name, param in model.simple_fusion_linear.named_parameters(): # <-- 替换为 simple_fusion_linear
#                     # 仅对权重（weight）而非偏置（bias）进行 L1 正则化
#                     if 'weight' in name and param.requires_grad:
#                         l1_penalty_mean += torch.sum(torch.abs(param))
#                         total_elements += param.numel() # 记录参数元素总数
#                 # 计算平均 L1 范数
#                 if total_elements > 0:
#                     l1_penalty_mean /= total_elements
#
#                 # 将 L1 惩罚项（均值）加到主损失中
#                 # 现在 l1_penalty_mean 的值尺度应该与 MAE 损失（0.5左右）更接近
#                 output_loss += lambda_l1 * l1_penalty_mean
#
#                 output_loss.backward()
#                 torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
#                 optimizer.step()
#                 scheduler.step()
#                 optimizer.zero_grad()
#
#                 epoch_loss += output_loss.cpu().detach().item()
#                 output = np.squeeze(output.detach().cpu().numpy()).tolist()
#                 label = np.squeeze(label.detach().cpu().numpy()).tolist()
#
#                 preds.extend(output)
#                 labels.extend(label)
#
# #             train_score_non, train_f_score, train_acc_non0, train_acc, train_corr, train_mul_a7 = test_score_model(
# #                 preds,
# #                 labels)
# #             train_mae = epoch_loss / len(train_dataloaders)
#
# #             test_mae, test_corr, test_acc_non0, test_acc, test_mul_a7, test_f_score_non, test_f_score = eval(model,
# #                                                                                                              test_dataloaders)
# #             valid_mae, valid_corr, valid_acc_non0, valid_acc, valid_mul_a7, valid_f_score_non, valid_f_score = eval(
# #                 model,
# #                 valid_dataloaders)
#
# #             # 日志记录
# #             logger.info(f"train_loss: {train_mae:.4f} train_corr: {train_corr:.4f} "
# #                         f"train_f1_non: {train_score_non:.4f} train_f1: {train_f_score:.4f} "
# #                         f"train_acc2_non: {train_acc_non0:.4f} train_acc2: {train_acc:.4f} "
# #                         f"train_mul_a7: {train_mul_a7:.4f}")
#
# #             logger.info(f"test_loss: {test_mae:.4f} test_corr: {test_corr:.4f} "
# #                         f"test_f1_non: {test_f_score_non:.4f} test_f1: {test_f_score:.4f} "
# #                         f"test_acc2_non: {test_acc_non0:.4f} test_acc2: {test_acc:.4f} "
# #                         f"test_mul_a7: {test_mul_a7:.4f}")
#
# #             logger.info(f"valid_loss: {valid_mae:.4f} valid_corr: {valid_corr:.4f} "
# #                         f"valid_f1_non: {valid_f_score_non:.4f} valid_f1: {valid_f_score:.4f} "
# #                         f"valid_acc2_non: {valid_acc_non0:.4f} valid_acc2: {valid_acc:.4f} "
# #                         f"valid_mul_a7: {valid_mul_a7:.4f}")
#
#             # 计算训练集
#             train_acc2_str, train_f1_str, train_mae, train_corr, train_acc7 = test_score_model(preds, labels)
#
#             # 计算测试集 (假设 eval 函数也改好了，或者直接在这里调 test_score_model)
#             test_acc2_str, test_f1_str, test_mae, test_corr, test_acc7 = eval(model, test_dataloaders)
#
#             # 计算验证集
#             valid_acc2_str, valid_f1_str, valid_mae, valid_corr, valid_acc7 = eval(model, valid_dataloaders)
#
#             # --- 打印日志 (完美符合您的要求) ---
#             logger.info(f"Train | Loss: {train_mae:.4f} | Corr: {train_corr:.4f} | Acc-7: {train_acc7*100:.2f}% | Acc-2: {train_acc2_str} | F1: {train_f1_str}")
#
#             logger.info(f"Test  | Loss: {test_mae:.4f} | Corr: {test_corr:.4f} | Acc-7: {test_acc7*100:.2f}% | Acc-2: {test_acc2_str} | F1: {test_f1_str}")
#
#             logger.info(f"Valid | Loss: {valid_mae:.4f} | Corr: {valid_corr:.4f} | Acc-7: {valid_acc7*100:.2f}% | Acc-2: {valid_acc2_str} | F1: {valid_f1_str}")
#
#             time_elapsed = time.time() - since
#             # logger.info('Time elapsed {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
#             logger.info('Time elapsed {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
#             if early_stopping(test_mae, model):
#                 logger.info("early stopping")
#                 break

# 这是SIMS
# def train(train_dataloaders, test_dataloaders, valid_dataloaders, num_epochs, save_model_path, log_file):
#     logger = setup_logger(log_file)
#     loss_reg_func = L1Loss()
#     loss_cls_func = CrossEntropyLoss(label_smoothing=0.1)
#
#     # === 超参数设置 ===
#     BERT_LR = 1e-5
#     FUSION_LR = 1e-4
#     weight_decay = 0.05
#
#     logger.info(f'Start SIMS Training | BERT_LR: {BERT_LR} | FUSION_LR: {FUSION_LR} | WD: {weight_decay}')
#
#     # 初始化模型
#     model = EmibModel(
#         dim=768,
#         dropout_rate=0.7,
#         audio_dim=33,
#         video_dim=709
#     )
#     model = model.to(device)
#
#     # === 优化器设置 (修复 filter 迭代器耗尽问题) ===
#     # 获取 BERT 参数的 ID 集合
#     bert_param_ids = list(map(id, model.bert_model.parameters()))
#
#     # 筛选出非 BERT 参数 (Fusion 参数)
#     fusion_params = filter(lambda p: id(p) not in bert_param_ids, model.parameters())
#
#     optimizer = AdamW([
#         {'params': model.bert_model.parameters(), 'lr': BERT_LR},
#         {'params': fusion_params, 'lr': FUSION_LR}
#     ], weight_decay=weight_decay)
#
#     # 调度器
#     steps_per_epoch = len(train_dataloaders)
#     total_steps = steps_per_epoch * num_epochs
#     # scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps*0.1), num_training_steps=total_steps)
#     scheduler = get_cosine_schedule_with_warmup(
#         optimizer,
#         num_warmup_steps=int(total_steps * 0.1),
#         num_training_steps=total_steps
#     )
#
#     early_stopping = EarlyStopping(patience=12, verbose=True, save_model_path=save_model_path, logger=logger)
#
#     for epoch in range(num_epochs):
#         model.train()
#         preds = []
#         labels = []
#         epoch_loss = 0
#
#         logger.info('-' * 20)
#         logger.info(f'Epoch {epoch + 1}/{num_epochs}')
#
#         for batch in tqdm(train_dataloaders, desc="Training"):
#             # 1. Label
#             if 'labels' in batch: label = batch['labels'].to(device).float()
#             else: label = batch['label'].to(device).float()
#
#             # 2. Audio & Video
#             audio = batch['audio'].to(device).float()
#             if 'vision' in batch: video = batch['vision'].to(device).float()
#             else: video = batch['video'].to(device).float()
#
#             # 数据清洗
#             audio = torch.nan_to_num(audio)
#             video = torch.nan_to_num(video)
#
#             # Instance Norm
#             eps = 1e-6
#             audio = (audio - audio.mean(dim=1, keepdim=True)) / (audio.std(dim=1, keepdim=True) + eps)
#             video = (video - video.mean(dim=1, keepdim=True)) / (video.std(dim=1, keepdim=True) + eps)
#
#             # 再次清洗
#             audio = torch.nan_to_num(audio)
#             video = torch.nan_to_num(video)
#
#             # 3. Text
#             if 'text' in batch: input_ids = batch['text'].to(device)
#             elif 'input_ids' in batch: input_ids = batch['input_ids'].to(device)
#
#             if 'attention_mask' in batch: attention_mask = batch['attention_mask'].to(device)
#             else: attention_mask = (input_ids != 0).long().to(device)
#
#             if label.dim() == 1:
#                 label = label.unsqueeze(1)
#
#             # # 制作分类标签 (映射规则: < -0.1 -> 0, > 0.1 -> 2, 中间 -> 1)
#             # label_cls = torch.zeros_like(label).long().squeeze()
#             # label_cls[label.squeeze() < -0.1] = 0
#             # label_cls[(label.squeeze() >= -0.1) & (label.squeeze() <= 0.1)] = 1
#             # label_cls[label.squeeze() > 0.1] = 2
#             # label_cls = label_cls.to(device)
#
#             # === 新增：制作 5 分类标签 ===
#             # 映射规则 (CH-SIMS 标准):
#             # 0: 强负 (<= -0.6)
#             # 1: 弱负 (-0.6 < x <= -0.2)
#             # 2: 中性 (-0.2 < x < 0.2)
#             # 3: 弱正 (0.2 <= x < 0.6)
#             # 4: 强正 (>= 0.6)
#
#             raw_lbl = label.squeeze()
#             label_cls = torch.zeros_like(raw_lbl).long()
#
#             # 先默认全设为 2 (中性)
#             label_cls[:] = 2
#
#             # 覆盖其他类别
#             label_cls[raw_lbl <= -0.6] = 0
#             label_cls[(raw_lbl > -0.6) & (raw_lbl <= -0.2)] = 1
#             label_cls[(raw_lbl >= 0.2) & (raw_lbl < 0.6)] = 3
#             label_cls[raw_lbl >= 0.6] = 4
#
#             label_cls = label_cls.to(device)
#
#             # === 前向传播 ===
#             res = model(input_ids, attention_mask, audio, video)
#             output_reg = res['output']      # 回归预测
#             output_cls = res['output_cls']  # 分类预测 (Logits)
#
#             # === 计算 Loss ===
#             loss_reg = loss_reg_func(output_reg, label)       # 回归损失
#             loss_cls = loss_cls_func(output_cls, label_cls)   # 分类损失
#
#             # 联合 Loss
#             output_loss = loss_reg + 1.0 * loss_cls
#
#             # === 反向传播 (关键修复点) ===
#             optimizer.zero_grad() # 1. 先清零梯度
#             output_loss.backward() # 2. 计算一次梯度 (且仅一次)
#
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) # 梯度裁剪
#
#             optimizer.step() # 3. 更新参数
#             scheduler.step() # 4. 更新学习率
#
#             epoch_loss += output_loss.item()
#
#             output = output_reg.detach().cpu().numpy().reshape(-1).tolist()
#             label_cpu = label.detach().cpu().numpy().reshape(-1).tolist()
#             preds.extend(output)
#             labels.extend(label_cpu)
#
#         train_res = get_sims_metrics(preds, labels)
#
#         # 验证和测试
#         test_res = eval_step(model, test_dataloaders)
#         valid_res = eval_step(model, valid_dataloaders)
#
#         def format_log(stage, res):
#             return (f"{stage} | Loss: {res['mae']:.4f} | "
#                     f"Acc-2: {res['acc_2']*100:.2f}% | F1: {res['f1_2']*100:.2f}% | "
#                     f"Acc-3: {res['acc_3']*100:.2f}% | Acc-5: {res['acc_5']*100:.2f}% | "
#                     f"Corr: {res['corr']:.4f}")
#
#         logger.info(format_log("Train", train_res))
#         logger.info(format_log("Test ", test_res))
#         logger.info(format_log("Valid", valid_res))
#
#         if early_stopping(valid_res['mae'], model):
#             break

# 这是mosei和mosi
# def eval(model, dataloader):
#     model.eval()
#     loss_func = L1Loss()
#     preds = []
#     labels = []
#     loss_total = 0
#
#     with torch.no_grad():
#         for batch in dataloader:
#             label = batch['label'].to(device)
#             audio = batch['audio'].to(device)
#             video = batch['video'].to(device)
#             input_ids = batch['input_ids'].to(device)
#             attention_mask = batch['attention_mask'].to(device)
#
#             # === 归一化 (务必保留) ===
#             audio = audio.float()
#             video = video.float()
#             eps = 1e-5
#             a_mean = audio.mean(dim=(1, 2), keepdim=True)
#             a_std = audio.std(dim=(1, 2), keepdim=True)
#             audio = (audio - a_mean) / (a_std + eps)
#             v_mean = video.mean(dim=(1, 2), keepdim=True)
#             v_std = video.std(dim=(1, 2), keepdim=True)
#             video = (video - v_mean) / (v_std + eps)
#
#             res = model(input_ids, attention_mask, audio, video, label)
#             output = res['output']
#
#             output_loss = loss_func(output.view(-1), label.view(-1))
#             loss_total += output_loss.item()
#
#             output = np.squeeze(output.detach().cpu().numpy()).tolist()
#             label = np.squeeze(label.detach().cpu().numpy()).tolist()
#
#             # 兼容处理：如果 output/label 只是单个数字而不是列表
#             if not isinstance(output, list): output = [output]
#             if not isinstance(label, list): label = [label]
#
#             preds.extend(output)
#             labels.extend(label)
#
#         # f_score_non, f_score, acc_non0, acc, corr, mul_a7 = test_score_model(preds, labels)
#         acc2_str, f1_str, mae, corr, acc7 = test_score_model(preds, labels)
#
#         model.train()
#
#         mae = loss_total / len(dataloader)
#
#         # return mae, corr, acc_non0, acc, mul_a7, f_score_non, f_score
#         return acc2_str, f1_str, mae, corr, acc7

# 这是SIMS
# def eval_step(model, dataloader):
#     model.eval()
#     preds = []
#     labels = []
#     with torch.no_grad():
#         for batch in dataloader:
#             if 'labels' in batch: label = batch['labels'].to(device).float()
#             else: label = batch['label'].to(device).float()
#
#             audio = batch['audio'].to(device).float()
#             if 'vision' in batch: video = batch['vision'].to(device).float()
#             else: video = batch['video'].to(device).float()
#
#             # 保持与 Train 一致的预处理
#             audio = torch.nan_to_num(audio)
#             video = torch.nan_to_num(video)
#             eps = 1e-6
#             audio = (audio - audio.mean(dim=1, keepdim=True)) / (audio.std(dim=1, keepdim=True) + eps)
#             video = (video - video.mean(dim=1, keepdim=True)) / (video.std(dim=1, keepdim=True) + eps)
#             audio = torch.nan_to_num(audio)
#             video = torch.nan_to_num(video)
#
#             if 'text' in batch: input_ids = batch['text'].to(device)
#             elif 'input_ids' in batch: input_ids = batch['input_ids'].to(device)
#
#             if 'attention_mask' in batch: attention_mask = batch['attention_mask'].to(device)
#             else: attention_mask = (input_ids != 0).long().to(device)
#
#             # 这里的 res 会包含 output_cls，但在 eval 中我们主要看 output_reg 的效果
#             res = model(input_ids, attention_mask, audio, video)
#             output = res['output']
#
#             output = output.detach().cpu().numpy().reshape(-1).tolist()
#             label = label.detach().cpu().numpy().reshape(-1).tolist()
#             preds.extend(output)
#             labels.extend(label)
#
#     model.train()
#     return get_sims_metrics(preds, labels)

# ================= 当前激活的 MELD 训练函数 =================
def train(train_loader, test_loader, valid_loader, num_epochs, save_model_path, log_file):
    logger = setup_logger(log_file)

    # MELD 是 7 分类任务，只用交叉熵损失
    loss_cls_func = nn.CrossEntropyLoss(label_smoothing=0.1)

    # === 超参数设置 ===
    BERT_LR = 1e-5
    FUSION_LR = 1e-4
    weight_decay = 0.05

    logger.info(f'Start MELD Training | BERT_LR: {BERT_LR} | FUSION_LR: {FUSION_LR} | WD: {weight_decay}')

    # === 【修改点 3】模型初始化 ===
    # MELD 的视频特征维度是你刚才看到的 1024
    # 音频维度如果不用可以设为 0，或者根据实际情况填
    model = EmibModel(
        dim=768,
        dropout_rate=0.5,
        audio_dim=0,     # 假设暂时没用音频，或者填入真实音频维度
        video_dim=1024   # 根据 dataset.py 的输出
    )
    model = model.to(device)

    # === 优化器 (保持原样) ===
    bert_param_ids = list(map(id, model.bert_model.parameters()))
    fusion_params = filter(lambda p: id(p) not in bert_param_ids, model.parameters())

    optimizer = AdamW([
        {'params': model.bert_model.parameters(), 'lr': BERT_LR},
        {'params': fusion_params, 'lr': FUSION_LR}
    ], weight_decay=weight_decay)

    # 调度器
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * num_epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps
    )

    # 早停策略
    early_stopping = EarlyStopping(patience=10, verbose=True, save_model_path=save_model_path, logger=logger)

    for epoch in range(num_epochs):
        model.train()
        preds_list = []
        labels_list = []
        epoch_loss = 0

        logger.info('-' * 20)
        logger.info(f'Epoch {epoch + 1}/{num_epochs}')

        # MELD 的 batch 简单很多
        for batch_features, batch_labels in tqdm(train_loader, desc="Training"):

            # 1. 获取数据 (根据 dataset.py 的返回)
            # feature shape: [batch, 1, 1024] -> 需要 squeeze 变成 [batch, 1024] 吗？
            # 这取决于你的模型 EmibModel 接受什么输入。
            # 假设模型接受 (batch, seq_len, dim)，则保留维度；
            # 如果模型接受 (batch, dim)，则需要 squeeze。
            video = batch_features.to(device)
            label = batch_labels.to(device)

            # 构造假的音频/文本 (如果你没有对应的 tokenizer 处理)
            # 这里假设你需要传入 input_ids。因为 dataset.py 里还没有返回文本 input_ids
            # 你需要在 dataset.py 里加上文本处理，或者这里暂时用假的
            # =======================================================
            # ⚠️ 注意：这里假设你的 dataset.py 已经返回了 input_ids
            # 如果没有，你需要修改 dataset.py 加上 tokenizer
            # =======================================================
            input_ids = torch.zeros((label.size(0), 50), dtype=torch.long).to(device) # 临时占位
            attention_mask = torch.ones((label.size(0), 50), dtype=torch.long).to(device)
            audio = torch.zeros((label.size(0), 1, 33)).to(device) # 临时占位

            # 前向传播
            # 假设模型输出 res['output_cls'] 是 [batch, 7] 的 logits
            res = model(input_ids, attention_mask, audio, video)
            output_cls = res['output_cls']

            # 计算 Loss (MELD 只需要分类 Loss)
            loss = loss_cls_func(output_cls, label)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()

            # 记录预测结果 (取 argmax 得到类别 0-6)
            preds = torch.argmax(output_cls, dim=1).cpu().numpy().tolist()
            labels = label.cpu().numpy().tolist()

            preds_list.extend(preds)
            labels_list.extend(labels)

        # 计算训练集指标
        train_res = get_meld_metrics(preds_list, labels_list)
        train_res['loss'] = epoch_loss / len(train_loader)

        # 验证和测试
        test_res = eval_step(model, test_loader)
        valid_res = eval_step(model, valid_loader)

        def format_log(stage, res):
            return (f"{stage} | Loss: {res.get('loss', 0):.4f} | "
                    f"Acc: {res['acc']*100:.2f}% | F1: {res['f1']*100:.2f}%")

        logger.info(format_log("Train", train_res))
        logger.info(format_log("Test ", test_res))
        logger.info(format_log("Valid", valid_res))

        # 使用 Loss 作为早停指标
        if early_stopping(valid_res['loss'], model):
            break

def eval_step(model, dataloader):
    model.eval()
    preds_list = []
    labels_list = []
    total_loss = 0
    loss_func = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch_features, batch_labels in dataloader:
            video = batch_features.to(device)
            label = batch_labels.to(device)

            # 临时占位 (同上)
            input_ids = torch.zeros((label.size(0), 50), dtype=torch.long).to(device)
            attention_mask = torch.ones((label.size(0), 50), dtype=torch.long).to(device)
            audio = torch.zeros((label.size(0), 1, 33)).to(device)

            res = model(input_ids, attention_mask, audio, video)
            output_cls = res['output_cls']

            loss = loss_func(output_cls, label)
            total_loss += loss.item()

            preds = torch.argmax(output_cls, dim=1).cpu().numpy().tolist()
            labels = label.cpu().numpy().tolist()

            preds_list.extend(preds)
            labels_list.extend(labels)

    model.train()
    metrics = get_meld_metrics(preds_list, labels_list)
    metrics['loss'] = total_loss / len(dataloader)
    return metrics

if __name__ == '__main__':
    seed_value = 619
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 注释掉的旧数据集加载代码（保留原样）
    # train_data_loader = get_data_loader_mosei_mosi('dataset/mosei/aligned_50.pkl', mode='train')
    # test_data_loader = get_data_loader_mosei_mosi('dataset/mosei/aligned_50.pkl', mode='test')
    # valid_data_loader = get_data_loader_mosei_mosi('dataset/mosei/aligned_50.pkl', mode='valid')
    #
    # train_data_loader = get_data_loader_mosei_mosi('dataset/mosi/aligned_50.pkl', mode='train')
    # test_data_loader = get_data_loader_mosei_mosi('dataset/mosi/aligned_50.pkl', mode='test')
    # valid_data_loader = get_data_loader_mosei_mosi('dataset/mosi/aligned_50.pkl', mode='valid')
    #
    # train_data_loader = get_data_loader_mosei_mosi('dataset/SIMS/sims_final_fixed.pkl', mode='train')
    # test_data_loader = get_data_loader_mosei_mosi('dataset/SIMS/sims_final_fixed.pkl', mode='test')
    # valid_data_loader = get_data_loader_mosei_mosi('dataset/SIMS/sims_final_fixed.pkl', mode='valid')

    # MELD 数据集路径
    pkl_path = '/root/autodl-tmp/sy01/dataset/MELD/meld_data_0610.pkl'
    train_tsv = '/root/autodl-tmp/sy01/dataset/MELD/train.tsv'
    dev_tsv   = '/root/autodl-tmp/sy01/dataset/MELD/valid.tsv'
    test_tsv  = '/root/autodl-tmp/sy01/dataset/MELD/test.tsv'

    print(f"正在加载训练集: {train_tsv} ...")
    train_ds = MELDDataset(pkl_path, train_tsv, mode='train')
    print(f"正在加载验证集: {dev_tsv} ...")
    valid_ds = MELDDataset(pkl_path, dev_tsv, mode='dev')
    print(f"正在加载测试集: {test_tsv} ...")
    test_ds = MELDDataset(pkl_path, test_tsv, mode='test')

    batch_size = 32
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    current_time = datetime.now().date()
    dataset_name = 'MELD'
    # dataset_name = 'SIMS'
    # dataset_name = 'mosi'
    # dataset_name = 'mosei'

    if not os.path.exists(f'output/{dataset_name}'):
        os.makedirs(f'output/{dataset_name}')

    save_model_path = f'output/{dataset_name}/' + str(current_time) + f'{dataset_name}.pth'
    log_file_path = f'output/{dataset_name}/'  + f'log_{current_time}.log'
    # log_file_path = f'output/{dataset_name}/' + '/components/' + f'log_{current_time}_{name}.log'

    # 注意：这里使用正确的数据加载器变量名
    train(train_loader=train_loader, test_loader=test_loader, valid_loader=valid_loader,
          num_epochs=100, save_model_path=save_model_path, log_file=log_file_path)