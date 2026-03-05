import time
import numpy as np
# from models.idear2_CH.SIMS import EmibModel  #
from models.idear2_CH.p4_3simv2 import EmibModel
import logging
from torch.nn import L1Loss
from data_utils import get_data_loader_SIMS
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, f1_score
from datetime import datetime
import random

import torch
from torch.nn.utils import clip_grad_norm_
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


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
    def __init__(self, patience, verbose, save_model_path, logger, delta=0.0):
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


def test_score_model(preds, label):
    """
    计算各种评估指标，包括 F1 分数、多分类准确率和皮尔逊相关系数。

    参数：
    - preds (list or array-like): 预测值。
    - label (list or array-like): 真实标签。

    返回：
    - f_score (float): 加权 F1 分数。
    - mult_a2 (float): 二分类准确率。
    - corr (float): 皮尔逊相关系数。
    - mult_a3 (float): 三分类准确率。
    - mult_a5 (float): 五分类准确率。
    """
    preds = np.array(preds)
    label = np.array(label)

    # 检查输入中是否存在 NaN 或 Inf
    if np.isnan(preds).any():
        print("Warning: NaN detected in preds or labels.")

    # 裁剪预测值和真实值到 [-1, 1]
    test_preds = np.clip(preds, a_min=-1.0, a_max=1.0)
    test_truth = np.clip(label, a_min=-1.0, a_max=1.0)

    # 定义类别阈值并分配类别标签
    def assign_classes(values, thresholds):
        classes = np.zeros_like(values)
        for i in range(len(thresholds) - 1):
            lower, upper = thresholds[i], thresholds[i + 1]
            classes += ((values > lower) & (values <= upper)) * i
        return classes.astype(int)

    # 二分类
    ms_2 = [-1.01, 0.0, 1.01]
    test_preds_a2 = assign_classes(test_preds, ms_2)
    test_truth_a2 = assign_classes(test_truth, ms_2)

    # 三分类
    ms_3 = [-1.01, -0.1, 0.1, 1.01]
    test_preds_a3 = assign_classes(test_preds, ms_3)
    test_truth_a3 = assign_classes(test_truth, ms_3)

    # 五分类
    ms_5 = [-1.01, -0.7, -0.1, 0.1, 0.7, 1.01]
    test_preds_a5 = assign_classes(test_preds, ms_5)
    test_truth_a5 = assign_classes(test_truth, ms_5)

    # 计算皮尔逊相关系数
    if np.std(test_preds) == 0 or np.std(test_truth) == 0:
        corr = 0.0  # 避免除以零
    else:
        corr_matrix = np.corrcoef(test_preds, test_truth)
        corr = corr_matrix[0, 1]

    # 计算多分类准确率
    mult_a2 = multiclass_acc(test_preds_a2, test_truth_a2)
    mult_a3 = multiclass_acc(test_preds_a3, test_truth_a3)
    mult_a5 = multiclass_acc(test_preds_a5, test_truth_a5)

    # 计算 F1 分数（基于二分类）
    f_score = f1_score(test_truth_a2, test_preds_a2, average='weighted')

    return f_score, mult_a2, corr, mult_a3, mult_a5


def train(train_dataloaders, test_dataloaders, valid_dataloaders, num_epochs, save_model_path, log_file):
    logger = setup_logger(log_file)

    re = [round(x, 2) for x in [i  for i in range(1, 20)]]
    lr = 0.000001
    weight_decay = 1e-6
    logger.info(f'learning rate: {lr}, betas: {0.9, 0.999}, weight_decay: {weight_decay}')
    for lambda_l1 in re:
        logger.info(f"Starting training with re: {lambda_l1:}")
        model = EmibModel(dim=768)
        model = model.to(device)
        model.train()

        early_stopping = EarlyStopping(patience=12, verbose=True, save_model_path=save_model_path, logger=logger)

        optimizer = AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=weight_decay)

        steps_per_epoch = len(train_dataloaders)
        # 总的训练步数
        total_steps = steps_per_epoch * num_epochs

        scheduler = get_linear_schedule_with_warmup(optimizer,
                                                    num_warmup_steps=100,
                                                    num_training_steps=total_steps
                                                    )

        loss_func = L1Loss()

        for epoch in range(num_epochs):

            model.train()

            preds = []
            labels = []
            epoch_loss = 0

            since = time.time()
            logger.info('Epoch {}/{}'.format(epoch + 1, num_epochs))
            logger.info('-' * 10)

            for batch in train_dataloaders:
                label = batch['label'].to(device)
                audio = batch['audio'].to(device)
                video = batch['video'].to(device)
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)

                res = model(input_ids, attention_mask, audio, video, label)
                output = res['output']

                # print(f'output:{output}')
                # print(f'label:{label}')
                output_loss = loss_func(output.view(-1), label.view(-1))  # fusionloss

                output_loss.backward()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                epoch_loss += output_loss.cpu().detach().item()
                output = np.squeeze(output.detach().cpu().numpy()).tolist()
                label = np.squeeze(label.detach().cpu().numpy()).tolist()

                preds.extend(output)
                labels.extend(label)

            train_f_score, train_acc2, train_corr, train_acc3, train_acc5 = test_score_model(preds, labels)
            train_loss = epoch_loss / len(train_dataloaders)

            test_mae, test_corr, test_acc2, test_mul_a3, test_mul_a5, test_f_score = eval(model, test_dataloaders)
            valid_mae, valid_corr, valid_acc2, valid_acc3, valid_acc5, valid_f_score = eval(model, valid_dataloaders)

            logger.info(f"train_loss: {train_loss:.4f} train_corr: {train_corr:.4f} "
                        f"train_f1: {train_f_score:.4f} train_acc2: {train_acc2:.4f}"
                        f"train_acc3: {train_acc3:.4f} train_acc5: {train_acc5:.4f}")

            logger.info(f"test_loss: {test_mae:.4f} test_corr: {test_corr:.4f} "
                        f"test_f1: {test_f_score:.4f} test_acc2: {test_acc2:.4f}"
                        f"test_acc3: {test_mul_a3:.4f} test_mul_a5: {test_mul_a5:.4f}")

            logger.info(f"valid_loss: {valid_mae:.4f} valid_corr: {valid_corr:.4f} "
                        f"valid_f1: {valid_f_score:.4f} valid_acc2: {valid_acc2:.4f}"
                        f"valid_acc3: {valid_acc3:.4f} valid_acc5: {valid_acc5:.4f}")

            time_elapsed = time.time() - since

            logger.info('Time elapsed {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
            if early_stopping(test_mae, model):
                logger.info("early stopping")
                break


def eval(model, dataloader):
    model.eval()
    loss_func = L1Loss()
    preds = []
    labels = []
    loss_total = 0
    with torch.no_grad():
        for batch in dataloader:
            label = batch['label'].to(device)
            audio = batch['audio'].to(device)
            video = batch['video'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            res = model(input_ids, attention_mask, audio, video, label)
            output = res['output']
            output_loss = loss_func(output.view(-1), label.view(-1))
            loss_total += output_loss.item()
            output = np.squeeze(output.detach().cpu().numpy()).tolist()
            label = np.squeeze(label.detach().cpu().numpy()).tolist()

            preds.extend(output)
            labels.extend(label)

        f_score, mult_a2, corr, mult_a3, mult_a5 = test_score_model(preds, labels)
        mae = loss_total / len(dataloader)
        return mae, corr, mult_a2, mult_a3, mult_a5, f_score


if __name__ == '__main__':
    seed_value = 619
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    train_data_loader = get_data_loader_SIMS('dataset/SIMSv2/simsv2_unaligned.pkl', mode='train')
    test_data_loader = get_data_loader_SIMS('dataset/SIMSv2/simsv2_unaligned.pkl', mode='test')
    valid_data_loader = get_data_loader_SIMS('dataset/SIMSv2/simsv2_unaligned.pkl', mode='valid')

    # train_data_loader = get_data_loader_SIMS('dataset/SIMS/unaligned_39.pkl', mode='train')
    # test_data_loader = get_data_loader_SIMS('dataset/SIMS/unaligned_39.pkl', mode='test')
    # valid_data_loader = get_data_loader_SIMS('dataset/SIMS/unaligned_39.pkl', mode='valid')


    current_time = datetime.now().date()
    # dataset_name = 'SIMS'
    dataset_name = 'SIMSv2'
    name = 'dim=128,union=336'
    save_model_path = f'output/{dataset_name}/ ' + str(current_time) + f'_{name}_{dataset_name}.pth'
    log_file_path = f'output/{dataset_name}/log_{current_time}_{name}_{dataset_name}.log'
    train(train_dataloaders=train_data_loader, test_dataloaders=test_data_loader, valid_dataloaders=valid_data_loader,
          num_epochs=200, save_model_path=save_model_path, log_file=log_file_path)
