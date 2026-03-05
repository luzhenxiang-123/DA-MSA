import time
import numpy as np
import os
import logging

from torch.utils.data import DataLoader
from tqdm import tqdm  # 进度条库

# from models.idear2.components._AIF import EmibModel
# from models.idear2.p4_3 import EmibModel  # 2025/3/28
from models.idear2.meld import EmibModel  # 2025/3/28
# from models.idear2.p4_3mosi import EmibModel
# from models.idear2.Fusion_effect.Multiplication import EmibModel


from torch.nn import L1Loss
from data_utils import get_data_loader_mosei_mosi, get_data_loader_meld
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, f1_score
from datetime import datetime
import random

import torch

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
    # 确保输入为numpy数组
    if isinstance(preds, list):
        preds = np.array(preds)
    if isinstance(label, list):
        label = np.array(label)

    # 截断到[-3, 3]范围（假设原始任务是回归，需要离散化为分类）
    preds_clip = np.clip(preds, a_min=-3., a_max=3.)
    label_clip = np.clip(label, a_min=-3., a_max=3.)

    # 将连续值离散化为整数类别（例如：-3, -2, ..., 3）
    preds_class = np.round(preds_clip).astype(int)
    label_class = np.round(label_clip).astype(int)

    # 计算准确率（ACC）
    acc = accuracy_score(label_class, preds_class)

    # 计算加权F1（WF1）
    wf1 = f1_score(label_class, preds_class, average='weighted')

    return acc, wf1


def train(train_dataloaders, test_dataloaders, valid_dataloaders, num_epochs, save_model_path, log_file):
    logger = setup_logger(log_file)

    lambda_list = [round(x, 2) for x in [i for i in range(1, 20)]]
    lr = 0.00001
    weight_decay = 1e-6
    logger.info(f'learning rate: {1e-5}, betas: {0.9, 0.999}, weight_decay: {1e-6}')
    for lambda_l1 in lambda_list:
        logger.info(f"Starting training with re: {lambda_l1:}")  # .2f
        model = EmibModel(dim=768)
        model = model.to(device)
        model.train()
        # 20
        early_stopping = EarlyStopping(patience=10, verbose=True, save_model_path=save_model_path, logger=logger)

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
            # 使用 tqdm 包裹 DataLoader 以显示进度条
            train_dataloader_iter = tqdm(train_dataloaders, desc=f"Training Epoch {epoch + 1}/{num_epochs}")

            for batch in train_dataloader_iter:
                label = batch['label'].to(device)
                audio = batch['audio'].to(device)
                video = batch['video'].to(device)
                input_ids = batch['input_ids'].to(device)
                # indexes = batch['input_ids'].view(-1)
                attention_mask = batch['attention_mask'].to(device)

                res = model(input_ids, attention_mask, audio, video, label)
                output = res['output']

                output_loss = loss_func(output.view(-1), label.view(-1))  # fusionloss

                # L1 正则化
                # modal_weights = model.fusion.modal_weights
                # l1_penalty = lambda_l1 * torch.mean(torch.abs(modal_weights))
                # output_loss += l1_penalty

                output_loss.backward()

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                epoch_loss += output_loss.cpu().detach().item()
                output = np.squeeze(output.detach().cpu().numpy()).tolist()
                label = np.squeeze(label.detach().cpu().numpy()).tolist()

                preds.extend(output)
                labels.extend(label)
            train_acc, train_WF1 = test_score_model(preds, labels)
            train_mae = epoch_loss / len(train_dataloaders)

            test_mae, test_acc, test_WF1 = eval(model,
                                                test_dataloaders)
            valid_mae, valid_acc, valid_WF1 = eval(
                model,
                valid_dataloaders)

            # 日志记录
            logger.info(
                f"train_acc: {train_acc:.4f} train_WF1: {train_WF1:.4f} "
                        )

            logger.info(f"test_acc: {test_acc:.4f} test_WF1: {test_WF1:.4f} "
                        )

            logger.info(f"valid_acc: {valid_acc:.4f} valid_WF1: {valid_WF1:.4f} "
                        )

            time_elapsed = time.time() - since
            # logger.info('Time elapsed {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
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
        acc, WF1 = test_score_model(preds, labels)
        mae = loss_total / len(dataloader)
        return mae, acc, WF1


if __name__ == '__main__':
    seed_value = 619
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # train_data_loader = get_data_loader_mosei_mosi('dataset/mosei/aligned_50.pkl', mode='train')
    # test_data_loader = get_data_loader_mosei_mosi('dataset/mosei/aligned_50.pkl', mode='test')
    # valid_data_loader = get_data_loader_mosei_mosi('dataset/mosei/aligned_50.pkl', mode='valid')
    # train_data_loader = get_data_loader_mosei_mosi('dataset/MOSI/aligned_50.pkl', mode='train')
    # test_data_loader = get_data_loader_mosei_mosi('dataset/MOSI/aligned_50.pkl', mode='test')
    # valid_data_loader = get_data_loader_mosei_mosi('dataset/MOSI/aligned_50.pkl', mode='valid')

    train_data_loader = get_data_loader_meld("dataset/meld/train.pickle")
    test_data_loader = get_data_loader_meld("dataset/meld/test.pickle")
    valid_data_loader = get_data_loader_meld("dataset/meld/valid.pickle")

    current_time = datetime.now().date()
    # train(train_dataloaders=train_data_loader, test_dataloaders=test_data_loader, valid_dataloaders=valid_data_loader,
    #       num_epochs=200, save_model_path='output/mosei/' + str(current_time) + '_lr_1e-51.pth')
    dataset_name = 'meld'
    # dataset_name = 'mosi'
    name = 'meld'
    save_model_path = f'output/{dataset_name}/ ' + str(current_time) + f'_{name}_{dataset_name}.pth'
    log_file_path = f'output/{dataset_name}/' + f'log_{current_time}_{name}.log'
    train(train_dataloaders=train_data_loader, test_dataloaders=test_data_loader, valid_dataloaders=valid_data_loader,
          num_epochs=200, save_model_path=save_model_path, log_file=log_file_path)
