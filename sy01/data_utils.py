from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModel
import pickle
import torch

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# MODEL_PATH = 'pretrain-model/bert/bert-large-uncased'
MODEL_PATH = 'pretrain-model/bert/bert-base-uncased'




# 加载数据集
class Mosei_Mosi_Dataset(Dataset):
    def __init__(self, file_path, mode):
        self.file_path = file_path
        self.data_dict = self.load_pickle(mode)
        self.label_list = self.data_dict['regression_labels']
        self.text_list = self.data_dict['raw_text']
        self.video_feature = self.data_dict['vision']
        self.audio_feature = self.data_dict['audio']
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path=MODEL_PATH)

    # 读取数据
    def load_pickle(self, mode):
        with open(self.file_path, 'rb') as file:
            data_dict = pickle.load(file)[mode]

        return data_dict

    def __len__(self):
        return len(self.label_list)

    def encoder_text(self, text, max_len):
        encoder_output = self.tokenizer.encode_plus(
            text, return_tensors='pt',
            max_length=max_len,
            truncation=True,
            padding="max_length"
        )
        return encoder_output

    def __getitem__(self, idx):
        label = torch.tensor([self.label_list[idx]])
        text = self.encoder_text(self.text_list[idx], max_len=50)

        audio = torch.tensor(self.audio_feature[idx], dtype=torch.float32)
        video = torch.tensor(self.video_feature[idx], dtype=torch.float32)
        return {'label': label,
                'input_ids': text['input_ids'].squeeze(),
                'attention_mask': text['attention_mask'].squeeze(),
                'video': video,
                'audio': audio
                }


class Meld_Dataset(Dataset):
    def __init__(self, file_path):
        self.file_path = file_path
        self.data_dict = self.load_pickle()
        self.label_list = self.data_dict['label']
        self.text_list = self.data_dict['text']
        self.video_feature = self.data_dict['video']
        self.audio_feature = self.data_dict['audio']
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path=MODEL_PATH)

    def __getitem__(self, idx):
        label = torch.tensor([self.label_list[idx]])
        text = self.encoder_text(self.text_list[idx], max_len=50)

        audio = torch.tensor(self.audio_feature[idx], dtype=torch.float32)
        video = torch.tensor(self.video_feature[idx], dtype=torch.float32)
        return {'label': label, 'input_ids': text['input_ids'].squeeze(),
                'attention_mask': text['attention_mask'].squeeze(), 'video': video, 'audio': audio}

    def __len__(self):
        return len(self.label_list)

    def load_pickle(self):
        with open(self.file_path, 'rb') as file:
            data_dict = pickle.load(file)
        return data_dict

    def encoder_text(self, text, max_len):
        encoder_output = self.tokenizer.encode_plus(text, return_tensors='pt', max_length=max_len, truncation=True,
                                                    padding="max_length")
        return encoder_output


def get_data_loader_mosei_mosi(file_path, mode):
    dataset = Mosei_Mosi_Dataset(file_path=file_path, mode=mode)
    loader = DataLoader(dataset, shuffle=True, batch_size=32, drop_last=True)
    return loader


def get_data_loader_meld(file_path):
    dataset = Meld_Dataset(file_path=file_path)
    loader = DataLoader(dataset, shuffle=True, batch_size=32, drop_last=True)
    return loader


MODEL_PATH_CH = 'pretrain-model/bert/bert-base-uncased-ch'


def pad_or_truncate(tensor, max_len=50):
    """
    对张量进行截断或填充，使其序列长度统一为 max_len。

    参数：
    - tensor (torch.Tensor): 输入的张量，形状为 [seq_len, feature_dim]
    - max_len (int): 目标序列长度

    返回：
    - torch.Tensor: 统一长度后的张量，形状为 [max_len, feature_dim]
    """
    seq_len, feature_dim = tensor.size()
    if seq_len > max_len:
        return tensor[:max_len]
    elif seq_len < max_len:
        padding = torch.zeros(max_len - seq_len, feature_dim)
        return torch.cat([tensor, padding], dim=0)
    else:
        return tensor


class SIMS_SIMSv2_Dataset(Dataset):
    def __init__(self, file_path, mode):
        self.file_path = file_path
        self.data_dict = self.load_pickle(mode)
        self.label_list = self.data_dict['regression_labels']
        self.text_list = self.data_dict['raw_text']
        self.video_feature = self.data_dict['vision']
        self.audio_feature = self.data_dict['audio']
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path=MODEL_PATH_CH)

    def load_pickle(self, mode):
        with open(self.file_path, 'rb') as file:
            data_dict = pickle.load(file)[mode]
        return data_dict

    def __len__(self):
        return len(self.label_list)

    def encoder_text(self, text, max_len):
        encoder_output = self.tokenizer.encode_plus(
            text, return_tensors='pt',
            max_length=max_len,
            truncation=True,
            padding="max_length"
        )
        return encoder_output

    def __getitem__(self, idx):
        label = torch.tensor(self.label_list[idx], dtype=torch.float32)  # 标量张量
        text = self.encoder_text(self.text_list[idx], max_len=50)

        audio = torch.tensor(self.audio_feature[idx], dtype=torch.float32)  # [seq_len, feature_dim]
        audio = pad_or_truncate(audio, max_len=50)  # 截断或填充到 50

        video = torch.tensor(self.video_feature[idx], dtype=torch.float32)  # [seq_len, feature_dim]
        video = pad_or_truncate(video, max_len=50)  # 截断或填充到 50
        return {'label': label,
                'input_ids': text['input_ids'].squeeze(),
                'attention_mask': text['attention_mask'].squeeze(),
                'video': video,
                'audio': audio
                }


def get_data_loader_SIMS(file_path, mode):
    dataset = SIMS_SIMSv2_Dataset(file_path=file_path, mode=mode)
    loader = DataLoader(dataset, shuffle=True, batch_size=32, drop_last=True)
    return loader


# vision 55 length
# audio 400

if __name__ == '__main__':
    # data_set = Dataset(file_path='dataset/mosei/aligned_50.pkl', mode='train')
    # loader = get_data_loader_mosei_mosi(file_path='dataset/MOSI/aligned_50.pkl',mode='train')
    # loader = get_data_loader_meld(file_path='D:/Datasets/MELD.Features.Models/features/text_sentiment.pkl')
    # for batch in loader:
    #     print(batch['video'].shape)
    #     print(batch['audio'].shape)
    #     print(batch['input_ids'].shape)
    #     break
    # indexes=batch['input_ids'].view(-1)
    # label
    # input_ids=index
    # attention_mask
    # video
    # audio
    # loader=get_data_loader_SIMS(file_path='dataset/SIMSv2/simsv2_unaligned.pkl',mode='train')
    loader=get_data_loader_meld(file_path='dataset/meld/test.pickle')
    for batch in loader:
        print(batch['video'].shape)#torch.Size([32, 32, 64])
        print(batch['audio'].shape)#torch.Size([32, 157, 64])
        print(batch['input_ids'].shape)
        print(batch['label'].shape)
        # print(batch['input_ids'].shape)
        print(batch['attention_mask'].shape)
        break
    # loader=get_data_loader_meld(file_path='dataset/mosei/aligned_50.pkl')
    # loader = get_data_loader_mosei_mosi(file_path='dataset/mosei/aligned_50.pkl', mode='train')
    #
    # batch_count = 0
    # for batch in loader:




"meld:train {video:torch.Size([32, 32, 64]),audio:torch.Size([32, 157, 64]) "
"meld:test{same as train}"
