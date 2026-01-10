import os
import pandas as pd
import torch

from models.network import DeepDTANet
from models.trainer import Trainer
from models.dataset import DeepDTADataset


def get_xydata(df):
        return df['SMILES'], df['FASTA'], df['affinity']


def main():
    
    params = {
        'charsmiset_size': len(DeepDTADataset.smi_dict), # 64
        'charseqset_size': len(DeepDTADataset.prot_dict), # 25
        'max_smi_len': 100,
        'max_seq_len': 1000
    }
    
    for foldname in ['fold1', 'fold2', 'fold3', 'fold4', 'fold5']:
        print("Now:", foldname)
        
        ## 디렉토리 설정
        filepath_tr = os.path.join('.', 'data', 'ChEMBL35_IC50', foldname, 'train.csv')
        filepath_va = os.path.join('.', 'data', 'ChEMBL35_IC50', foldname, 'valid.csv')
        dirpath_logs = os.path.join('.', 'logs', f'ChEMBL35_IC50+{foldname}')
        dirpath_ckpt = os.path.join('.', 'ckpt', f'ChEMBL35_IC50+{foldname}')

        ## 데이터집합 준비
        df_tr = pd.read_csv(filepath_tr, low_memory=False)
        df_va = pd.read_csv(filepath_va, low_memory=False)

        xd_tr, xt_tr, y_tr = get_xydata(df_tr)
        xd_va, xt_va, y_va = get_xydata(df_va)
        
        ## 데이터 로더
        dataset_tr = DeepDTADataset(xd_tr, xt_tr, y_tr, max_smi_len=params['max_smi_len'], max_seq_len=params['max_seq_len'])
        loader_tr = torch.utils.data.DataLoader(dataset_tr, batch_size=256, shuffle=True)

        dataset_va = DeepDTADataset(xd_va, xt_va, y_va, max_smi_len=params['max_smi_len'], max_seq_len=params['max_seq_len'])
        loader_va = torch.utils.data.DataLoader(dataset_va, batch_size=256, shuffle=True)
        
        ## 모델 아키텍처
        model = DeepDTANet(params,
                           num_filters=32,
                           filter_size_smiles=4,
                           filter_size_protein=8)
        
        ## 학습 환경 설정
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = torch.nn.MSELoss()
        
        ## 훈련
        trainer = Trainer(model, device, criterion, optimizer, log_dir=dirpath_logs)
        history = trainer.train(loader_tr, loader_va, n_epochs=100, ckpt_dir=dirpath_ckpt)
        
        
if __name__=="__main__":
    main()