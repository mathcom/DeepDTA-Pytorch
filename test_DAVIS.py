import os
import pandas as pd
import torch

from scipy.stats import pearsonr
from sklearn.metrics import root_mean_squared_error, r2_score

from models.network import DeepDTANet
from models.trainer import Trainer
from models.dataset import DeepDTADataset


def get_xydata(df):
        return df['compound_iso_smiles'], df['target_sequence'], df['affinity']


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
        filepath_te = os.path.join('.', 'data', 'DAVIS', foldname, 'test.csv')
        filepath_ckpt = os.path.join('.', 'ckpt', f'DAVIS+{foldname}', 'deepdta_best.pt')

        ## 데이터집합 준비
        df_te = pd.read_csv(filepath_te, low_memory=False)
        xd_te, xt_te, y_te = get_xydata(df_te)
        
        ## 데이터 로더
        dataset_te = DeepDTADataset(xd_te, xt_te, y_te, max_smi_len=params['max_smi_len'], max_seq_len=params['max_seq_len'])
        loader_te = torch.utils.data.DataLoader(dataset_te, batch_size=256, shuffle=True)

        ## 모델 아키텍처
        model = DeepDTANet(params,
                           num_filters=32,
                           filter_size_smiles=4,
                           filter_size_protein=8)
        
        ## 체크포인트 불러오기
        model.load_state_dict(torch.load(filepath_ckpt, weights_only=True))
        
        ## 학습 환경 설정
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        criterion = torch.nn.MSELoss()
        
        ## 추론
        trainer = Trainer(model, device, criterion)
        _, ci, y_true, y_pred = trainer.evaluate(loader_te, return_y_pred=True)
        
        ## 평가
        print(f"RMSE: {root_mean_squared_error(y_true, y_pred):.3f}")
        print(f"R2: {r2_score(y_true, y_pred):.3f}")
        print(f"PCC: {pearsonr(y_true, y_pred)[0]:.3f}")
        print(f"Concordance Index: {ci:.3f}")
        
        
if __name__=="__main__":
    main()