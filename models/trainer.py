import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os
from tqdm import tqdm

class Trainer:
    def __init__(self, model, device, criterion, optimizer=None, log_dir='./logs'):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.writer = SummaryWriter(log_dir)
        self.history = {'train_loss': [], 'val_loss': [], 'val_ci': []}

    def train(self, train_loader, valid_loader, n_epochs=100, patience=15, 
              ckpt_dir='./ckpt', ckpt_filename='deepdta_best.pt'):
        """
        Keras의 fit 기능을 수행하며 Early Stopping을 지원합니다.
        """
        os.makedirs(ckpt_dir, exist_ok=True)
        best_val_loss = float('inf')
        early_stop_count = 0

        for epoch in range(1, n_epochs + 1):
            # --- Training Phase ---
            self.model.train()
            train_loss = 0
            for batch in tqdm(train_loader, desc=f"Epoch {epoch} [Train]"):
                drug = batch['drug'].to(self.device)
                prot = batch['protein'].to(self.device)
                label = batch['label'].to(self.device)

                self.optimizer.zero_grad()
                output = self.model(drug, prot)
                loss = self.criterion(output, label)
                loss.backward()
                self.optimizer.step()
                train_loss += loss.item()

            avg_train_loss = train_loss / len(train_loader)

            # --- Evaluation Phase (Validation) ---
            val_loss, val_ci = self.evaluate(valid_loader) # 여기서 evaluate 호출

            # History 및 TensorBoard 기록
            self.history['train_loss'].append(avg_train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_ci'].append(val_ci)

            self.writer.add_scalar('Loss/train', avg_train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('Metric/Val_CI', val_ci, epoch)

            print(f"Epoch {epoch}: Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | Val CI: {val_ci:.4f}")

            # Early Stopping 및 체크포인트 저장
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                early_stop_count = 0
                torch.save(self.model.state_dict(), os.path.join(ckpt_dir, ckpt_filename))
                print(f" -> Best model saved at epoch {epoch}")
            else:
                early_stop_count += 1
                if early_stop_count >= patience:
                    print(f"Early stopping triggered at epoch {epoch}")
                    break
        
        self.writer.close()
        return self.history

    def evaluate(self, data_loader, return_y_pred=False):
        """
        모델의 손실과 Concordance Index를 계산합니다.
        """
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in data_loader:
                drug = batch['drug'].to(self.device)
                prot = batch['protein'].to(self.device)
                label = batch['label'].to(self.device)

                output = self.model(drug, prot)
                loss = self.criterion(output, label)
                
                total_loss += loss.item()
                all_preds.append(output.cpu().numpy())
                all_labels.append(label.cpu().numpy())

        avg_loss = total_loss / len(data_loader)
        
        # 전체 데이터에 대한 CI 계산
        y_true = np.concatenate(all_labels).ravel()
        y_pred = np.concatenate(all_preds).ravel()
        ci = self.calculate_concordance_index(y_true, y_pred)
        
        if return_y_pred:
            return avg_loss, ci, y_true, y_pred
        else:
            return avg_loss, ci

    @staticmethod
    def calculate_concordance_index(y_true, y_pred):
        """
        Keras 버전의 cindex_score 로직을 NumPy로 재구현
        """
        # 예측값의 Pairwise 차이 계산
        g = y_pred[:, None] - y_pred
        # g > 0 이면 1.0, g == 0 이면 0.5 (Concordant pair 조건)
        concordant = (g > 0).astype(float) + (g == 0).astype(float) * 0.5
        
        # 실제값의 Pairwise 차이가 0보다 큰 경우만 마스킹 (f > 0)
        f = (y_true[:, None] - y_true) > 0
        
        # 전체 유효 쌍 중 Concordant한 쌍의 비율 계산
        num = np.sum(concordant * f)
        denom = np.sum(f)
        
        return num / denom if denom > 0 else 0.0