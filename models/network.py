import torch
import torch.nn as nn
import torch.nn.functional as F

class DeepDTANet(nn.Module):
    def __init__(self, params, num_filters, filter_size_smiles, filter_size_protein):
        super(DeepDTANet, self).__init__()
        
        # 1. SMILES Encoder
        self.drug_embed = nn.Embedding(params['charsmiset_size'] + 1, 128)
        self.drug_convs = nn.Sequential(
            nn.Conv1d(in_channels=128, out_channels=num_filters, kernel_size=filter_size_smiles),
            nn.ReLU(),
            nn.Conv1d(in_channels=num_filters, out_channels=num_filters * 2, kernel_size=filter_size_smiles),
            nn.ReLU(),
            nn.Conv1d(in_channels=num_filters * 2, out_channels=num_filters * 3, kernel_size=filter_size_smiles),
            nn.ReLU()
        )
        
        # 2. Protein Encoder
        self.prot_embed = nn.Embedding(params['charseqset_size'] + 1, 128)
        self.prot_convs = nn.Sequential(
            nn.Conv1d(in_channels=128, out_channels=num_filters, kernel_size=filter_size_protein),
            nn.ReLU(),
            nn.Conv1d(in_channels=num_filters, out_channels=num_filters * 2, kernel_size=filter_size_protein),
            nn.ReLU(),
            nn.Conv1d(in_channels=num_filters * 2, out_channels=num_filters * 3, kernel_size=filter_size_protein),
            nn.ReLU()
        )
        
        # 3. Fully Connected Layers
        # Global Max Pooling 이후 두 채널이 합쳐짐 (num_filters * 3 * 2)
        combined_dim = num_filters * 3 * 2
        self.fc_layers = nn.Sequential(
            nn.Linear(combined_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 1) # Output: Affinity score
        )

    def forward(self, drug, protein):
        # Drug branch
        # (B, L) -> (B, L, 128) -> (B, 128, L) for Conv1d
        drug = self.drug_embed(drug).permute(0, 2, 1)
        drug = self.drug_convs(drug)
        drug = F.adaptive_max_pool1d(drug, 1).squeeze(-1) # Global Max Pooling
        
        # Protein branch
        prot = self.prot_embed(protein).permute(0, 2, 1)
        prot = self.prot_convs(prot)
        prot = F.adaptive_max_pool1d(prot, 1).squeeze(-1)
        
        # Concatenate & Predict
        combined = torch.cat((drug, prot), dim=1)
        return self.fc_layers(combined)