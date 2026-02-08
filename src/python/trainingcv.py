# -*- coding: utf-8 -*-
"""
Script d'entraînement du modèle GPT

Entraîne un modèle GPT from scratch pour générer des descriptions de techniques
d'escrime à partir de leurs titres.

Usage : python train.py

Auteur : Othmane Elfarouqy
Université de Lille - M2 Data Science/IA
"""

import re
import torch
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import sys
sys.path.append('models')
import gpt


def parse_text_by_titles(text):
    """
    Sépare le texte en paires (titre, description).
    
    Une ligne est considérée comme un titre si elle :
    - Commence par une majuscule
    - N'a pas de ponctuation finale
    - Fait moins de 80 caractères
    """
    lines = text.strip().split('\n')
    pairs = []
    current_title = None
    current_desc = []

    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # Vérification si la ligne est un titre
        if (re.match(r'^[A-ZÀÉÈÌÍÎÏÒÓÔÖÙÚÛÜÇ]', line) 
            and not re.search(r'[\.!?;:]$', line) 
            and len(line) < 80):
            
            # Sauvegarde de la paire précédente
            if current_title and current_desc:
                pairs.append((current_title, ' '.join(current_desc)))
                current_desc = []
            current_title = line
        else:
            current_desc.append(line)

    # Ajout de la dernière paire
    if current_title and current_desc:
        pairs.append((current_title, ' '.join(current_desc)))
        
    return pairs


class TitleDescDataset(Dataset):
    """Dataset pour entraîner le modèle à générer des descriptions depuis des titres"""
    
    def __init__(self, pairs, tokenizer, max_length=900):
        self.tokenizer = tokenizer
        self.pairs = pairs
        self.max_length = max_length

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        title, desc = self.pairs[idx]
        
        # Construction du prompt et de la cible
        prompt = f"Titre: {title}\nDescription:"
        input_ids = self.tokenizer.encode(prompt)
        target_ids = self.tokenizer.encode(desc + " <|endoftext|>")
        
        # Concaténation et troncature
        ids = input_ids + target_ids
        ids = ids[:self.max_length]
        
        # Création des tenseurs d'entrée et de cible (décalés de 1)
        input_tensor = torch.tensor(ids[:-1], dtype=torch.long)
        target_tensor = torch.tensor(ids[1:], dtype=torch.long)
        
        return input_tensor, target_tensor


def collate_fn(batch):
    """Fonction de collate pour le DataLoader avec padding"""
    inputs, targets = zip(*batch)
    
    # Recherche de la longueur maximale dans le batch
    max_len = max(x.size(0) for x in inputs)
    
    # Création des tenseurs paddés
    input_batch = torch.zeros(len(inputs), max_len, dtype=torch.long)
    target_batch = torch.full((len(inputs), max_len), -100, dtype=torch.long)
    
    # Remplissage avec les valeurs réelles
    for i, (inp, tgt) in enumerate(zip(inputs, targets)):
        l = inp.size(0)
        input_batch[i, :l] = inp
        target_batch[i, :l] = tgt
        
    return input_batch, target_batch


def calc_loss_batch(input_batch, target_batch, model, device):
    """Calcule la loss pour un batch"""
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    
    # Forward pass
    logits = model(input_batch)
    
    # Calcul de la cross-entropy (ignore les tokens de padding)
    loss = torch.nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)),
        target_batch.view(-1),
        ignore_index=-100
    )
    
    return loss


def train_model(model, train_loader, val_loader, optimizer, scheduler, device, num_epochs):
    """Entraîne le modèle GPT"""
    train_losses, val_losses = [], []
    
    print("Debut de l'entrainement")
    print("-" * 50)
    
    for epoch in range(num_epochs):
        # Phase d'entraînement
        model.train()
        total_loss = 0
        
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(inputs, targets, model, device)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_train = total_loss / len(train_loader)
        train_losses.append(avg_train)
        
        # Phase de validation
        model.eval()
        total_val = 0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                loss = calc_loss_batch(inputs, targets, model, device)
                total_val += loss.item()
                
        avg_val = total_val / len(val_loader)
        val_losses.append(avg_val)
        
        # Mise à jour du learning rate
        scheduler.step(avg_val)
        
        # Affichage de la progression
        print(f"Epoch {epoch+1:02d}/{num_epochs} - Train: {avg_train:.4f} - Val: {avg_val:.4f}")
        
        # Sauvegarde du checkpoint
        torch.save(model.state_dict(), "modelTitreDesc.pth")
    
    print("-" * 50)
    print("Entrainement termine")
    
    # Visualisation des courbes d'apprentissage
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train')
    plt.plot(val_losses, label='Validation')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Evolution de la loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('../../outputs/training_curves.png', dpi=150)
    plt.close()
    
    return train_losses, val_losses


if __name__ == '__main__':
    # Chargement et parsing du texte
    print("Chargement du manuscrit...")
    with open('../../data/contenue_du_ter.txt', 'r', encoding='utf-8') as f:
        raw_text = f.read()
    
    pairs = parse_text_by_titles(raw_text)
    print(f"Nombre de techniques : {len(pairs)}")
    
    # Construction du vocabulaire
    print("Construction du vocabulaire...")
    all_text = []
    for t, d in pairs:
        all_text.append(f"Titre: {t} Description: {d} <|endoftext|>")
    
    # Tokenisation
    tokens = re.split(r'([,.:;?_!"()`]|--|\s)', ' '.join(all_text))
    tokens = [tok for tok in tokens if tok and tok.strip()]
    
    # Création du vocabulaire
    vocab = {tok: i for i, tok in enumerate(sorted(set(tokens)) + ['<|endoftext|>', '<|unk|>'])}
    tokenizer = gpt.SimpleTokenizerV2(vocab)
    
    print(f"Taille du vocabulaire : {len(vocab)}")
    
    # Préparation des datasets
    print("Preparation des datasets...")
    dataset = TitleDescDataset(pairs, tokenizer)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, collate_fn=collate_fn)
    
    print(f"Entrainement : {train_size} exemples")
    print(f"Validation : {val_size} exemples")
    
    # Initialisation du modèle
    print("Initialisation du modele...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device : {device}")
    
    config = {
        'vocab_size': len(vocab),
        'context_length': 900,
        'emb_dim': 768,
        'n_heads': 12,
        'n_layers': 10,
        'drop_rate': 0.1,
        'qkv_bias': False
    }
    
    model = gpt.GPTModel(config).to(device)
    
    # Configuration de l'optimiseur
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    
    # Entraînement
    train_model(model, train_loader, val_loader, optimizer, scheduler, device, num_epochs=35)
    
    print("\nModele sauvegarde : modelTitreDesc.pth")
