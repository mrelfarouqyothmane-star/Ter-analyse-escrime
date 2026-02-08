# -*- coding: utf-8 -*-
"""
Script de génération de descriptions

Génère des descriptions de techniques d'escrime à partir de titres en utilisant
le modèle GPT entraîné.

Usage : python generate.py

Auteur : Othmane Elfarouqy
Université de Lille - M2 Data Science/IA
"""

import re
import torch
import sys
sys.path.append('models')
import gpt


def parse_text_by_titles(text):
    """Sépare le texte en paires (titre, description)"""
    lines = text.strip().split('\n')
    pairs = []
    current_title = None
    current_desc = []

    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        if (re.match(r'^[A-ZÀÉÈÌÍÎÏÒÓÔÖÙÚÛÜÇ]', line)
            and not re.search(r'[\.!?;:]$', line)
            and len(line) < 80):
            
            if current_title and current_desc:
                pairs.append((current_title, ' '.join(current_desc)))
                current_desc = []
            current_title = line
        else:
            current_desc.append(line)

    if current_title and current_desc:
        pairs.append((current_title, ' '.join(current_desc)))
        
    return pairs


def build_vocab(pairs):
    """Reconstruit le vocabulaire exactement comme lors de l'entraînement"""
    all_text = [f"Titre: {t} Description: {d} <|endoftext|>" for t, d in pairs]
    tokens = re.split(r'([,.:;?_!"()`]|--|\s)', ' '.join(all_text))
    tokens = [tok for tok in tokens if tok and tok.strip()]
    uniq = sorted(set(tokens)) + ['<|endoftext|>', '<|unk|>']
    return {tok: i for i, tok in enumerate(uniq)}


def generate_description(model, tokenizer, title, device,
                         max_new_tokens=300, temperature=0.8):
    """
    Génère une description à partir d'un titre.
    
    Paramètres :
        model : modèle GPT entraîné
        tokenizer : tokenizer
        title : titre de la technique
        device : device (CPU ou GPU)
        max_new_tokens : nombre maximal de tokens à générer
        temperature : température pour le sampling (plus élevée = plus aléatoire)
    """
    model.eval()
    
    # Construction du prompt
    prompt = f"Titre: {title}\nDescription:"
    input_ids = tokenizer.encode(prompt)
    idx = torch.tensor([input_ids], dtype=torch.long).to(device)
    
    # Génération token par token
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Prédiction pour le dernier token
            logits = model(idx)[:, -1, :] / temperature
            probs = torch.softmax(logits, dim=-1)
            
            # Échantillonnage du prochain token
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
            
            # Arrêt si token de fin
            if next_id.item() == tokenizer.str_to_int.get('<|endoftext|>'):
                break
    
    # Décodage des tokens générés (sans le prompt)
    output_ids = idx.squeeze().tolist()[len(input_ids):]
    
    # Suppression du token de fin si présent
    if output_ids and output_ids[-1] == tokenizer.str_to_int.get('<|endoftext|>'):
        output_ids = output_ids[:-1]
    
    return tokenizer.decode(output_ids)


if __name__ == '__main__':
    print("\nGeneration de descriptions de techniques d'escrime")
    print("=" * 60)
    
    # Reconstruction du vocabulaire
    print("\nChargement du vocabulaire...")
    with open('../../data/contenue_du_ter.txt', encoding='utf-8') as f:
        raw = f.read()
    
    pairs = parse_text_by_titles(raw)
    vocab = build_vocab(pairs)
    tokenizer = gpt.SimpleTokenizerV2(vocab)
    
    print(f"Vocabulaire : {len(vocab)} tokens")
    
    # Chargement du modèle
    print("Chargement du modele...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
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
    model.load_state_dict(torch.load('modelTitreDesc.pth', map_location=device))
    
    print("Modele charge avec succes\n")
    
    # Exemples de génération
    print("=" * 60)
    print("Exemples de generation")
    print("=" * 60)
    
    test_titles = [
        "Une poursuite avec la pointe suspendue",
        "Une entaille du haut avec la rotation",
        "Une garde basse avec l'épée longue"
    ]
    
    for i, title in enumerate(test_titles, 1):
        print(f"\nExemple {i}")
        print("-" * 60)
        print(f"Titre : {title}")
        print(f"\nDescription generee :")
        print("-" * 60)
        
        description = generate_description(
            model, 
            tokenizer, 
            title, 
            device,
            max_new_tokens=300,
            temperature=0.8
        )
        
        print(description)
        print("=" * 60)
    
    # Mode interactif
    print("\nMode interactif")
    print("Entrez un titre de technique (ou 'quit' pour quitter)")
    print("-" * 60)
    
    while True:
        try:
            user_title = input("\nTitre : ").strip()
            
            if user_title.lower() == 'quit':
                print("\nAu revoir\n")
                break
            
            if not user_title:
                continue
            
            print("\nGeneration en cours...")
            
            description = generate_description(
                model, 
                tokenizer, 
                user_title, 
                device,
                max_new_tokens=300,
                temperature=0.8
            )
            
            print("\nDescription :")
            print("-" * 60)
            print(description)
            print("-" * 60)
            
        except KeyboardInterrupt:
            print("\n\nInterruption\n")
            break
        except Exception as e:
            print(f"\nErreur : {e}\n")
            continue
