# Analyse textuelle d'un traité d'escrime du XVIe siècle

## Description

Ce projet applique des méthodes de traitement automatique du langage naturel à un manuscrit d'escrime historique de Paul-Hector Mair (1540). Il combine une approche statistique classique (R) avec un modèle de génération de texte de type GPT entraîné from scratch (Python).

L'objectif est double :
1. Identifier des groupes lexicaux cohérents parmi 138 techniques de combat
2. Générer automatiquement des descriptions techniques à partir de titres

## Structure du projet

```
ter-analyse-escrime/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── data/
│   ├── contenue_du_ter.txt
│   └── Pi_ces_de_combat_et_descriptions.csv
├── src/
│   ├── R/
│   │   └── analyse_tfidf_clustering.R
│   └── python/
│       ├── models/
│       │   └── gpt.py
│       ├── trainingcv.py
│       └── testcv.py
├── outputs/
└── docs/
    └── rapport_TER.pdf
```

## Prérequis

- R version 4.0 ou supérieure
- Python 3.8 ou supérieure

## Installation

### Dépendances R

```r
install.packages(c("dplyr", "tidytext", "tm", "tidyr", 
                   "FactoMineR", "factoextra", "readr", "ggplot2"))
```

### Dépendances Python

```bash
pip install -r requirements.txt
```

## Utilisation

### Analyse statistique (R)

```bash
cd src/R
Rscript analyse_tfidf_clustering.R
```

Cette commande génère :
- Une matrice TF-IDF
- Une analyse en composantes principales
- Un clustering K-means (4 groupes)
- Des visualisations (graphiques PCA, clusters, mots-clés)

### Entraînement du modèle GPT (Python)

```bash
cd src/python
python trainingcv.py
```

Durée : environ 2-4 heures sur CPU, 30 minutes sur GPU

### Génération de descriptions (Python)

```bash
cd src/python
python testcv.py
```

Le script propose un mode interactif pour générer des descriptions à partir de titres personnalisés.

## Méthodologie

### Approche statistique (R)

1. Prétraitement : tokenisation, suppression des mots vides, filtrage
2. Calcul TF-IDF : identification des 300 mots les plus discriminants
3. Réduction de dimension : ACP pour visualisation
4. Classification : K-means pour regrouper les techniques en 4 familles

### Approche génération de texte (Python)

1. Construction d'un vocabulaire spécifique au corpus
2. Architecture transformer (10 couches, 768 dimensions, 12 têtes d'attention)
3. Entraînement supervisé sur paires titre-description
4. Génération autoregressive avec sampling stochastique

## Résultats

L'analyse statistique révèle 4 groupes lexicaux correspondant à des types de techniques distinctes (attaque, lutte, posture, techniques avancées). Le modèle GPT génère des descriptions cohérentes et stylistiquement proches du manuscrit original.

Voir le rapport complet dans `docs/rapport_TER.pdf` pour une analyse détaillée.

## Auteur

Othmane Elfarouqy  
M2 Data Science / Intelligence Artificielle  
Université de Lille  
Année 2024-2025

Encadrant : Nicolas Wicker

## Licence


