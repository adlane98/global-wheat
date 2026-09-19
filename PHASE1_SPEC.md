# Phase 1 : Harnais données + évaluation

Durée estimée : 1 semaine. Objectif : zéro entraînement, que de l'ingénierie données.

## Ce que tu dois implémenter

### 1. Parsing du dataset (15 min)
- Lire `competition_train.csv`, `competition_val.csv`, `competition_test.csv`
- Parser la colonne `BoxesString` : format `[x_min,y_min,x_max,y_max]` sérialisé en JSON ou texte
- Extraire domaine de chaque image (colonne `domain`)
- **Résultat** : dict ou liste de dictionnaires avec clés `image_id`, `boxes` (Nx4 array), `domain`

### 2. Dataset PyTorch (30 min)
Crée une classe `WheatDataset(torch.utils.data.Dataset)` :
- Prend liste d'images, annotations, path racine
- `__getitem__` retourne :
  - `image` : tensor (3, H, W) normalisé (ImageNet mean/std)
  - `boxes` : tensor (num_boxes, 4) en format `[x_min, y_min, x_max, y_max]` (pixel absolu)
  - `domain` : int ou str (indexé)
  - `image_id` : str (pour traçabilité)
- Gère images absentes (log + skip)
- **Test** : charge 10 images, plot quelques-unes avec boîtes en overlay, vérifie shapes

### 3. Collate function (20 min)
Écris une `collate_fn` car les images ont tailles variables, les nombres de boîtes varient :
- Redimensionne images à taille fixe (768, 768) ou batch-wise min max
- Pad boxes avec -1 ou masque (num_objects, 4)
- Retourne : `images`, `boxes`, `masks` (bool, quelle boîte est réelle), `domains`, `image_ids`
- **Piège** : NMS et mAP vont travailler sur anchors ou prédictions non-paddées, tu dois savoir qui est mask=False
- **Test** : crée batch de 4 images, affiche shapes avant/après collate

### 4. Split par domaine (10 min)
- Lis `Metadata.csv` pour associer image à domaine
- Crée 3 subsets : train / val / test, chacun stratifié par domaine (train contient tous les domaines)
- **Piège** : val et test doivent être exclusifs (pas intersection)
- Stats à imprimer : nombre images par domaine, par set

### 5. IoU (30 min)
Implémente `iou(boxes1, boxes2)` (pas torchvision, from scratch) :
- `boxes1` : (N, 4), `boxes2` : (M, 4), format `[x_min, y_min, x_max, y_max]`
- Retourne : (N, M) matrice, IoU[i, j] = intersection / union
- **Formule** :
  - intersection = max(0, min(x2_max) - max(x1_min)) * max(0, min(y2_max) - max(y1_min))
  - union = area1 + area2 - intersection
  - IoU = intersection / union
- **Pièges** :
  - Edge case : boîtes invalides (x_min >= x_max), retourner 0
  - Broadcasting : assure-toi que ta shape est (N, M)
  - Off-by-one : pixel [x, x+1) est taille 1, pas 0
- **Test** : une boîte avec elle-même = 1.0, deux disjointes = 0.0, demi-chevauchement = 0.25

### 6. NMS (non-maximum suppression) (30 min)
Implémente `nms(boxes, scores, iou_threshold=0.5)` (pas torchvision) :
- Entrée : boxes (N, 4), scores (N,), threshold
- Sortie : indices des boîtes gardées (après suppression des doublons)
- Algo simple (greedy) :
  1. Trier par score décroissant
  2. Garder la première (meilleur score)
  3. Calculer IoU avec toutes les autres
  4. Supprimer celles avec IoU > threshold
  5. Répéter sur les restantes
- **Piège** : tu vas trier par score mais garder les *indices originaux*, pas les indices sorted
- **Test** : 
  - 5 boîtes toutes identiques, scores [1, 0.9, 0.8, 0.7, 0.6], threshold 0.5 → retourne [0] seulement
  - 2 boîtes disjointes, scores [1, 0.5] → retourne [0, 1]

### 7. mAP (mean Average Precision) (1 h)
Implémente `compute_map(all_boxes, all_scores, all_gts, iou_threshold=0.5, num_classes=1)` :
- `all_boxes` : list de (num_preds, 4) per image
- `all_scores` : list de (num_preds,) per image
- `all_gts` : list de (num_gts, 4) per image
- Retourne : mAP@0.5 (scalar)
- Algo (COCO-style simplifié) :
  1. Concatène toutes preds + gts, associe image_id
  2. Trie preds par score décroissant
  3. Pour chaque pred, trouve matching GT (meilleur IoU > threshold)
  4. Construit TP/FP arrays
  5. Calcule precision et recall (cumsum)
  6. AP = area under PR curve (voir below)
  7. mAP = mean sur classes (ici 1 classe)
- **Formule AP** :
  - precision[i] = TP[:i+1].sum() / (i + 1)
  - recall[i] = TP[:i+1].sum() / num_gts
  - AP = integral de precision(recall) → discrète : Σ precision[i] * (recall[i] - recall[i-1])
- **Pièges** :
  - Un GT peut matcher qu'une fois (greedily, meilleur IoU)
  - recall peut ne pas atteindre 1.0 si des GTs jamais matchés
  - Edge case : aucune GT = precision undefined, pose AP = 0 ou skip
- **Test** : 
  - 1 image, 1 GT box, 1 pred parfait (IoU=1) → mAP doit être 1.0
  - 1 image, 1 GT box, 1 pred mauvais (IoU=0) → mAP doit être 0.0
  - 1 image, 2 GT boxes, 2 preds parfaits mais ordre inversé → mAP doit être 1.0 (matching par meilleur IoU)

## Structure recommandée

```
src/
  data.py          # WheatDataset, collate_fn, parsing, split par domaine
  metrics.py       # IoU, NMS, mAP
  config.py        # constantes (data_dir, classes, etc.)
  utils.py         # helpers (plot, stats, etc.)

notebooks/
  01_explore_data.ipynb    # EDA, stats domaines, visualisation

tests/
  test_metrics.py          # tests IoU, NMS, mAP
  test_data.py             # tests Dataset, collate_fn
```

## Vérifications avant de me montrer le code

- [ ] Load train/val/test, affiche counts par domaine
- [ ] Affiche 5 images random avec boxes
- [ ] Tests unitaires pass pour IoU (self, disjoint, partial)
- [ ] Tests unitaires pass pour NMS (identical, disjoint, overlap)
- [ ] Tests unitaires pass pour mAP (perfect, zero, mixed)
- [ ] Crée un DataLoader train (batch_size=4), itère 1 batch, affiche shapes
- [ ] Crée un dummy detector (4 preds par image, scores random), compute mAP sur val_dataset
