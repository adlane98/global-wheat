# Global Wheat Head Detection : Projet 6 semaines

Détection d'objets denses avec PyTorch sur images rayons X (classe unique, petits objets chevauchants). Enjeu principal : généralisation de domaine.

Dataset : Global Wheat Head 2021 (Zenodo). ~6400 images RGB 1024x1024, ~275k boîtes, 4 domaines annotés.

## Setup

```bash
# Cloner, créer env, installer deps
python -m venv venv
source venv/bin/activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install numpy pandas opencv-python matplotlib pillow scikit-learn wandb

# Télécharger dataset (~2 GB, peut prendre 10-20 min)
python scripts/download_dataset.py
```

## Structure

```
data/              # Dataset (non-versionné)
src/               # Code principal
  data.py          # Dataset, collate_fn, parsing
  metrics.py       # IoU, NMS, mAP
  config.py        # Config globale
  utils.py         # Helpers
configs/           # YAMLs (phase 2+)
notebooks/         # EDA et explorations
tests/             # Tests unitaires
PHASE1_SPEC.md     # Spec détaillée phase courante
RESULTS.md         # Résultats des expériences
CLAUDE.md          # Contexte projet + directive mentor
```

## Phases

1. **Données + éval** : parsing, Dataset, collate_fn, IoU/NMS/mAP from scratch
2. **Baseline** : torchvision + boucle AMP/warmup/clipping
3. **Tête custom** : timm + FPN + FCOS
4. **Ablations** : ATSS vs SimOTA, statistical significance
5. **Généralisation** : domain adaptation
6. **Production** : ONNX export + latence

On avance phase par phase. Ne pas dérouler le plan d'un coup.

## Phase 1 : TODO

Voir `PHASE1_SPEC.md` pour détails. Résumé :

1. Parser CSV, extraire boxes et domaines
2. Classe `WheatDataset` + `collate_fn` (padding dynamique)
3. Split train/val/test par domaine
4. Implémente IoU from scratch (validé sur cas limites)
5. Implémente NMS from scratch (greedy, threshold)
6. Implémente mAP (COCO-style simplifié, IoU threshold)
7. Tests unitaires + dummy detector pour valider

Pièges majeurs :
- Format boxes : format `[x_min, y_min, x_max, y_max]` pixel absolu, pas normalisé
- Padding dans collate_fn : tu dois savoir qui est réel vs padding quand tu calcules mAP
- NMS : garder indices originaux après sort par score
- mAP : un GT peut matcher qu'une fois, matching greedy par IoU

Estimé : 8-10h de codage. Une fois prêt, montre-moi ton code.
