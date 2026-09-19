# Résultats expériences

| Date | Phase | Commit | Config | Commande | mAP@0.5 | mAP@0.75 | mAP@0.5:0.95 | Notes | Seeds |
|------|-------|--------|--------|----------|---------|----------|--------------|-------|-------|
|      |       |        |        |          |         |          |              |       |       |

## Caractérisation du dataset (phase 1, 2026-09-20)

Source : `data/competition_{train,val,test}.csv`, parsing via `src.data.parse_boxes`.
Toutes les images font 1024x1024x3 (vérifié sur les 6515 fichiers).

### Volumétrie

| Split | Images | Domaines | Boîtes | Images sans boîte | Boîtes/image (médiane) | Boîtes/image (max) |
|-------|-------:|---------:|-------:|------------------:|-----------------------:|-------------------:|
| Train | 3657 | 18 | 163 690 | 50 (1,37 %) | 45 | 129 |
| Val | 1476 | 11 | 44 347 | 28 (1,90 %) | 28 | 179 |
| Test | 1382 | 18 | 67 431 | 47 (3,40 %) | 46 | 190 |

### Domaines

Les domaines sont disjoints entre les trois splits. Le découpage est géographique :

- **Train** : Europe uniquement (Arvalis_1 à 12, ETHZ_1, Inrae_1, NMBU_1, NMBU_2, Rres_1, ULiège-GxABT_1)
- **Val** : Japon, Australie, Canada, Chine (NAU_1, UQ_1 à 6, Usask_1, Utokyo_1 à 3)
- **Test** : Mexique, États-Unis, Soudan, Chine, Japon, Australie (ARC_1, CIMMYT_1 à 3, KSU_1 à 4, NAU_2, NAU_3, Terraref_1, Terraref_2, UQ_7 à 11, Ukyoto_1)

Fort déséquilibre intra-split : train va de 20 images (Arvalis_8) à 747 (ETHZ_1), val de 14 (UQ_3) à 538 (Utokyo_1). Utokyo_1 et Utokyo_2 représentent à eux seuls 67 % de val. Une métrique agrégée sur toutes les images mesure donc surtout les gros domaines : évaluer par domaine puis moyenner.

Certains instituts sont répartis entre val et test (UQ_1 à 6 en val, UQ_7 à 11 en test ; NAU_1 en val, NAU_2 et NAU_3 en test). Un domaine de test non vu n'est donc pas toujours un site non vu.

### Taille des boîtes

| Split | Largeur médiane | Hauteur médiane | Largeur moyenne | Aire médiane | Aire < 32² en 1024 | Aire < 32² en 768 |
|-------|----------------:|----------------:|----------------:|-------------:|-------------------:|------------------:|
| Train | 73 px | 67 px | 80,4 px | 4914 px² | 1,3 % | 6,7 % |
| Val | 88 px | 87 px | 94,2 px | 7905 px² | 2,6 % | 7,6 % |
| Test | 48 px | 47 px | 55,9 px | 2340 px² | **16,6 %** | **38,2 %** |

### Qualité des annotations

- Aucune boîte dégénérée ni inversée (x_max > x_min et y_max > y_min partout).
- Aucune coordonnée négative.
- 24 coordonnées dépassent 1024, réparties sur 5 images, toutes dans le domaine CIMMYT_3 (test). À clipper au moment du chargement.
- Le CSV écrit `ETHZ_1` alors que `metadata_dataset.csv` écrit `Ethz_1`. Une jointure sur le nom de domaine perdrait silencieusement les 747 images du plus gros domaine de train. `Terraref_2` a aussi un espace parasite dans sa colonne `location`.

### Conclusion

**Le décalage de domaine est d'abord un décalage d'échelle.** Les épis de test sont environ deux fois plus petits que ceux de train (48 px contre 73 px de largeur médiane), et les images de test sont plus denses (jusqu'à 190 boîtes contre 129). Val ne prédit pas test sur ce point, puisque ses objets sont au contraire plus gros que ceux de train.

Conséquences pour la suite :

1. **Résolution** : passer de 1024 à 768 fait passer la part de petits objets de 16,6 % à 38,2 % en test, contre 6,7 % en train. Toute réduction de résolution coûtera bien plus cher en test qu'en val, et la validation ne le montrera pas.
2. **Détections maximales** : les détecteurs torchvision plafonnent à 100 détections par image par défaut (`detections_per_img`), ce qui tronquerait les images de test les plus denses (jusqu'à 190 boîtes). À relever en phase 2.
3. **Évaluation** : calculer la métrique par domaine et moyenner, sinon le score reflète surtout ETHZ_1 et Utokyo_1.
