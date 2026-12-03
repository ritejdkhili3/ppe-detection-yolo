# 🦺 Détection des EPI sur chantier avec YOLO11

Un modèle de vision par ordinateur qui regarde une photo (ou une vidéo) de chantier et répond à la question du responsable sécurité :
**« Est-ce que tout le monde porte son casque et son gilet ? »**

Le projet va plus loin qu'une simple détection d'objets : une **couche métier** transforme les boîtes détectées par YOLO en un **statut de conformité** (`CONFORME`, `À VÉRIFIER`, `NON CONFORME`) avec des alertes classées par gravité.

![Prédictions sur le jeu de validation](reports/val_batch0_pred.jpg)

## En bref

| | |
|---|---|
| **Modèle** | YOLO11n (Ultralytics), 2,6 M de paramètres, pensé pour une caméra embarquée |
| **Méthode** | Transfert d'apprentissage : poids pré-entraînés sur COCO, spécialisés sur les EPI |
| **Données** | [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) : 12 classes, 1 000 images (800 entraînement / 200 validation), licence CC BY 4.0 |
| **Entraînement** | Reproductible dans GitHub Actions (`train.yml`) : les poids et métriques sont publiés automatiquement |
| **Démo** | Application Streamlit : on dépose une photo, on obtient l'image annotée et le statut |

## Les 12 classes

`helmet`, `vest`, `gloves`, `boots`, `goggles` (équipement présent) · `no_helmet`, `no_vest`, `no_gloves`, `no_boots`, `no_goggle` (équipement absent) · `Person` · `forklift`

Le modèle détecte directement **l'absence** d'un équipement (par exemple une tête sans casque). C'est plus fiable que de compter les personnes et les casques séparément puis de comparer.

## Couche métier : de la détection à la décision

```
photo ──► YOLO11n ──► boîtes + classes + confiance ──► evaluer() ──► statut + alertes
```

| Gravité | Classes | Effet |
|---|---|---|
| 🔴 Critique | `no_helmet`, `no_vest` | statut **NON CONFORME** |
| 🟠 À surveiller | `no_gloves`, `no_boots`, `no_goggle` | statut **À VÉRIFIER** |

Les détections sous le seuil de confiance (0,4 par défaut, réglable) sont ignorées pour limiter les fausses alertes.
Cette logique est dans [`src/compliance.py`](src/compliance.py). Elle ne dépend pas du modèle et elle est **testée unitairement** sans GPU ni poids.

## Résultats

Les métriques complètes (globales et par classe) sont générées par la CI dans [`reports/RESULTATS.md`](reports/RESULTATS.md) et [`reports/metrics.json`](reports/metrics.json).

| Courbes d'apprentissage | Matrice de confusion normalisée |
|---|---|
| ![](reports/results.png) | ![](reports/confusion_matrix_normalized.png) |

Courbe précision-rappel : [`reports/BoxPR_curve.png`](reports/BoxPR_curve.png)

## Utilisation

```bash
pip install -r requirements.txt

# Démo web
streamlit run app/streamlit_app.py

# Ligne de commande (image, dossier ou vidéo)
python -m src.predict photo_chantier.jpg
python -m src.predict video.mp4 --save

# Ré-entraîner (le jeu de données est téléchargé automatiquement)
python -m src.train --epochs 25 --imgsz 512

# Tests
pytest -q
```

Exemple de sortie :

```
chantier_03.jpg: NON CONFORME — 4 personne(s)
    🔴 1 détection(s) « sans casque »
    🟠 2 détection(s) « sans gants »
```

## Structure

```
src/
  compliance.py   # règles métier : détections → statut de conformité
  train.py        # fine-tuning YOLO11n + export des métriques et figures
  predict.py      # inférence en ligne de commande
app/
  streamlit_app.py
tests/            # tests de la couche métier (+ test du modèle si les poids sont présents)
models/           # poids entraînés (publiés par la CI)
reports/          # métriques et figures (publiées par la CI)
.github/workflows/
  tests.yml       # tests à chaque push
  train.yml       # entraînement reproductible et publication des résultats
```

## Pistes d'amélioration

- Associer chaque équipement à une personne précise (suivi par boîte englobante ou ByteTrack sur vidéo) pour nommer « la personne n°3 n'a pas de casque ».
- Exporter le modèle en ONNX ou TensorRT pour un déploiement sur caméra (Jetson).
- Enrichir les données avec des photos de nuit et de pluie, où les erreurs sont les plus fréquentes.

## Crédits

Jeu de données Construction-PPE fourni par Ultralytics sous licence CC BY 4.0. Bibliothèque [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
