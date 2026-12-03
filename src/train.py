"""Entraînement de YOLO11n sur le jeu Construction-PPE (Ultralytics, CC BY 4.0).

Transfert d'apprentissage : on part de poids pré-entraînés sur COCO et on les spécialise sur 12 classes d'EPI.
Usage : python -m src.train --epochs 25 --imgsz 512
Le jeu de données (≈ 620 Mo) est téléchargé automatiquement au premier lancement.
"""
import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO
from ultralytics.utils import SETTINGS

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
SETTINGS.update({"datasets_dir": str(ROOT / "datasets"), "runs_dir": str(ROOT / "runs")})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--fraction", type=float, default=1.0, help="part des images d'entraînement (test rapide)")
    args = ap.parse_args()

    model = YOLO("yolo11n.pt")  # 2,6 M de paramètres : léger, adapté à une caméra embarquée
    model.train(data="construction-ppe.yaml", epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, seed=42, patience=10, name="ppe", exist_ok=True, workers=2,
                fraction=args.fraction)

    run = ROOT / "runs" / "detect" / "ppe"
    best = YOLO(run / "weights" / "best.pt")
    metrics = best.val(data="construction-ppe.yaml", imgsz=args.imgsz, split="val", plots=True, name="val", exist_ok=True)

    names = metrics.names
    per_class = {names[c]: {"precision": round(float(p), 3), "recall": round(float(r), 3),
                            "mAP50": round(float(m50), 3), "mAP50-95": round(float(m), 3)}
                 for c, p, r, m50, m in zip(metrics.box.ap_class_index, metrics.box.p, metrics.box.r,
                                            metrics.box.ap50, metrics.box.ap)}
    summary = {"modele": "YOLO11n", "imgsz": args.imgsz, "epochs": args.epochs,
               "precision": round(float(metrics.box.mp), 3), "recall": round(float(metrics.box.mr), 3),
               "mAP50": round(float(metrics.box.map50), 3), "mAP50-95": round(float(metrics.box.map), 3),
               "vitesse_ms_par_image": {k: round(v, 1) for k, v in metrics.speed.items()},
               "par_classe": per_class}

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copy(run / "weights" / "best.pt", ROOT / "models" / "ppe_yolo11n.pt")
    for f in ["results.png", "confusion_matrix_normalized.png", "BoxPR_curve.png", "val_batch0_pred.jpg", "val_batch0_labels.jpg"]:
        for src in [run / f, ROOT / "runs" / "detect" / "val" / f]:
            if src.exists():
                shutil.copy(src, REPORTS / f)
    lignes = ["# Résultats (générés automatiquement par la CI)", "",
              f"Modèle **YOLO11n**, {args.epochs} époques, images {args.imgsz} px, validation sur 200 images.", "",
              "| Précision | Rappel | mAP50 | mAP50-95 | Inférence CPU (ms/image) |", "|---|---|---|---|---|",
              f"| {summary['precision']} | {summary['recall']} | {summary['mAP50']} | {summary['mAP50-95']} "
              f"| {summary['vitesse_ms_par_image'].get('inference', '')} |", "",
              "## Par classe", "", "| Classe | Précision | Rappel | mAP50 |", "|---|---|---|---|"]
    lignes += [f"| {k} | {v['precision']} | {v['recall']} | {v['mAP50']} |"
               for k, v in sorted(per_class.items(), key=lambda kv: -kv[1]["mAP50"])]
    (REPORTS / "RESULTATS.md").write_text("\n".join(lignes) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "par_classe"}, indent=2))


if __name__ == "__main__":
    main()
