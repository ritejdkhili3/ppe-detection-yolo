"""Inférence : image, dossier ou vidéo → détections + rapport de conformité.

Usage :
    python -m src.predict chemin/image.jpg
    python -m src.predict chemin/video.mp4 --save        (vidéo annotée dans runs/detect/predict)
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

from src.compliance import depuis_resultat_yolo, evaluer

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "ppe_yolo11n.pt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    model = YOLO(MODEL)
    for res in model.predict(args.source, conf=args.conf, save=args.save, stream=True, verbose=False):
        rapport = evaluer(depuis_resultat_yolo(res), seuil=args.conf)
        print(f"{Path(res.path).name}: {rapport.statut} — {rapport.personnes} personne(s)")
        for a in rapport.alertes:
            print("   ", a)


if __name__ == "__main__":
    main()
