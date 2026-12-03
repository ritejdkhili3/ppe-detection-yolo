"""Couche métier : transformer les détections YOLO en décision de conformité EPI.

YOLO dit « il y a un casque ici, une personne là ». Le responsable sécurité veut savoir :
« Ce chantier est-il conforme ? Qui ne porte pas son casque ? »
Cette fonction répond à cette question, indépendamment du modèle (testable sans GPU ni poids).
"""
from dataclasses import dataclass, field

# Classes du jeu de données Ultralytics Construction-PPE
NAMES = ["helmet", "gloves", "vest", "boots", "goggles", "Person",
         "no_helmet", "no_goggle", "no_gloves", "no_boots", "forklift", "no_vest"]
FR = {"helmet": "casque", "gloves": "gants", "vest": "gilet", "boots": "chaussures de sécurité", "goggles": "lunettes",
      "Person": "personne", "no_helmet": "sans casque", "no_goggle": "sans lunettes", "no_gloves": "sans gants",
      "no_boots": "sans chaussures de sécurité", "forklift": "chariot élévateur", "no_vest": "sans gilet"}

# Gravité d'une absence d'équipement : le casque et le gilet sont obligatoires partout sur un chantier.
CRITIQUE = {"no_helmet", "no_vest"}
A_SURVEILLER = {"no_gloves", "no_boots", "no_goggle"}


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 en pixels


@dataclass
class Rapport:
    statut: str  # "CONFORME" | "À VÉRIFIER" | "NON CONFORME"
    personnes: int
    alertes: list[str] = field(default_factory=list)
    comptes: dict[str, int] = field(default_factory=dict)


def evaluer(detections: list[Detection], seuil: float = 0.4) -> Rapport:
    """Agrège les détections d'une image en un rapport de conformité."""
    retenues = [d for d in detections if d.confidence >= seuil]
    comptes: dict[str, int] = {}
    for d in retenues:
        comptes[d.label] = comptes.get(d.label, 0) + 1

    alertes = []
    for label in sorted(CRITIQUE | A_SURVEILLER):
        if comptes.get(label):
            n = comptes[label]
            niveau = "🔴" if label in CRITIQUE else "🟠"
            alertes.append(f"{niveau} {n} détection(s) « {FR[label]} »")

    if any(comptes.get(lbl) for lbl in CRITIQUE):
        statut = "NON CONFORME"
    elif any(comptes.get(lbl) for lbl in A_SURVEILLER):
        statut = "À VÉRIFIER"
    else:
        statut = "CONFORME"
    return Rapport(statut, comptes.get("Person", 0), alertes, comptes)


def depuis_resultat_yolo(result) -> list[Detection]:
    """Convertit un objet `ultralytics.engine.results.Results` en liste de Detection."""
    out = []
    for cls, conf, xyxy in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist()):
        out.append(Detection(result.names[int(cls)], float(conf), tuple(xyxy)))
    return out
