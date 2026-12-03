from pathlib import Path

import pytest

from src.compliance import NAMES, Detection, evaluer

BOX = (0.0, 0.0, 10.0, 10.0)


def d(label, conf=0.9):
    return Detection(label, conf, BOX)


def test_chantier_conforme():
    r = evaluer([d("Person"), d("helmet"), d("vest"), d("boots")])
    assert r.statut == "CONFORME" and r.personnes == 1 and r.alertes == []


def test_absence_de_casque_est_critique():
    r = evaluer([d("Person"), d("no_helmet"), d("vest")])
    assert r.statut == "NON CONFORME"
    assert any("sans casque" in a and "🔴" in a for a in r.alertes)


def test_absence_de_gants_est_a_verifier():
    assert evaluer([d("Person"), d("helmet"), d("vest"), d("no_gloves")]).statut == "À VÉRIFIER"


def test_detections_peu_sures_ignorees():
    r = evaluer([d("Person"), d("no_helmet", conf=0.2)], seuil=0.4)
    assert r.statut == "CONFORME"


def test_classes_alignees_sur_le_jeu_de_donnees():
    assert len(NAMES) == 12 and NAMES[6] == "no_helmet" and NAMES[11] == "no_vest"


MODEL = Path(__file__).resolve().parent.parent / "models" / "ppe_yolo11n.pt"


@pytest.mark.skipif(not MODEL.exists(), reason="poids non entraînés")
def test_modele_charge_et_predit():
    import numpy as np
    from ultralytics import YOLO

    from src.compliance import depuis_resultat_yolo

    model = YOLO(MODEL)
    assert set(model.names.values()) == set(NAMES)
    res = model.predict(np.zeros((320, 320, 3), dtype=np.uint8), verbose=False)[0]
    assert isinstance(depuis_resultat_yolo(res), list)
