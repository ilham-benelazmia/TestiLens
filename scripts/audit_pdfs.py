import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pathlib import Path
from collections import defaultdict
from src.ingestion.pdf_reader import read_pdf

ROOT = Path("data/raw/INVESTIGATION_DATASET/01_SCENARIOS_ET_ENTRETIENS")

def main():
    if not ROOT.exists():
        print("ERREUR : dossier du dataset introuvable.")
        return

    dossiers = sorted(ROOT.glob("CASE_*"))
    total = 0
    lisibles = 0
    erreurs = []
    doublons = defaultdict(list)
    sans_entretien = []
    sans_scenario = []

    for dossier in dossiers:
        scenario = dossier / "scenario.pdf"
        interviews = list(dossier.glob("interview*.pdf"))

        if not scenario.is_file():
            sans_scenario.append(dossier.name)

        if not interviews:
            sans_entretien.append(dossier.name)

        for pdf in dossier.glob("*.pdf"):
            total += 1
            try:
                contenu = read_pdf(pdf)
                lisibles += 1
                doublons[contenu.sha256].append(str(pdf))
                print(
                    f"OK | {pdf.name} | "
                    f"{contenu.n_pages} pages | "
                    f"{len(contenu.text)} caracteres"
                )
            except Exception as erreur:
                erreurs.append((str(pdf), str(erreur)))
                print(f"ERREUR | {pdf} | {erreur}")

    groupes_doublons = [
        fichiers for fichiers in doublons.values()
        if len(fichiers) > 1
    ]

    print("\n========== BILAN DE L'AUDIT ==========")
    print("Dossiers :", len(dossiers))
    print("PDF trouves :", total)
    print("PDF lisibles :", lisibles)
    print("PDF en erreur :", len(erreurs))
    print("Dossiers sans scenario :", len(sans_scenario))
    print("Dossiers sans entretien :", len(sans_entretien))
    print("Groupes de doublons :", len(groupes_doublons))

    if sans_scenario:
        print("\nScenarios absents :", sans_scenario)

    if sans_entretien:
        print("\nEntretiens absents :", sans_entretien)

    if erreurs:
        print("\nPDF en erreur :")
        for fichier, erreur in erreurs:
            print(f"- {fichier} : {erreur}")

    if groupes_doublons:
        print("\nDoublons detectes :")
        for groupe in groupes_doublons:
            print(groupe)

if __name__ == "__main__":
    main()