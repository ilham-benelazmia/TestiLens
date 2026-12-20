import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.ingestion.pdf_reader import read_pdf
root=Path("data/raw/INVESTIGATION_DATASET/01_SCENARIOS_ET_ENTRETIENS")
files=["CASE_008/scenario.pdf","CASE_015/interview_001.pdf","CASE_048/interview_005.pdf","CASE_053/interview_001.pdf","CASE_060/interview_002.pdf"]
print("TEST PDFPLUMBER")
print("="*60)
for f in files:
 try:
  d=read_pdf(root/f)
  print("OK",f,"Pages:",d.n_pages,"Caracteres:",len(d.text))
 except Exception as e:
  print("ERREUR",f,repr(e))
