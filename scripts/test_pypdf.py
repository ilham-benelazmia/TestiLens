from pathlib import Path
from pypdf import PdfReader
root=Path("data/raw/INVESTIGATION_DATASET/01_SCENARIOS_ET_ENTRETIENS")
files=["CASE_008/scenario.pdf","CASE_015/interview_001.pdf","CASE_048/interview_005.pdf","CASE_053/interview_001.pdf","CASE_060/interview_002.pdf"]
for f in files:
 try:
  r=PdfReader(str(root/f),strict=False)
  t=sum(len(p.extract_text() or "") for p in r.pages)
  print("OK",f,"Pages:",len(r.pages),"Caracteres:",t)
 except Exception as e:
  print("ERREUR",f,repr(e))
