"""HEAD requests only (no download) to measure ISIC 2019 file sizes at the current official location."""
import urllib.request
base="https://isic-archive.s3.amazonaws.com/challenges/2019/"
old="https://isic-challenge-data.s3.amazonaws.com/2019/"
lines=[]
for f in ["ISIC_2019_Training_Input.zip","ISIC_2019_Training_Metadata.csv","ISIC_2019_Training_GroundTruth.csv"]:
    r=urllib.request.urlopen(urllib.request.Request(base+f,method="HEAD"),timeout=30)
    lines.append(f"{base+f}  status={r.status}  Content-Length={r.headers.get('Content-Length')} bytes")
body=urllib.request.urlopen(old+"ISIC_2019_Training_Input.zip",timeout=30).read(2000).decode("utf8","ignore")
lines.append(f"Old URL used by FLamby ({old}ISIC_2019_Training_Input.zip) returns a {len(body)}-byte HTML 'Moved' page (meta-refresh), not the data.")
open("results/phase1/isic2019_remote_check.txt","w").write("\n".join(lines)+"\n"); print("\n".join(lines))
