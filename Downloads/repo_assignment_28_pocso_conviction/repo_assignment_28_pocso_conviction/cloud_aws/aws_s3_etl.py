"""AWS S3 ETL & CloudWatch Pipeline for Assignment 28 (Rape & POCSO Conviction Analytics)."""
import os
from pathlib import Path
import boto3

BUCKET = os.getenv("A28_S3_BUCKET", "ncrb-a28-pocso-conviction-datalake")
REGION = os.getenv("AWS_REGION", "ap-south-1")
ROOT = Path(__file__).resolve().parents[1]

def sync_to_s3():
    s3 = boto3.client("s3", region_name=REGION)
    for folder, prefix in [(ROOT / "data", "raw/pocso"), (ROOT / "outputs", "analytics/pocso")]:
        for f in folder.glob("*"):
            if f.is_file():
                s3.upload_file(str(f), BUCKET, f"{prefix}/{f.name}")
                print(f"Uploaded s3://{BUCKET}/{prefix}/{f.name}")

if __name__ == "__main__":
    sync_to_s3()
