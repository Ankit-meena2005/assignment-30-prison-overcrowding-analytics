"""AWS S3 ETL & CloudWatch Pipeline for Assignment 30 (Undertrial & Prison Overcrowding)."""
import os
from pathlib import Path
import boto3

BUCKET = os.getenv("A30_S3_BUCKET", "ncrb-a30-prison-overcrowding-datalake")
REGION = os.getenv("AWS_REGION", "ap-south-1")
ROOT = Path(__file__).resolve().parents[1]

def sync_to_s3():
    s3 = boto3.client("s3", region_name=REGION)
    for folder, prefix in [(ROOT / "data", "raw/prison"), (ROOT / "outputs", "analytics/prison")]:
        for f in folder.glob("*"):
            if f.is_file():
                s3.upload_file(str(f), BUCKET, f"{prefix}/{f.name}")
                print(f"Uploaded s3://{BUCKET}/{prefix}/{f.name}")

if __name__ == "__main__":
    sync_to_s3()
