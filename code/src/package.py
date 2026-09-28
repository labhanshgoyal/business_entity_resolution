"""
package.py — Create final submission zip.
Run from student_resource/:  python code/business_entity_resolution/src/package.py
"""
import zipfile, os

BASE = r"c:\Users\labha\OneDrive\Desktop\Amazon ML Challenge\student_resource"
TEAM = "team_submission"  # ← CHANGE TO YOUR TEAM NAME

zip_path = os.path.join(BASE, f"{TEAM}_submission.zip")

files_to_include = [
    # Output files
    ("output/matching_results.tsv", "output/matching_results.tsv"),
    ("output/candidate_pairs_v2.tsv", "output/candidate_pairs.tsv"),

    # Code
    ("code/business_entity_resolution/README.md", "code/business_entity_resolution/README.md"),
    ("code/business_entity_resolution/requirements.txt", "code/business_entity_resolution/requirements.txt"),
    ("code/business_entity_resolution/src/blocking.py", "code/business_entity_resolution/src/blocking.py"),
    ("code/business_entity_resolution/src/features.py", "code/business_entity_resolution/src/features.py"),
    ("code/business_entity_resolution/src/inference.py", "code/business_entity_resolution/src/inference.py"),
    ("code/business_entity_resolution/src/inference_v2.py", "code/business_entity_resolution/src/inference_v2.py"),
    ("code/business_entity_resolution/src/merge_k7.py", "code/business_entity_resolution/src/merge_k7.py"),

    # Documentation
    ("Documentation_template.md", "Documentation_template.md"),
]

print(f"Creating {zip_path}...")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for src, dst in files_to_include:
        full_path = os.path.join(BASE, src)
        if os.path.exists(full_path):
            zf.write(full_path, dst)
            size = os.path.getsize(full_path)
            print(f"  + {dst}  ({size:,} bytes)")
        else:
            print(f"  ! MISSING: {src}")

print(f"\nCreated: {zip_path}")
print(f"Size: {os.path.getsize(zip_path)/1e6:.1f} MB")
