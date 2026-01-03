import pandas as pd

# -----------------------------
# Load HapMap
# -----------------------------
hmp = pd.read_csv(
    "2N_hapmap_prple_179_KNNimp_301k.txt.hmp.txt",
    sep="\t",
    dtype=str
)

# Metadata columns to drop
meta_cols = [
    "alleles", "chrom", "pos", "strand", "assembly",
    "center", "protLSID", "assayLSID", "panel", "QCcode"
]

geno = hmp.drop(columns=[c for c in meta_cols if c in hmp.columns])

# Set SNP ID as index
geno = geno.set_index("rs")

# Transpose: samples as rows
geno = geno.T
geno.index.name = "Sample"

# Clean sample names
geno.index = geno.index.str.replace(".bam", "", regex=False)

# -----------------------------
# Load phenotype file
# -----------------------------
pheno = pd.read_csv("phenotype_clean.tsv", sep="\t", dtype=str)

# Identify sample column
if "Sample" not in pheno.columns:
    if "rs#" in pheno.columns:
        pheno = pheno.rename(columns={"rs#": "Sample"})
    else:
        raise ValueError("❌ No sample ID column found in phenotype file")

# Enforce presence of Pheno
if "Pheno" not in pheno.columns:
    raise ValueError("❌ 'Pheno' column missing from phenotype file")

print("Phenotype columns:", pheno.columns.tolist())

# -----------------------------
# Sanity checks
# -----------------------------
print("Genotype samples:", geno.shape[0])
print("Phenotype samples:", pheno.shape[0])

shared = set(geno.index) & set(pheno["Sample"])
print("Shared samples:", len(shared))

if len(shared) == 0:
    raise ValueError("❌ No overlapping sample IDs between genotype and phenotype")

# Remove duplicate samples
pheno = pheno.drop_duplicates(subset="Sample")

# -----------------------------
# Merge (phenotype FIRST)
# -----------------------------
master = pheno.merge(
    geno.reset_index(),
    on="Sample",
    how="inner"
)

# Final validation
required_cols = {"Sample", "Pheno"}
missing = required_cols - set(master.columns)
if missing:
    raise ValueError(f"❌ Missing required columns in SNPs.txt: {missing}")

print("Final master table shape:", master.shape)
print("Final columns (first 15):", master.columns[:15].tolist())

# -----------------------------
# Write output
# -----------------------------
master.to_csv("SNPs.txt", sep="\t", index=False)

