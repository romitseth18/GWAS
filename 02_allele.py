import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Function to get user input for file, allele, and metabolite
def get_user_input():
    file_path = input("Enter the path of your tab-separated file: ")
    allele_column = input("Enter the allele data column (e.g., CHR3_43046083): ")
    metabolite_column = input("Enter the metabolite data column (e.g., Total_ANT or cy3xggF): ")
    return file_path, allele_column, metabolite_column

# Get user inputs
file_path, allele_column, metabolite_column = get_user_input()

# Read the input file
df = pd.read_csv(file_path, sep='\t')

# Display basic information about the dataset
print(df.shape)
print(df.columns)
print(df.head())

# Check if the allele column is in the file
if allele_column in df.columns:
    print(f"'{allele_column}' is in the columns")
else:
    print(f"'{allele_column}' is not in the columns")
    exit()

# Filter out rows where the allele column is 'NN'
filtered_df = df[df[allele_column] != 'NN']

# Check if the metabolite column is in the file
if metabolite_column in df.columns:
    print(f"'{metabolite_column}' is in the columns")
else:
    print(f"'{metabolite_column}' is not in the columns")
    exit()

# Convert metabolite data to numeric
filtered_df[metabolite_column] = pd.to_numeric(filtered_df[metabolite_column], errors='coerce')

# Group by the allele column and calculate the mean of the metabolite data
allele_effect = filtered_df.groupby(allele_column)[metabolite_column].mean()

# Group by the allele column and count occurrences of each phenotype
allele_effect_pheno = filtered_df.groupby([allele_column, 'Pheno']).size().unstack(fill_value=0)

print(f"Allele effect on {metabolite_column}:")
print(allele_effect)

print(f"\nAllele effect on Pheno:")
print(allele_effect_pheno.head())

# Plotting the effect of alleles on the chosen metabolite and phenotype
plt.figure(figsize=(12, 6))

# Plot for the metabolite (Box Plot with Scattered Data)
plt.subplot(1, 2, 1)
sns.boxplot(x=allele_column, y=metabolite_column, data=filtered_df, color='lightblue', showfliers=False)
sns.stripplot(x=allele_column, y=metabolite_column, data=filtered_df, color='black', jitter=True, alpha=0.6)
plt.title(f'Effect of Alleles on {metabolite_column}')
plt.xticks(rotation=45)

# Plot for the phenotype (optional heatmap)
plt.subplot(1, 2, 2)
allele_pheno_counts = filtered_df.groupby([allele_column, 'Pheno']).size().unstack(fill_value=0)
sns.heatmap(allele_pheno_counts, annot=True, cmap='YlGnBu', fmt='d')
plt.title(f'Effect of Alleles on Pheno')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# Perform ANOVA to check the significance of allele effect on the metabolite data
anova_result = stats.f_oneway(
    *[group[metabolite_column].dropna() for name, group in filtered_df.groupby(allele_column)]
)

print(f'ANOVA result: {anova_result}')

