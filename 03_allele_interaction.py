import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols

# Function to get user input for file, allele, and metabolite
def get_user_input():
    file_path = input("Enter the path of your tab-separated file: ")
    allele1_column = input("Enter the first allele data column (e.g., CHR3_43046083): ")
    allele2_column = input("Enter the second allele data column for interaction (optional, press Enter to skip): ")
    metabolite_column = input("Enter the metabolite data column (e.g., Total_ANT or cy3xggF): ")
    return file_path, allele1_column, allele2_column, metabolite_column

# Get user inputs
file_path, allele1_column, allele2_column, metabolite_column = get_user_input()

# Read the input file
df = pd.read_csv(file_path, sep='\t')

# Display basic information about the dataset
print(f"Dataset shape: {df.shape}")
print(f"Dataset columns: {df.columns}")
print(df.head())

# Check if the allele1 column exists
if allele1_column in df.columns:
    print(f"'{allele1_column}' is present in the dataset.")
else:
    print(f"Error: '{allele1_column}' column is not found.")
    exit()

# Check if the allele2 column exists (if provided)
if allele2_column and allele2_column in df.columns:
    print(f"'{allele2_column}' is present in the dataset.")
else:
    print(f"Warning: '{allele2_column}' column is not found. Proceeding without interaction analysis.")

# Check if the metabolite column exists
if metabolite_column in df.columns:
    print(f"'{metabolite_column}' is present in the dataset.")
else:
    print(f"Error: '{metabolite_column}' column is not found.")
    exit()

# Filter out rows where the allele columns contain 'NN'
filtered_df = df[(df[allele1_column] != 'NN')]
if allele2_column:
    filtered_df = filtered_df[filtered_df[allele2_column] != 'NN']

# Convert metabolite data to numeric
filtered_df[metabolite_column] = pd.to_numeric(filtered_df[metabolite_column], errors='coerce')

# Perform allele interaction analysis if the second allele is provided
if allele2_column:
    print(f"\nPerforming interaction analysis between {allele1_column} and {allele2_column} on {metabolite_column}")
    
    # Create an interaction term
    filtered_df['interaction'] = filtered_df[allele1_column] + ":" + filtered_df[allele2_column]
    
    # Perform two-way ANOVA
    formula = f'{metabolite_column} ~ C({allele1_column}) * C({allele2_column})'
    model = ols(formula, data=filtered_df).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    
    print("\nTwo-way ANOVA Table (with Interaction):")
    print(anova_table)
    
    # Plot interaction effects
    sns.boxplot(x='interaction', y=metabolite_column, data=filtered_df, color='lightblue', showfliers=False)
    sns.stripplot(x='interaction', y=metabolite_column, data=filtered_df, color='black', jitter=True, alpha=0.6)
    plt.title(f'Interaction Effect of {allele1_column} and {allele2_column} on {metabolite_column}')
    plt.xticks(rotation=45)
    plt.show()

# Group by the allele1 column and calculate the mean of the metabolite data
allele_effect = filtered_df.groupby(allele1_column)[metabolite_column].mean()

# Group by the allele1 column and count occurrences of each phenotype ('Pheno' is assumed to be a phenotype column)
if 'Pheno' in filtered_df.columns:
    allele_effect_pheno = filtered_df.groupby([allele1_column, 'Pheno']).size().unstack(fill_value=0)
else:
    print("Warning: 'Pheno' column not found, skipping phenotype analysis.")

# Display the effects of alleles on the selected metabolite
print(f"\nEffect of {allele1_column} on {metabolite_column}:")
print(allele_effect)

# If phenotype column exists, display its association with alleles
if 'Pheno' in filtered_df.columns:
    print(f"\nEffect of {allele1_column} on Phenotype:")
    print(allele_effect_pheno.head())

# Plotting the effect of alleles on the chosen metabolite and phenotype
plt.figure(figsize=(12, 6))

# Plot for the metabolite (Box Plot with Scattered Data)
plt.subplot(1, 2, 1)
sns.boxplot(x=allele1_column, y=metabolite_column, data=filtered_df, color='lightblue', showfliers=False)
sns.stripplot(x=allele1_column, y=metabolite_column, data=filtered_df, color='black', jitter=True, alpha=0.6)
plt.title(f'Effect of Alleles on {metabolite_column}')
plt.xticks(rotation=45)


# Boxplot for the metabolite
#plt.subplot(1, 2, 1)
#sns.boxplot(x=allele1_column, y=metabolite_column, data=filtered_df)
#plt.title(f'Effect of {allele1_column} on {metabolite_column}')
#plt.xticks(rotation=45)

# Heatmap for the phenotype (if available)
if 'Pheno' in filtered_df.columns:
    plt.subplot(1, 2, 2)
    allele_pheno_counts = filtered_df.groupby([allele1_column, 'Pheno']).size().unstack(fill_value=0)
    sns.heatmap(allele_pheno_counts, annot=True, cmap='YlGnBu', fmt='d')
    plt.title(f'Effect of {allele1_column} on Phenotype')
    plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# Plot for Pheno
plt.subplot(1, 2, 2)
sns.countplot(x=allele1_column, hue='Pheno', data=filtered_df)
plt.title(f'Effect of {allele1_column} on Phenotype')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# Perform ANOVA to check the significance of allele effect on the metabolite data
anova_result = stats.f_oneway(
    *[group[metabolite_column].dropna() for name, group in filtered_df.groupby(allele1_column)]
)

print(f'\nANOVA result for {allele1_column} on {metabolite_column}: {anova_result}')

