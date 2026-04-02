"""
Step 1: Data Analysis and Cleaning
Analyzes perception of migrants data and economic indicators
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# LOAD DATA
# ============================================================================

print("=" * 80)
print("STEP 1: DATA ANALYSIS & CLEANING")
print("=" * 80)

# Load ESS (perception) data
print("\n1. Loading ESS survey data...")
ess_file = 'data/ESS1e06_7-ESS2e03_6-ESS3e03_7-ESS4e04_6-ESS5e03_6-ESS6e02_7-ESS7e02_3-ESS8e02_3-ESS9e03_3-ESS10e03_3-ESS10SCe03_2-ESS11e04_1-subset.csv'
ess_df = pd.read_csv(ess_file)
print(f"   ✓ Loaded {len(ess_df):,} records, {len(ess_df.columns)} columns")

# Load GDP data
print("2. Loading World Bank GDP per capita data...")
gdp_file = 'data/API_NY.GDP.PCAP.CD_DS2_en_csv_v2_46.csv'
gdp_df = pd.read_csv(gdp_file, skiprows=4)
print(f"   ✓ Loaded {len(gdp_df):,} countries, economic data")

# ============================================================================
# ANALYZE PERCEPTION VARIABLE
# ============================================================================

print("\n" + "=" * 80)
print("PERCEPTION VARIABLE ANALYSIS (imsmetn)")
print("=" * 80)
print("\nValue counts and distribution:")
print(ess_df['imsmetn'].value_counts().sort_index())

# Create perception categories
def categorize_perception(value):
    """Convert numeric perception to category"""
    if pd.isna(value):
        return None
    elif value <= 2:
        return 'NEGATIVE'
    elif value <= 4:
        return 'NEUTRAL'
    else:
        return 'POSITIVE'

ess_df['perception_category'] = ess_df['imsmetn'].apply(categorize_perception)

print("\nPerception categories:")
print(ess_df['perception_category'].value_counts())
print(f"\nMissing perception values: {ess_df['imsmetn'].isna().sum():,}")

# ============================================================================
# CLEAN HOST COUNTRY GDP
# ============================================================================

print("\n" + "=" * 80)
print("PREPARING HOST COUNTRY GDP DATA")
print("=" * 80)

# Map ESS country codes to World Bank codes
country_mapping = {
    'AT': 'AUT', 'BE': 'BEL', 'BG': 'BGR', 'HR': 'HRV', 'CY': 'CYP',
    'CZ': 'CZE', 'DK': 'DNK', 'EE': 'EST', 'FI': 'FIN', 'FR': 'FRA',
    'DE': 'DEU', 'GR': 'GRC', 'HU': 'HUN', 'IE': 'IRL', 'IT': 'ITA',
    'LV': 'LVA', 'LT': 'LTU', 'LU': 'LUX', 'MT': 'MLT', 'NL': 'NLD',
    'PL': 'POL', 'PT': 'PRT', 'RO': 'ROU', 'SK': 'SVK', 'SI': 'SVN',
    'ES': 'ESP', 'SE': 'SWE', 'CH': 'CHE', 'GB': 'GBR', 'NO': 'NOR',
    'IS': 'ISL', 'RU': 'RUS', 'UA': 'UKR', 'TR': 'TUR', 'IL': 'ISR',
    'AL': 'ALB', 'ME': 'MNE', 'RS': 'SRB', 'MK': 'MKD', 'XK': 'XKX'
}

# Extract year columns from GDP data
year_cols = [col for col in gdp_df.columns if col.isdigit()]
year_cols = sorted([int(y) for y in year_cols])
print(f"\nYears available in GDP data: {year_cols[0]} to {year_cols[-1]}")

# For this analysis, use 2019 as reference year (pre-COVID, recent)
reference_year = '2019'
gdp_pivot = gdp_df[['Country Code', reference_year]].rename(
    columns={reference_year: 'gdp_per_capita'}
)
gdp_pivot['gdp_per_capita'] = pd.to_numeric(gdp_pivot['gdp_per_capita'], errors='coerce')

print(f"\nGDP data for {reference_year}:")
print(f"   Available countries: {gdp_pivot['gdp_per_capita'].notna().sum()}")
print(f"   GDP range: ${gdp_pivot['gdp_per_capita'].min():,.0f} - ${gdp_pivot['gdp_per_capita'].max():,.0f}")

# ============================================================================
# MERGE AND CLEAN
# ============================================================================

print("\n" + "=" * 80)
print("MERGING AND CLEANING DATA")
print("=" * 80)

# Map country code to World Bank code
ess_df['country_code_wb'] = ess_df['cntry'].map(country_mapping)

# Match countries - left join on ESS data
ess_df = ess_df.merge(gdp_pivot, left_on='country_code_wb', right_on='Country Code', how='left')
ess_df.rename(columns={'gdp_per_capita': 'host_gdp_per_capita'}, inplace=True)

print(f"\nRecords with matched GDP data: {ess_df['host_gdp_per_capita'].notna().sum():,}")
print(f"Records without GDP data: {ess_df['host_gdp_per_capita'].isna().sum():,}")

# Remove records with missing perception or GDP
clean_df = ess_df.dropna(subset=['imsmetn', 'host_gdp_per_capita']).copy()
print(f"\nClean dataset size: {len(clean_df):,} records")

# Remove age outliers (999 is typically a missing code)
clean_df = clean_df[clean_df['agea'] < 120]
print(f"After removing extreme age values: {len(clean_df):,} records")

# Normalize GDP to thousands for better interpretability
clean_df['host_gdp_thousands'] = clean_df['host_gdp_per_capita'] / 1000

# ============================================================================
# ANALYZE PERCEPTION BY GDP
# ============================================================================

print("\n" + "=" * 80)
print("PERCEPTION BY HOST COUNTRY GDP")
print("=" * 80)

# For each perception category, show GDP statistics
for category in ['NEGATIVE', 'NEUTRAL', 'POSITIVE']:
    cat_data = clean_df[clean_df['perception_category'] == category]
    print(f"\n{category.upper()} (n={len(cat_data):,}):")
    print(f"  GDP per capita (mean): ${cat_data['host_gdp_per_capita'].mean():,.0f}")
    print(f"  GDP per capita (median): ${cat_data['host_gdp_per_capita'].median():,.0f}")
    print(f"  GDP per capita (min-max): ${cat_data['host_gdp_per_capita'].min():,.0f} - ${cat_data['host_gdp_per_capita'].max():,.0f}")

# Show by country
print("\n" + "=" * 80)
print("PERCEPTION BY COUNTRY")
print("=" * 80)

country_stats = clean_df.groupby('cntry').agg({
    'imsmetn': 'mean',
    'host_gdp_per_capita': 'first',
    'idno': 'count'
}).rename(columns={'imsmetn': 'avg_perception', 'idno': 'count'})
country_stats = country_stats.sort_values('host_gdp_per_capita', ascending=False)

print("\nTop 15 countries by GDP per capita:")
print(country_stats.head(15).to_string(float_format=lambda x: f'{x:.2f}'))

print("\nBottom 15 countries by GDP per capita:")
print(country_stats.tail(15).to_string(float_format=lambda x: f'{x:.2f}'))

# ============================================================================
# SHOW TOP 100 RECORDS SAMPLES
# ============================================================================

print("\n" + "=" * 80)
print("TOP 100 SAMPLES FOR EACH PERCEPTION CATEGORY")
print("=" * 80)

# Top 100 NEGATIVE
print("\nTop 100 respondents with NEGATIVE perception:")
negative_sample = clean_df[clean_df['perception_category'] == 'NEGATIVE'].head(100)
print(f"Count: {len(negative_sample)}, Avg GDP: ${negative_sample['host_gdp_per_capita'].mean():,.0f}")
print(negative_sample[['cntry', 'imsmetn', 'agea', 'host_gdp_per_capita']].head(20).to_string())

# Top 100 NEUTRAL
print("\n\nTop 100 respondents with NEUTRAL perception:")
neutral_sample = clean_df[clean_df['perception_category'] == 'NEUTRAL'].head(100)
print(f"Count: {len(neutral_sample)}, Avg GDP: ${neutral_sample['host_gdp_per_capita'].mean():,.0f}")
print(neutral_sample[['cntry', 'imsmetn', 'agea', 'host_gdp_per_capita']].head(20).to_string())

# Top 100 POSITIVE
print("\n\nTop 100 respondents with POSITIVE perception:")
positive_sample = clean_df[clean_df['perception_category'] == 'POSITIVE'].head(100)
print(f"Count: {len(positive_sample)}, Avg GDP: ${positive_sample['host_gdp_per_capita'].mean():,.0f}")
print(positive_sample[['cntry', 'imsmetn', 'agea', 'host_gdp_per_capita']].head(20).to_string())

# ============================================================================
# SAVE CLEANED DATA
# ============================================================================

print("\n" + "=" * 80)
print("SAVING CLEANED DATA")
print("=" * 80)

clean_df.to_csv('processed_data/clean_perception_gdp.csv', index=False)
print(f"\n✓ Saved cleaned data to: processed_data/clean_perception_gdp.csv")
print(f"  Size: {len(clean_df):,} records with {len(clean_df.columns)} columns")

# Save summary statistics
summary_df = clean_df.groupby('perception_category').agg({
    'imsmetn': ['count', 'mean', 'std'],
    'host_gdp_per_capita': ['mean', 'median', 'std']
}).round(2)

print("\n" + "=" * 80)
print("SUMMARY STATISTICS")
print("=" * 80)
print(summary_df.to_string())

print("\n✓ Analysis complete!")
