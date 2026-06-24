import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# --- Load the dataset ---
# Using a raw string (r'') to handle Windows backslashes correctly
file_path = r'C:\Users\Leena Chandrakar\Desktop\python project\Teen_Mental_Health_Dataset.csv'

if os.path.exists(file_path):
    df = pd.read_csv(file_path)
    print("File loaded successfully!")
else:
    print(f"Error: The file was not found at {file_path}")
    print("Please check the folder name and file extension.")
    # Stop execution if file is missing
    exit()

# --- Data Overview ---
print("\n=== SURVEY DATA OVERVIEW ===")
print(f"Total responses: {len(df)}")
print(f"Total questions: {len(df.columns)}")
print("\nFirst 5 responses:")
print(df.head())

# --- Data Cleaning ---
if 'Timestamp' in df.columns:
    df = df.drop('Timestamp', axis=1)

# --- Basic Statistics ---
print("\n=== NUMERICAL DATA STATISTICS ===")
print(df.describe())

# --- Categorical Data Analysis ---
print("\n=== CATEGORICAL DATA ANALYSIS ===")
for col in df.select_dtypes(include=['object']).columns:
    print(f"\n--- {col} ---")
    print(df[col].value_counts())
    if not df[col].empty:
        print(f"Most common: {df[col].mode()[0]}")

# --- Visualizations ---
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Figure 1: Distributions
fig1, axes = plt.subplots(2, 2, figsize=(15, 12))
fig1.suptitle('Key Survey Response Distributions', fontsize=16, fontweight='bold')

# Plot 1: Age Distribution
if 'age' in df.columns:
    df['age'].value_counts().sort_index().plot(kind='bar', ax=axes[0,0], color='skyblue')
    axes[0,0].set_title('Age Distribution')
    axes[0,0].set_xlabel('Age Group')
    axes[0,0].set_ylabel('Number of Responses')

# Plot 2: Stress Level Distribution
if 'stress_level' in df.columns:
    df['stress_level'].value_counts().sort_index().plot(kind='bar', ax=axes[0,1], color='lightcoral')
    axes[0,1].set_title('Stress Level Distribution')
    axes[0,1].set_xlabel('Stress Level (1-10)')
    axes[0,1].set_ylabel('Count')

# Plot 3: Platform Usage
if 'platform_usage' in df.columns:
    platform_counts = df['platform_usage'].value_counts()
    axes[1,0].pie(platform_counts.values, labels=platform_counts.index, autopct='%1.1f%%', startangle=90)
    axes[1,0].set_title('Platform Usage')

# Plot 4: Social Interaction
if 'social_interaction_level' in df.columns:
    df['social_interaction_level'].value_counts().plot(kind='barh', ax=axes[1,1], color='lightblue')
    axes[1,1].set_title('Social Interaction Level')
    axes[1,1].set_xlabel('Count')

plt.tight_layout()
plt.show()

# Figure 2: Correlation heatmap
numeric_df = df.select_dtypes(include=[np.number])
if len(numeric_df.columns) > 1:
    plt.figure(figsize=(10, 8))
    correlation = numeric_df.corr()
    sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0, square=True, linewidths=1)
    plt.title('Correlation Between Numerical Questions', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

# Figure 3: Stress by Gender Boxplot
if 'gender' in df.columns and 'stress_level' in df.columns:
    plt.figure(figsize=(8, 6))
    sns.boxplot(x='gender', y='stress_level', data=df, palette='viridis', hue='gender', legend=False)
    plt.title('Stress Levels Across Gender')
    plt.xlabel('Gender')
    plt.ylabel('Stress Level (1-10)')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()

# --- Key Insights Summary ---
print("\n" + "="*50)
print("KEY INSIGHTS SUMMARY")
print("="*50)

total_responses = len(df)
print(f"Total responses collected: {total_responses}")

print("\nTop Patterns Found:")
for col in df.select_dtypes(include=['object']).columns:
    if df[col].nunique() <= 10:
        top_res = df[col].mode()[0]
        top_per = (df[col] == top_res).sum() / total_responses * 100
        print(f"  - {col}: Most common answer '{top_res}' ({top_per:.1f}%)")

# --- Export Summary Report ---
summary_report = pd.DataFrame({
    'Question': df.columns,
    'Response_Count': [df[col].count() for col in df.columns],
    'Unique_Answers': [df[col].nunique() for col in df.columns],
    'Most_Common': [df[col].mode()[0] if not df[col].mode().empty else 'N/A' for col in df.columns]
})

summary_report.to_csv('survey_analysis_summary.csv', index=False)
print("\nFull summary report saved as 'survey_analysis_summary.csv'")
print("\nAnalysis complete!")