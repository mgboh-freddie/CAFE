import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
#get the raw data and read as csv
raw_data = pd.read_csv("dirty_cafe_sales.csv")
df = raw_data.copy()
df.head()
#analyse the dataset check for duplicated data, info and description of dataset
def summ_and_report(df):

    print("\nNumber of Row in data  :\t",df.shape[0])
    print("\nNumber of column in data  :\t", df.shape[1])
    print('\nNumber of Duplicated in Dataset :\t',df.duplicated().sum())

    print("\nInformation of dataframe  :\t") 
    display(df.info())
    print("\nDescription of data\n") 
    display(df.describe())
summ_and_report(df)

for i in df.columns:
    print('\n', "=" * 100, '\n')
    display((df[i].unique()))

#replacing the error and unknown with np.nan and assigning the right datatype
df.replace(['ERROR', 'UNKNOWN'], np.nan, inplace=True)
df[['Quantity', 'Price Per Unit', 'Total Spent']] = df[['Quantity', 'Price Per Unit', 'Total Spent']].astype(np.float64)
df['Transaction Date'] = pd.to_datetime(df['Transaction Date'])
#creating a null_calculator for 'Total Spent' = 'Quantity' * 'Price Per Unit'
def null_calculator(df):
    df['Quantity'] = df['Quantity'].fillna(df['Total Spent']/df['Price Per Unit'])
    df['Price Per Unit'] = df['Price Per Unit'].fillna(df['Total Spent']/df['Quantity'])
    df['Total Spent'] = df['Total Spent'].fillna(df['Quantity']*df['Price Per Unit'])
null_calculator(df)

def item_missing_cal(df):
    
    price_map = {2.0:'Coffee', 1.50:'Tea', 1.0:'Cookie', 5.0:'Salad'}

    replace = df['Price Per Unit'].map(price_map)

    df['Item'] = df['Item'].fillna(replace)
item_missing_cal(df)

def missing_item_price_3(df):
    
    
    #find items that meet the required terms
    masking = ((df['Item'].isnull()) & (df['Price Per Unit'] ==3.0))
    #count of the masking
    counts = masking.sum()

    if counts > 0:
        item_3 = ['Cake','Juice']
        df.loc[masking, 'Item'] = np.random.choice(item_3, size=counts, p = [0.5,0.5])
missing_item_price_3(df)

def missing_item_price_4(df):

    missing = ((df['Item'].isnull())& (df['Price Per Unit'] == 4.0))

    counts = missing.sum()

    if counts > 0:
        item_4 = ['Sandwich', 'Smoothie']
        df.loc[missing, 'Item'] = np.random.choice(item_4, size=counts, p =[0.5,0.5])
missing_item_price_4(df)

#filling the missing Payment method and Location with sample values
df['Payment Method'][df['Payment Method'].isnull()] = df['Payment Method'].dropna().sample(df['Payment Method'].isnull().sum()).values

df['Location'][df['Location'].isnull()] = df['Location'].dropna().sample(df['Location'].isnull().sum()).values
#For `Transaction Date` Column we can calculate missing using interpolate method.
numeric_date = df['Transaction Date'].view('int64')
numeric_date = numeric_date.where(df['Transaction Date'].notna(),np.nan)
df['Transaction Date'] = pd.to_datetime(numeric_date.interpolate(method = 'linear'))

df = df.dropna(subset=['Item','Price Per Unit','Quantity'], how="all")
df['Item'].unique()

def priceperunit(df):

    prices = {'Coffee':2.0, 'Tea':1.50, 'Cookie':1.0, 'Salad': 5.0, 'Smoothie':4.0, 'Juice':3.0, 'Cake':3.0, 'Sandwich':3.0}

    replace = df['Price Per Unit'].map(prices)

    df['Price Per Unit'] = df['Price Per Unit'].fillna(replace)

priceperunit(df)

df.isnull().sum()

df[df['Quantity'].isnull()]
df.dropna(inplace = True)
rows_lost = raw_data.shape[0] - df.shape[0]
percent_lost = (rows_lost / raw_data.shape[0]) * 100

print(f"\033[1m{' DATA CLEANING SUMMARY ':^50}\033[0m")
print("=" * 50)

print(f"{'Metric':<25} | {'Raw Data':<10} | {'Cleaned':<10}")
print("-" * 50)
print(f"{'Number of Rows':<25} | {raw_data.shape[0]:<10} | {df.shape[0]:<10}")
print(f"{'Number of Columns':<25} | {raw_data.shape[1]:<10} | {df.shape[1]:<10}")

print("-" * 50)
print(f"\033[91m{'Total Rows Removed':<25} : {rows_lost}\033[0m")
print(f"\033[91m{'Data Loss Percentage':<25} : {percent_lost:.2f}%\033[0m")
print("=" * 50)
df.to_csv("cleaned_cafe_sales.csv", index=False)