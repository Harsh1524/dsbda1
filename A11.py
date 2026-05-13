import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("A1.csv")

print("Original Dataset")
print(df)

print("\nMissing Values")
print(df.isnull().sum())

df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Marks'] = df['Marks'].fillna(df['Marks'].mean())

print("\nDataset Statistics")
print(df.describe())

print("\nOriginal Datatypes")
print(df.dtypes)

print("\nShape")
print(df.shape)

df['Age'] = df['Age'].astype(int)

print("\nUpdated Datatypes")
print(df.dtypes)

scaler = StandardScaler()
df['Marks'] = scaler.fit_transform(df[['Marks']])

df['Gender'] = LabelEncoder().fit_transform(df['Gender'])

print("\nFinal Dataset")
print(df)





'''Data Wrangling I:
Perform the following operations using Python on any open source dataset
(e.g. data.csv)
1 . Import all the required Python Libraries.
2 . Locate open source data from the web (eg.
   https://www.kaggle.com). Provide a clear description o f the data
  and its source (i.e. URL of the web site).
3 . Load the Dataset into pandas dataframe.
4. Data Preprocessing: check for missing values in the data using
  pandas isnullO, describe function to get some initial statistics.
  Provide variable descriptions. Types ci variables etc. Check the
  dimensions of the data frame.
5. Data Formatting and Data Normalization: Summarize the types o f
  variables by checking the data types (i.e., character, numeric,
  integer, factor, and logical of the variables in the data set. If
  variables are not in the concit data type, apply proper type
  conversions.
6 . Turn categorical variables into quantitative variables in Python
  In addition to the codes and outputs, explain every operation that you d o in
  the above steps and explain everything that you d o to import/read/scrape
   the data set.'''