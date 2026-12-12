#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd


# In[2]:


import pyreadstat

women_disadvantaged, wm_meta = pyreadstat.read_sav('wm.sav')


# In[3]:


women_disadvantaged


# dataframe here is a class. its like a template that helps build something.  
# 
# column_names_to_labels is a built-in dictionary (or lookup map) provided by the pyreadstat library that stores the human-readable labels for every column in the statistical dataset.

# In[4]:


data_dictionary = pd.DataFrame({
    'Variable': list(wm_meta.column_names_to_labels.keys()),
    'Description': list(wm_meta.column_names_to_labels.values())
})
data_dictionary


# In[5]:


keywords_needed = 'internet|mobile|phone|computer|education|literacy|wealth'

data_dictionary[data_dictionary['Description'].str.contains(keywords_needed, case=False, na=False)]


# In[6]:


selected_columns = [
    'HH1',     
    'HH2',     
    'LN',     
    'MT10',  
    'welevel', 
    'windex5', 
    'MT11'  
]

df_analysis = women_disadvantaged[selected_columns].copy()
df_analysis.head()


# In[7]:


id_cols = ['HH1', 'HH2', 'LN']
print(f"Number of duplicate rows: {df_analysis.duplicated(subset=id_cols).sum()}")

print("\nUnique values in MT10 (including missing codes):")
print(df_analysis['MT10'].value_counts(dropna=False))


# In[8]:


pd.crosstab(women_disadvantaged['MT9'], women_disadvantaged['MT10'], dropna=False)


# In[9]:


def get_internet_status(val):
    if val in [1.0, 2.0, 3.0]:
        return 1 
    else:
        return 0 

df_analysis['target_internet'] = df_analysis['MT10'].apply(get_internet_status)

print(df_analysis['target_internet'].value_counts(normalize=True) * 100)


# In[10]:


print("Missing value counts:")
print(df_analysis.isnull().sum())


print("Education (welevel)")
print(df_analysis['welevel'].value_counts(dropna=False))

print("Wealth (windex5)")
print(df_analysis['windex5'].value_counts(dropna=False))

print("Phone Ownership (MT11)")
print(df_analysis['MT11'].value_counts(dropna=False))


# In[11]:


import numpy as np

df_analysis['windex5'] = df_analysis['windex5'].replace(0.0, np.nan)

df_analysis['MT11'] = df_analysis['MT11'].replace(9.0, np.nan)

df_clean = df_analysis.dropna(subset=['welevel', 'windex5', 'MT11']).copy()

print(f"Original row count: {len(df_analysis)}")
print(f"Cleaned row count: {len(df_clean)}")


# In[12]:


X = df_clean[['welevel', 'windex5', 'MT11']]
y = df_clean['target_internet']


# In[13]:


keywords = ['HH', 'age', 'wb']
matching_cols = []

for col in women_disadvantaged.columns:
    if any(k in col for k in keywords):
        matching_cols.append(col)

print("Matching columns:", matching_cols)


# In[14]:


import re

age_cols = [col for col in women_disadvantaged.columns if re.search('age|wb|birth|year', col, re.IGNORECASE)]

print("Matching columns:", age_cols)


# In[15]:


import pandas as pd

df_analysis['WAGE'] = women_disadvantaged['WAGE']
df_analysis['HH6'] = women_disadvantaged['HH6']
df_analysis['HH7'] = women_disadvantaged['HH7']

print(df_analysis.columns.tolist())

bins = [14, 19, 24, 29, 39, 49, 100]
labels = ['15-19', '20-24', '25-29', '30-39', '40-49', '50+']

df_analysis['age_group'] = pd.cut(
    df_analysis['WAGE'], 
    bins=bins, 
    labels=labels
)
print(df_analysis[['WAGE', 'age_group']].head())


# WAGE is actually coded as a category code or an index number (like 1 = 15–19, 2 = 20–24, etc.) rather than the actual raw age numbers (like 18, 22, 35).
# 
# When code tried to use pd.cut() on numbers like 2.0 with bins starting at 14, it naturally couldn't find any matches, so it returned NaN.

# In[16]:


print(df_analysis['WAGE'].value_counts(sort=False))


# In[17]:


age_mapping = {
    1.0: '15-19',
    2.0: '20-24',
    3.0: '25-29',
    4.0: '30-34',
    5.0: '35-39',
    6.0: '40-44',
    7.0: '45-49+'
}

df_analysis['age_group'] = df_analysis['WAGE'].map(age_mapping)

print(df_analysis['age_group'].value_counts(sort=False))


# In[18]:


df_analysis.head()


# In[19]:


def get_internet_status(val):
    if val in [1.0, 2.0, 3.0]:
        return 1
    else:
        return 0

df_analysis['target_internet'] = df_analysis['MT10'].apply(get_internet_status)

print(df_analysis.columns.tolist())

print(df_analysis['target_internet'].value_counts())


# In[20]:


import pandas as pd
import numpy as np
import pyreadstat

wm, meta = pyreadstat.read_sav("wm.sav")
print(wm.shape)


# In[21]:


labels = pd.DataFrame({
    "variable": list(meta.column_names_to_labels.keys()),
    "description": list(meta.column_names_to_labels.values())
})


search = "weight|stratum|result|cluster"
print(labels[labels["description"].str.contains(search, case=False, na=False)])


# In[22]:


for var in ["MT9", "MT10", "MT11", "welevel", "windex5", "WAGE", "HH6", "HH7", "WM17"]:
    print(var)
    print(meta.variable_value_labels.get(var))
    print()


# In[23]:


print(wm["WM17"].value_counts(dropna=False))


# In[24]:


print("Before:", len(wm))
wm = wm[wm["WM17"] == 1].copy()
print("After:", len(wm))


# In[25]:


print(pd.crosstab(wm["MT9"], wm["MT10"], dropna=False))


# In[26]:


wm["target"] = np.nan   # start with everything missing

# never used the internet -> 0
wm.loc[wm["MT9"] == 2, "target"] = 0

# ever used, and used in the last 3 months -> 1
wm.loc[(wm["MT9"] == 1) & (wm["MT10"].isin([1, 2, 3])), "target"] = 1

# ever used, but not in the last 3 months -> 0
wm.loc[(wm["MT9"] == 1) & (wm["MT10"] == 4), "target"] = 0


# In[27]:


print(wm["target"].value_counts(dropna=False))
print(wm["target"].value_counts(normalize=True) * 100)


# In[28]:


print(meta.variable_value_labels["MT10"])
print(meta.variable_value_labels["MT9"])


# In[29]:


wm["target"] = np.nan   # start with everything missing

# MT10 was answered, so use it directly
wm.loc[wm["MT10"].isin([1, 2, 3]), "target"] = 1   # used in last 3 months
wm.loc[wm["MT10"] == 0, "target"] = 0              # not at all in last 3 months

# MT10 is blank because she said she never used the internet
wm.loc[(wm["MT9"] == 2) & (wm["MT10"].isnull()), "target"] = 0


# In[30]:


print(wm["target"].value_counts(dropna=False))
print(pd.crosstab(wm["MT9"], wm["target"], dropna=False))


# In[31]:


print(labels[labels["description"].str.contains("weight|stratum|cluster", case=False, na=False)])


# In[32]:


keep = [
    "HH1", "HH2", "LN",
    "wmweight", "stratum",
    "target",
    "WAGE", "welevel", "windex5",
    "HH6", "HH7",
    "MT11"
]

df = wm[keep].copy()

# remove the 63 women whose target is unknown
print("Before:", len(df))
df = df.dropna(subset=["target"])
print("After:", len(df))

# duplicate check
print("Duplicate women:", df.duplicated(subset=["HH1", "HH2", "LN"]).sum())


# In[33]:


for var in ["WAGE", "welevel", "windex5", "HH6", "HH7", "MT11"]:
    df[var + "_label"] = df[var].map(meta.variable_value_labels[var])
    print(var)
    print(df[var + "_label"].value_counts(dropna=False))
    print()


# In[34]:


print(meta.variable_value_labels["MT11"])


# In[35]:


# 18 women gave no response about phone ownership, treat as missing
df.loc[df["MT11"] == 9, "MT11"] = np.nan
df["MT11_label"] = df["MT11_label"].replace("NO RESPONSE", np.nan)

# fix the division spelling so it looks right in figures
df["HH7_label"] = df["HH7_label"].replace("Mymenshing", "Mymensingh")

print(df.isnull().sum())


# In[36]:


print(labels[labels["description"].str.contains("literate|literacy|read", case=False, na=False)])


# In[37]:


hh, hh_meta = pyreadstat.read_sav("hh.sav")

hh_labels = pd.DataFrame({
    "variable": list(hh_meta.column_names_to_labels.keys()),
    "description": list(hh_meta.column_names_to_labels.values())
})
print(hh_labels[hh_labels["description"].str.contains("internet", case=False, na=False)])


# In[38]:


print(hh_labels[hh_labels["description"].str.contains("internet", case=False, na=False)])


# In[39]:


print(hh_labels[hh_labels["description"].str.contains("internet|computer|ICT|phone", case=False, na=False)])


# In[40]:


print(hh_meta.variable_value_labels["HC13"])
print(hh["HC13"].value_counts(dropna=False))


# In[41]:


hh_small = hh[["HH1", "HH2", "HC13"]].copy()

rows_before = len(df)

df = df.merge(hh_small, on=["HH1", "HH2"], how="left", validate="m:1")

print("Rows before:", rows_before)
print("Rows after:", len(df))
print("No household match or blank HC13:", df["HC13"].isnull().sum())


# In[42]:


print(df["HC13"].value_counts(dropna=False))

# 9 means no response, so treat it as missing
df.loc[df["HC13"] == 9, "HC13"] = np.nan

print(df["HC13"].value_counts(dropna=False))


# In[43]:


df["HC13_label"] = df["HC13"].map({1.0: "YES", 2.0: "NO"})


# In[44]:


print(pd.crosstab(df["HC13_label"], df["target"], normalize="index") * 100)


# In[45]:


print(len(df))
df.loc[df["HC13"] == 9, "HC13"] = np.nan
print(df["HC13"].isnull().sum())


# In[46]:


df.loc[df["MT11"] == 9, "MT11"] = np.nan
df["MT11_label"] = df["MT11_label"].replace("NO RESPONSE", np.nan)
df["HH7_label"] = df["HH7_label"].replace("Mymenshing", "Mymensingh")
print(df.isnull().sum())


# In[47]:


print(labels[labels["description"].str.contains("literate|literacy|read", case=False, na=False)])


# In[48]:


unweighted = df["target"].mean() * 100
weighted = np.average(df["target"], weights=df["wmweight"]) * 100
print("Unweighted:", round(unweighted, 1))
print("Weighted:", round(weighted, 1))


# In[49]:


assert df["target"].isin([0, 1]).all()
assert df.duplicated(subset=["HH1", "HH2", "LN"]).sum() == 0
df.to_csv("women_clean.csv", index=False)


# In[50]:


print(meta.variable_value_labels["WB14"])
print(wm["WB14"].value_counts(dropna=False))


# In[51]:


assert df["target"].isin([0, 1]).all()
assert df.duplicated(subset=["HH1", "HH2", "LN"]).sum() == 0
df.to_csv("women_clean.csv", index=False)


# In[52]:


wb = wm[["HH1", "HH2", "LN", "WB14"]]

rows_before = len(df)
df = df.merge(wb, on=["HH1", "HH2", "LN"], how="left", validate="1:1")

print("Rows before:", rows_before)
print("Rows after:", len(df))


# In[53]:


print(pd.crosstab(df["welevel_label"], df["WB14"], dropna=False))


# In[55]:


df["literacy"] = pd.Series(np.nan, index=df.index, dtype="object")

df.loc[df["welevel_label"].isin(["Secondary", "Higher secondary+"]), "literacy"] = "Secondary or higher"

df.loc[df["WB14"] == 1, "literacy"] = "Cannot read"
df.loc[df["WB14"] == 2, "literacy"] = "Reads part of sentence"
df.loc[df["WB14"] == 3, "literacy"] = "Reads whole sentence"

print(df["literacy"].value_counts(dropna=False))
print(pd.crosstab(df["literacy"], df["target"], normalize="index") * 100)


# In[60]:


import os
print(os.getcwd())


# In[61]:


df.to_csv(r"C:\Users\HP\digital-exclusion-bangladesh\data\processed\women_clean.csv", index=False)


# In[62]:


print(df["literacy"].value_counts(dropna=False))

