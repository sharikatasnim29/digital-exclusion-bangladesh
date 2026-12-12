#!/usr/bin/env python
# coding: utf-8

# In[2]:


import glob
import pandas as pd

# 1. Find all .sav files in your raw data folder
sav_files = glob.glob('../data/raw/*.sav')

print("Found files:", sav_files)

# 2. Load all of them into a dictionary of DataFrames automatically
datasets = {}
for file_path in sav_files:
    # Extract just the file name to use as a clean key
    file_name = file_path.split('\\')[-1].split('/')[-1]

    # Read the SPSS file using pandas
    datasets[file_name] = pd.read_spss(file_path)
    print(f"Successfully loaded: {file_name} with shape {datasets[file_name].shape}")


# In[ ]:




