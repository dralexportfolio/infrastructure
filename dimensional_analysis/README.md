# Dimensional Analysis - General Information

The 'dimensional_analysis' repository contains code for principal component analysis as well as a novel pointwise dimension estimation algorithm for use on a variety of data sets.

## Dimension Reduction [(Link)](/dimensional_analysis/dimension_reduction.py)

## Defined Function(s)

### performPCA

- Description: Compute information relevant to PCA analysis on the given raw data using the provided settings

- Inputs: ndarray, bool = False, ndarray = None, ndarray = None

- Outputs: dict

## Persistent Dimension Estimation [(Link)](/dimensional_analysis/persistent_dimension.py)

## Defined Constant(s) — Input Settings

### TABLE_NAME_INPUT_SETTINGS — String

- Description: A string giving the name of the table which stores the input values

### COLUMN_NAMES_INPUT_SETTINGS — List

- Description: A list giving the column names in the table which stores the input values

### COLUMN_TYPES_INPUT_SETTINGS — List

- Description: A list giving the column types in the table which stores the input values

## Defined Constant(s) — Distances Used

### TABLE_NAME_DISTANCES_USED — String

- Description: A string giving the name of the table which stores the distance values

### COLUMN_NAMES_DISTANCES_USED — List

- Description: A list giving the column names in the table which stores the distance values

### COLUMN_TYPES_DISTANCES_USED — List

- Description: A list giving the column types in the table which stores the distance values

## Defined Constant(s) — Raw Data Array

### TABLE_NAME_RAW_DATA_ARRAY — String

- Description: A string giving the name of the table which stores the raw data array

### COLUMN_NAMES_FUNCTION_RAW_DATA_ARRAY — List (Of Variable Size)

- Description: A list giving the column names in the table which stores the raw data array

### COLUMN_TYPES_FUNCTION_RAW_DATA_ARRAY — List (Of Variable Size)

- Description: A list giving the column types in the table which stores the raw data array

## Defined Function(s)

### generateDimensionDatabase

- Description: Compute information relevant to PCA analysis on the given raw data using the provided settings

- Inputs: ndarray, bool = False, ndarray = None, ndarray = None

- Outputs: dict
