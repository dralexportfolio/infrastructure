# Dimensional Analysis - General Information

The 'dimensional_analysis' repository contains code for principal component analysis as well as a novel pointwise dimension estimation algorithm for use on a variety of data sets.

# Dimension Reduction [(Link)](/DraleInfra/dimensional_analysis/dimension_reduction.py)

Principal component analysis (PCA) is a powerful tool for "compressing" high dimensional data into a lower dimensional representation in a way that attempts to maintain as much variance of the original data as possible. This script contains an implementation of the PCA algorithm.

## Defined Function(s)

### performPCA

- Description: Compute information relevant to PCA analysis on the given raw data using the provided settings

- Inputs: ndarray, bool = False, ndarray = None, ndarray = None

- Outputs: dict

# Persistent Dimension Estimation [(Link)](/DraleInfra/dimensional_analysis/persistent_dimension.py)

By weighting contributions based on proximity, it is possible to use PCA to estimate the local dimension around points in a high dimensional data set. By varying the strengths of these contributions and tracking the changes to estimated dimension one gets the novel "persistent" dimension estimation algorithm contained in this script.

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

## Defined Constant(s) — Projected Data Array

### TABLE_NAME_PROJECTED_DATA_ARRAY — String

- Description: A string giving the name of the table which stores the projected data array

### COLUMN_NAMES_FUNCTION_PROJECTED_DATA_ARRAY — List (Of Variable Size)

- Description: A list giving the column names in the table which stores the projected data array

### COLUMN_TYPES_FUNCTION_PROJECTED_DATA_ARRAY — List (Of Variable Size)

- Description: A list giving the column types in the table which stores the projected data array

## Defined Constant(s) — Cumulative Percent Variances

### TABLE_NAME_FUNCTION_CUMULATIVE_PERCENT_VARIANCES — String

- Description: A string giving the name of the table which stores the cumulative percent variances

### COLUMN_NAMES_FUNCTION_CUMULATIVE_PERCENT_VARIANCES — List (Of Variable Size)

- Description: A list giving the column names in the table which stores the cumulative percent variances

### COLUMN_TYPES_FUNCTION_CUMULATIVE_PERCENT_VARIANCES — List (Of Variable Size)

- Description: A list giving the column types in the table which stores the cumulative percent variances

## Defined Function(s)

### generateDimensionDatabase

- Description: Use PCA to compute the information for estimating pointwise dimension and write it to a db file, return the used db file path

- Inputs: ndarray, Any, Any, int = 1

- Outputs: Union[PosixPath, WindowsPath]

### verifyDimensionDatabase

- Description: Verify that the provided db file path represents a valid dimension database (at least as far as table names, column names, column types and row counts)

- Inputs: Union[PosixPath, WindowsPath]

- Outputs: N/A

### estimatePointwiseDimension

- Description: Compute the pointwise dimension for each requested point the data stored in the pre-computed db file

- Inputs: Union[PosixPath, WindowsPath], Any, Any, list = None

- Outputs: dict

### plotDimensionEstimateOfPoint

- Description: Save and/or show a plot of the estimated dimension for the given point

- Inputs: Union[PosixPath, WindowsPath], int, Any, Any, Any = 0, Any = 100, int = 100, str = "matplotlib", bool = False, bool = True, bool = False

- Outputs: N/A

### plotDimensionEstimateOfSet

- Description: Save and/or show a scatter plot representing the pointwise dimension estimates

- Inputs: Union[PosixPath, WindowsPath], Any, Any, str, str = "matplotlib", bool = False, bool = True, bool = False

- Outputs: N/A
