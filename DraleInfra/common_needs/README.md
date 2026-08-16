# Common Needs — General Information

The 'common_needs' repository contains frequently used code which is a shared dependency for multiple projects.

# Color Helper [(Link)](/DraleInfra/common_needs/color_helper.py)

Various modules in Python (e.g. Matplotlib and Plotly) use different conventions for how RGB colors are handled. The main idea of the color helper script is that it allows for easy conversion between these conventions (using the RGB class defined in this file). In addition, the color maps of Matplotlib and color scales of Plotly are easily accessible from this script in the form of this RGB format conversion object.

## RGB — Class

### RGB.\_\_init\_\_

- Description: Attempt to extract and store red, green and blue values from a variety of possible input formats

- Inputs: Any

- Outputs: N/A

### RGB.asStringHex

- Description: Return RGB values a string of hexadecimal digits

- Inputs: N/A

- Outputs: str

### RGB.asStringTuple

- Description: Return RGB values as a string of values between 0 and 255

- Inputs: N/A

- Outputs: str

### RGB.asTupleFloat

- Description: Return RGB values as a tuple of values between 0 and 1

- Inputs: N/A

- Outputs: Tuple[float, float, float]

### RGB.asTupleInt

- Description: Return RGB values as a tuple of values between 0 and 255

- Inputs: N/A

- Outputs: Tuple[int, int, int]

## Defined Constant(s)

### ALL_MATPLOTLIB_COLORMAPS — Dictionary

- Description: A dictionary where keys are matplotlib colormap names and values are lists of RGB objects

### ALL_PLOTLY_COLOR_SCALES_BY_TYPE — Dictionary

- Description: A dictionary (split into scale types) where keys are plotly color scale names and values are lists of RGB objects

### DEFAULT_SPECTRUM — List

- Description: The default list of RGB objects for use in the customSpectrum function

## Defined Function(s)

### customSpectrum

- Description: Compute an RGB object using an interpolation parameter on a list of RGB objects

- Inputs: Any, List[RGB] = DEFAULT_SPECTRUM, bool = True

- Outputs: RGB

# LaTeX Helper [(Link)](/DraleInfra/common_needs/latex_helper.py)

This script runs in its entirety upon opening. The idea is that it (1) lets the user open a .txt file containing an equation written in LaTeX, (2) renders that equation using Matplotlib, (3) lets the user select a location to which the render should be saved, and (4) saves the rendered equation to a .png file. Note that only a single equation should be defined in each .txt file provided to the script. In addition, the MIN_WIDTH and MIN_HEIGHT parameters can be set in the .py file as lower bounds (in inches) on the render's dimensions; if not provided then the dimensions will be automatically selected.

# Privacy Helper [(Link)](/DraleInfra/common_needs/privacy_helper.py)

As far as programming languages go, Python leaves much to be desired in terms of the concepts of public and private class attributes. The privacy helper script defines a class decorator which allows the user to specify attributes (both variables and functions) which should be accessible only from within the class itself. In addition, the ability for said class to be deep-copied can be controlled via a boolean which is passed to the decorator upon initialization of the class.

## Defined Function(s)

### privacyDecorator

- Description: Modify the get, set and delete methods of the provided class to make the provided list of attribute names only accessible from inside the class itself

- Inputs: list, bool = True

- Outputs: Any

# Spline Helper [(Link)](/DraleInfra/common_needs/spline_helper.py)

Interpolation between data points is an important tool used in a variety of settings. The spline helper script defines an abstract Spline class with basic infrastructure required for various types of interpolation. The file also contains linear and natural cubic splines built upon this abstract class but in principle other forms of interpolation could be built as well.

## Spline(ABC) — Class

### Spline.\_\_init\_\_

- Description: Perform abstract but necessary processing and verification on the provided x-values and y-values

- Inputs: list, list

- Outputs: N/A

### Spline.getPlotInfo

- Description: Return a dictionary of information required for plotting this spline between the provided lower and upper bounds

- Inputs: Any = None, Any = None

- Outputs: dict

### Spline.plot

- Description: Save and/or show a plot showing spline information between the provided lower and upper bounds using the given engine

- Inputs: Any = None, Any = None, bool = False, bool = True, str = "matplotlib"

- Outputs: N/A

### Spline.evaluate

- Description: Determine the y-value of the spline at the provided x-value (note: abstract version verifies inputs and computes region index)

- Inputs: Any

- Outputs: Any

## LinearSpline(Spline) — Class

### LinearSpline.\_\_init\_\_

- Description: Use the super-class's init function, then pre-compute the base values and slope needed for this spline

- Inputs: list, list

- Outputs: N/A

### LinearSpline.evaluate

- Description: Determine the y-value of the spline at the provided x-value

- Inputs: Any

- Outputs: Any

## NaturalCubicSpline(Spline) — Class

### NaturalCubicSpline.\_\_init\_\_

- Description: Use the super-class's init function, then solve a system to get needed polynomial coefficients

- Inputs: list, list

- Outputs: N/A

### NaturalCubicSpline.evaluate

- Description: Determine the y-value of the spline at the provided x-value

- Inputs: Any

- Outputs: Any

# SQLite Helper [(Link)](/DraleInfra/common_needs/sqlite_helper.py)

SQL databases are a very useful tool for storing large amounts of data. The SQLite helper script contains the ConnectionManager class (for maintaining a fast connection between Python and the database file) as well as a variety of functions for executing common commands on the database (such as reading and writing data).

## ConnectionManager — Class

### ConnectionManager.\_\_init\_\_

- Description: Create and store a connection to a db file at the provided location, also store a maximum buffer size parameter between 1 and 1000

- Inputs: Union[PosixPath, WindowsPath], int = 100

- Outputs: N/A

### ConnectionManager.checkTableName

- Description: Verify that the table is (or isn't) present in the given db file (without checking existence of the db file), returns the list of table names

- Inputs: str = None, bool = True

- Outputs: list

### ConnectionManager.checkColumnName

- Description: Verify that the column name is (or isn't) present in the given table of the given db file (without checking existence of the db file or table), returns a list of column names

- Inputs: str, str = None, bool = True

- Outputs: list

### ConnectionManager.checkRowCount

- Description: Verify that the row count in the given table of the given db file is above the threshold (without checking existence of the db file or table), returns the number of rows

- Inputs: str, int = None

- Outputs: int

### ConnectionManager.getActiveFlag

- Description: Return the active flag

- Inputs: N/A

- Outputs: bool

### ConnectionManager.getBufferSize

- Description: Return the current buffer size

- Inputs: N/A

- Outputs: int

### ConnectionManager.getConnection

- Description: Return the db file connection

- Inputs: N/A

- Outputs: Connection

### ConnectionManager.getCursor

- Description: Return the db file cursor

- Inputs: N/A

- Outputs: Cursor

### ConnectionManager.getDBPath

- Description: Return the db file path

- Inputs: N/A

- Outputs: Union[PosixPath, WindowsPath]

### ConnectionManager.getDBPath

- Description: Return the db file path

- Inputs: N/A

- Outputs: Union[PosixPath, WindowsPath]

### ConnectionManager.getMaxBufferSize

- Description: Return the maximum buffer size

- Inputs: N/A

- Outputs: int

### ConnectionManager.execute

- Description: Execute the given query and handle buffer behavior (if needed), also return the cursor so results can be read

- Inputs: str, bool, list = None

- Outputs: Cursor

### ConnectionManager.commit

- Description: Commit any outstanding changes in the buffer and reset the buffer size

- Inputs: N/A

- Outputs: N/A

### ConnectionManager.close

- Description: Close the connection to the db file after commiting any outstanding changes, also set the active flag of the class to False

- Inputs: N/A

- Outputs: N/A

## Defined Constant(s)

### ALLOWED_COLUMN_TYPES — List

- Description: A list containing the column types allowed by SQLite3, used by several functions contained in this script to make sure additions to the db file are valid

## Defined Function(s) — Table Management

### addTable

- Description: Add a table to the given db file (or replaces an existing table with an empty one if needed)

- Inputs: ConnectionManager, str, list, list, bool = True

- Outputs: N/A

### deleteTable

- Description: Delete an existing table from the given db file

- Inputs: ConnectionManager, str

- Outputs: N/A

## Defined Function(s) — Reading From Database

### getExistingTables

- Description: Read the list of tables which currently exist in the given db file

- Inputs: ConnectionManager

- Outputs: list

### getColumnNames

- Description: Read the column names from the needed table in the given db file

- Inputs: ConnectionManager, str

- Outputs: list

### getColumnTypes

- Description: Read the column types from the needed table in the given db file

- Inputs: ConnectionManager, str

- Outputs: list

### getRowCount

- Description: Read the number of rows from the needed table in the given db file

- Inputs: ConnectionManager, str

- Outputs: int

### readTable

- Description: Read the entire needed table from the given db file

- Inputs: ConnectionManager, str

- Outputs: dict

### readColumn

- Description: Read the needed column from the given table in the given db file

- Inputs: ConnectionManager, str, str

- Outputs: list

### readRow

- Description: Read the needed row from the given table in the given db file

- Inputs: ConnectionManager, str, int

- Outputs: list

### readEntry

- Description: Read the needed entry at a given row and column from the given table in the given db file

- Inputs: ConnectionManager, str, str, int

- Outputs: Any

## Defined Function(s) — Writing To Database

### appendColumn

- Description: Add a new empty column to the right of an existing table in the given db file, populate it if new column is provided

- Inputs: ConnectionManager, str, str, str, list = None

- Outputs: N/A

### appendRow

- Description: Add a new empty row to the bottom of an existing table in the given db file, populate it if new row is provided

- Inputs: ConnectionManager, str, list = None

- Outputs: N/A

### deleteColumn

- Description: Delete a column from an existing table in the given db file

- Inputs: ConnectionManager, str, str

- Outputs: N/A

### deleteRow

- Description: Delete a row from an existing table in the given db file and update the 'row_index' column

- Inputs: ConnectionManager, str, int

- Outputs: N/A

### replaceColumn

- Description: Replace an existing column with new values in an existing table in the given db file

- Inputs: ConnectionManager, str, str, list

- Outputs: N/A

### replaceRow

- Description: Replace an existing row with new values in an existing table in the given db file

- Inputs: ConnectionManager, str, int, list

- Outputs: N/A

### replaceEntry

- Description: Replace an entry at the given row and column for an existing table in the given db file

- Inputs: ConnectionManager, str, str, int, Any

- Outputs: N/A

### swapRows

- Description: Swap two existing rows with each others' values in an existing table in the given db file

- Inputs: ConnectionManager, str, int, int

- Outputs: N/A

## Defined Function(s) — Sorting Tables

### sortTable

- Description: Replace the given table with a version sorted in the needed order

- Inputs: ConnectionManager, str, str, bool

- Outputs: N/A

# Tkinter Helper [(Link)](/DraleInfra/common_needs/tkinter_helper.py)

The Tkinter script is designed to be a wrapper for making Tkinter easier to use. Right now the main use of this script is to save and load files using dialog boxes, but the long-term plan is to add all the functions needed for easily drawing the canvas objects required for GUI applications.

## Defined Function(s) — Dialog Boxes

### askDirectory

- Description: Create a pathlib object referring to an existing local directory (return None if none selected)

- Inputs: str = "Please Select A Directory To Open"

- Outputs: Union[PosixPath, WindowsPath]

### askOpenFilename

- Description: Create a pathlib object referring to an existing local file (return None if none selected)

- Inputs: list = None, str = "Please Select A File To Open"

- Outputs: Union[PosixPath, WindowsPath]

### askSaveFilename

- Description: Create a pathlib object referring to a new local file (return None if none selected)

- Inputs: list = None, str = "Please Select A Save Destination"

- Outputs: Union[PosixPath, WindowsPath]

## Defined Function(s) — Frames and Canvases

### createWindow

- Description: Create a Tkinter frame object with the given parameters

- Inputs: Any, Any, str, bool = False

- Outputs: Tk

### createCanvas

- Description: Create a canvas on the associated window with the given parameters

- Inputs: Tk, RGB

- Outputs: Canvas

## Defined Function(s) — Drawing Objects

### createRectangle

- Description: Create a rectangle object with the given parameters on the given canvas

- Inputs: Canvas, Any, Any, Any, Any, RGB

- Outputs: N/A

# Type Helper [(Link)](/DraleInfra/common_needs/type_helper.py)

In addition to a lack of privacy, Python inherently doesn't really enforce type checking (and instead treats provided argument types as suggestions). There are a variety of common solutions for this problem, but for myself I simply use the type helper script as a shortcut to check types I frequently use in my project.

## Defined Function(s)

### isNumeric

- Description: Determine if the provided value is of the allowed numeric type (including numpy if needed)

- Inputs: Any, bool = False

- Outputs: bool

### tolerantlyCompare

- Description: Perform the needed comparison of the values to be within the given threshold (including numpy if needed)

- Inputs: Any, str, Any, Any = 10**-6, bool = False

- Outputs: bool

### isDictionaryWithNumericKeys

- Description: Determine if the keys of the provided dictionary are all numeric (including numpy if needed)

- Inputs: dict, bool = False

- Outputs: bool

### isDictionaryWithNumericValues

- Description: Determine if the values of the provided dictionary are all numeric (including numpy if needed)

- Inputs: dict, bool = False

- Outputs: bool

### isDictionaryWithStringKeys

- Description: Determine if the keys of the provided dictionary are all strings (non-empty if needed)

- Inputs: dict, bool = True

- Outputs: bool

### isDictionaryWithStringValues

- Description: Determine if the values of the provided dictionary are all strings (non-empty if needed)

- Inputs: dict, bool = True

- Outputs: bool

### isDictionaryWithTupleKeys

- Description: Determine if the keys of the provided dictionary are all tuples (non-empty if needed)

- Inputs: dict, bool = True

- Outputs: bool

### isDictionaryWithTupleValues

- Description: Determine if the values of the provided dictionary are all tuples (non-empty if needed)

- Inputs: dict, bool = True

- Outputs: bool

### isDictionaryWithListValues

- Description: Determine if the values of the provided dictionary are all lists (non-empty if needed)

- Inputs: dict, bool = True

- Outputs: bool

### isDictionaryWithListValues

- Description: Determine if the values of the provided dictionary are all dictionaries (non-empty if needed)

- Inputs: dict, bool = True

- Outputs: bool

### isListWithNumericEntries

- Description: Determine if the entries of the provided list are all numeric (including numpy if needed)

- Inputs: dict, bool = False

- Outputs: bool

### isListWithStringEntries

- Description: Determine if the entries of the provided list are all strings (non-empty if needed)

- Inputs: dict, bool = True

- Outputs: bool

### isListWithTupleEntries

- Description: Determine if the entries of the provided list are all tuples (non-empty if needed)

- Inputs: dict, bool = True

- Outputs: bool

### isListWithListEntries

- Description: Determine if the entries of the provided list are all lists (non-empty if needed)

- Inputs: dict, bool = True

- Outputs: bool

### isListWithDictionaryEntries

- Description: Determine if the entries of the provided list are all dictionaries (non-empty if needed)

- Inputs: dict, bool = True

- Outputs: bool

# Vector Helper [(Link)](/DraleInfra/common_needs/vector_helper.py)

The vector field helper script contains two important classes. The VectorField class stores a grid of vectors which allows for computation and visualization of Jacobian-related values for the field. The VectorFieldGenerator class allows for stochastic creation of VectorField objects using interpolation between randomly chosen "base vectors". Note that the multiprocessing module is used to speed up computation and rendering of these fields.

## VectorField — Class

### VectorField.\_\_init\_\_

- Description: Parse and store the provided x-data and y-data associated with a 2-dimensional vector field of the given size

- Inputs: int, int, ndarry, ndarry

- Outputs: N/A

### VectorField.applyAffineTransformation

- Description: Apply an affine transformation to each vector in the field

- Inputs: Any, Any, Any, Any, Any = 0, Any = 0

- Outputs: N/A

### VectorField.plotVectorField

- Description: Save and/or show a requested plot of the vector field using Matplotlib

- Inputs: int, str, bool = True, bool = False

- Outputs: N/A

### VectorField.computeDerivativeInfo

- Description: Compute all derivative-related values for the vector field

- Inputs: N/A

- Outputs: N/A

### VectorField.renderDerivativeInfo

- Description: Render the needed PCA combination of derivative-related values of the vector field, return the resulting PIL image object

- Inputs: bool, bool, bool, bool = True, bool = False

- Outputs: Image.Image

## VectorFieldGenerator — Class

### VectorFieldGenerator.\_\_init\_\_

- Description: Create a grid of the needed size and store the provided vector field generation parameters

- Inputs: int, int, **kwargs

- Outputs: N/A

### VectorFieldGenerator.generate

- Description: Return a VectorField object generated by randomly creating base vectors and interpolating as needed

- Inputs: Any, int = None

- Outputs: VectorField
