# Board Games — General Information

The 'board_games' repository contains the building blocks needed for rendering game boards using beveled polygons.

#  Board Renders [(Link)](/DraleInfra/board_games/Board.py)

The idea of the Board class is that it takes lists of polygons and associated locations as input and outputs the result into a single rendered image. Note that the bevel, sun and color settings can be adjusted for each polygon in the board as defined for the Polygon class seen below.

## Board — Class

### Board.\_\_init\_\_

- Description: Process the provided lists of polygons and locations, also initialize the hash structure for efficiency

- Inputs: int, list, list, list

- Outputs: N/A

### Board.preprocessAllBevelInfo

- Description: Preprocess all information related to the bevel for all polygons (or a specific one if index is provided)

- Inputs: Any, Any, int = None

- Outputs: N/A

### Board.preprocessAllSunInfo

- Description: Preprocess all information related to the sun for all polygons (or a specific one if index is provided)

- Inputs: Any, Any, int = None

- Outputs: N/A

### Board.closeFigures

- Description: Close the figures associated with all polygons and reset the flags

- Inputs: N/A

- Outputs: N/A

### Board.setTintShade

- Description: Set the tint shade for all polygons (or a specific one if index is provided)

- Inputs: RGB, int = None

- Outputs: N/A

### Board.render

- Description: Return a PIL image render of the board with the preprocessed settings

- Inputs: int, Any = 0, Any = 1

- Outputs: Image.Image

# Beveled Polygons [(Link)](/DraleInfra/board_games/Polygon.py)

The Polygon class takes as input lists of x-values and y-values and assembles them into a polygon (in the mathematical sense). These shapes can then be rendered according to provided physical parameters such as (1) angle and size of a beveled edge, (2) angle and attitude of a virtual light source, and (3) a tint shape to adjust the overall color of the render.

## Polygon — Class

### Polygon.\_\_init\_\_

- Description: Process the provided vertex location lists and make sure they define a valid polygon shape

- Inputs: int, list, list

- Outputs: N/A

### Polygon.rotate

- Description: Rotate the vertices the given number of degrees about the given center point

- Inputs: Any, Any = 0, Any = 0

- Outputs: N/A

### Polygon.scale

- Description: Scale the vertices by the given factor about the given center point

- Inputs: Any, Any = 0, Any = 0

- Outputs: N/A

### Polygon.closeFigure

- Description: Have matplotlib close the current render figure to save on memory and update the flags accordingly

- Inputs: N/A

- Outputs: N/A

### Polygon.preprocessBevelInfo

- Description: Preprocess all information related to the bevel

- Inputs: Any, Any

- Outputs: N/A

### Polygon.preprocessSunInfo

- Description: Preprocess all information related to the sun

- Inputs: Any, Any

- Outputs: N/A

### Polygon.computeRenderInfo

- Description: Return a dictionary of values relevant to the rendering of the polygon (accounting for an optional shift)

- Inputs: Any = 0, Any = 1, RGB = RGB((255, 255, 255)), Any = 0, Any = 0

- Outputs: dict

### Polygon.render

- Description: Return a PIL image render of the polygon with the preprocessed settings

- Inputs: int, Any = 0, Any = 1, RGB = RGB((255, 255, 255))

- Outputs: Image.Image

### Polygon.getInfo

- Description: Return a dictionary of information relevant to this polygon

- Inputs: N/A

- Outputs: dict

## Defined Constant(s)

### SQUARE_1x1 — Polygon

- Description: A square filling the area given by [0,1]x[0,1]

### TRIANGLE_1x1_NE — Polygon

- Description: A triangle contained the area given by [0,1]x[0,1] with hypotenuse opposite the northeast corner

### TRIANGLE_1x1_NW — Polygon

- Description: A triangle contained the area given by [0,1]x[0,1] with hypotenuse opposite the northwest corner

### TRIANGLE_1x1_SE — Polygon

- Description: A triangle contained the area given by [0,1]x[0,1] with hypotenuse opposite the southeast corner

### TRIANGLE_1x1_SW — Polygon

- Description: A triangle contained the area given by [0,1]x[0,1] with hypotenuse opposite the southwest corner

### HEXAGON_2x3 — Polygon

- Description: A non-regular hexagon contained the area given by [0,2]x[0,3]

### HEXAGON_3x2 — Polygon

- Description: A non-regular hexagon contained the area given by [0,3]x[0,2]

### HEXAGON_REGULAR_TALL — Polygon

- Description: A regular hexagon with a vertex at (0,0) oriented to be as tall as possible

### HEXAGON_REGULAR_WIDE — Polygon

- Description: A regular hexagon with a vertex at (0,0) oriented to be as wide as possible
