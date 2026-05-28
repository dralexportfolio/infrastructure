# Board Games — General Information

The 'board_games' repository contains the building blocks needed for rendering game boards using beveled polygons.

#  Board Renders [(Link)](/board_games/Board.py)

## Board — Class

The idea of the Board class is that it takes lists of polygons and associated locations as input and outputs the result into a single rendered image. Note that the bevel, sun and color settings can be adjusted for each polygon in the board as defined for the Polygon class seen below.

### Board.\_\_init\_\_

- Description: 

- Inputs: 

- Outputs: 

### Board.preprocessAllBevelInfo

- Description: 

- Inputs: 

- Outputs: 

### Board.preprocessAllSunInfo

- Description: 

- Inputs: 

- Outputs: 

### Board.closeFigures

- Description: 

- Inputs: 

- Outputs: 

### Board.setTintShade

- Description: 

- Inputs: 

- Outputs: 

### Board.render

- Description: 

- Inputs: 

- Outputs: 

# Beveled Polygons [(Link)](/board_games/Polygon.py)

The Polygon class takes as input lists of x-values and y-values and assembles them into a polygon (in the mathematical sense). These shapes can then be rendered according to provided physical parameters such as (1) angle and size of a beveled edge, (2) angle and attitude of a virtual light source, and (3) a tint shape to adjust the overall color of the render.

## Polygon — Class

### Polygon.\_\_init\_\_

- Description: 

- Inputs: 

- Outputs: 

### Polygon.rotate

- Description: 

- Inputs: 

- Outputs: 

### Polygon.scale

- Description: 

- Inputs: 

- Outputs: 

### Polygon.closeFigure

- Description: 

- Inputs: 

- Outputs: 

### Polygon.preprocessBevelInfo

- Description: 

- Inputs: 

- Outputs: 

### Polygon.preprocessSunInfo

- Description: 

- Inputs: 

- Outputs: 

### Polygon.computeRenderInfo

- Description: 

- Inputs: 

- Outputs: 

### Polygon.render

- Description: 

- Inputs: 

- Outputs: 

### Polygon.getInfo

- Description: 

- Inputs: 

- Outputs: 

## Defined Constant(s)

### SQUARE_1x1 — Polygon

- Description: 

### TRIANGLE_1x1_NE — Polygon

- Description: 

### TRIANGLE_1x1_NW — Polygon

- Description: 

### TRIANGLE_1x1_SE — Polygon

- Description: 

### TRIANGLE_1x1_SW — Polygon

- Description: 

### HEXAGON_2x3 — Polygon

- Description: 

### HEXAGON_3x2 — Polygon

- Description: 

### HEXAGON_REGULAR_TALL — Polygon

- Description: 

### HEXAGON_REGULAR_WIDE — Polygon

- Description: 
