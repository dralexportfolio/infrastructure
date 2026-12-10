##########################################
### Import needed general dependencies ###
##########################################
# DraleInfra objects
from DraleInfra.common_needs.privacy_helper import privacyDecorator
from DraleInfra.common_needs.type_helper import isNumeric, isTupleWithNumericEntries

# Addtional dependencies
from random import randint, random
from typing import Self, Tuple


########################################################
### Define a class used for nodes of the neural tree ###
########################################################
# Create the decorator needed for making the attributes private
neural_tree_node_decorator = privacyDecorator(["_child_0",				# class variables
											   "_child_1",
											   "_corner_tuple",
											   "_leaf_flag",
											   "_n_dims",
											   "_node_index",
											   "_node_location",
											   "_node_value",
											   "_width_tuple"],
							 				  deepcopy_flag = False)

# Define the class with private attributes
@neural_tree_node_decorator
class NeuralTreeNode:
	### Initialize the class ###
	def __init__(self, n_dims:int, corner_tuple:tuple, width_tuple:tuple, node_value:float, node_location:str):
		# Verify the domain inputs
		# Types
		assert type(n_dims) == int, "NeuralTreeNode::__init__: Provided value for 'n_dims' must be an int object"
		assert isTupleWithNumericEntries(corner_tuple, include_numpy_flag = True) == True, "NeuralTreeNode::__init__: Provided value for 'corner_tuple' must be a tuple object with numeric entries"
		assert isTupleWithNumericEntries(width_tuple, include_numpy_flag = True) == True, "NeuralTreeNode::__init__: Provided value for 'width_tuple' must be a tuple object with numeric entries"
		# Values
		assert n_dims > 0, "NeuralTreeNode::__init__: Provided value for 'n_dims' must be positive"
		assert len(corner_tuple) == n_dims, "NeuralTreeNode::__init__: Provided value for 'corner_tuple' must have length equal to provided value for 'n_dims'"
		assert len(width_tuple) == n_dims, "NeuralTreeNode::__init__: Provided value for 'width_tuple' must have length equal to provided value for 'n_dims'"
		for index in range(n_dims):
			assert -float("inf") < corner_tuple[index] and corner_tuple[index] < float("inf"), "NeuralTreeNode::__init__: Provided value for 'corner_tuple' must have entries which are finite"
			assert 0 < width_tuple[index] and width_tuple[index] < float("inf"), "NeuralTreeNode::__init__: Provided value for 'width_tuple' must have entries which are positive and finite"

		# Verify the node value input
		assert isNumeric(node_value, include_numpy_flag = True) == True, "NeuralTreeNode::__init__: Provided value for 'node_value' must be numeric"
		assert -float("inf") < node_value and node_value < float("inf"), "NeuralTreeNode::__init__: Provided value for 'node_value' must be finite"

		# Verify the node location input
		assert type(node_location) == str, "NeuralTreeNode::__init__: Provided value for 'node_location' must be a str object"
		assert set(node_location).issubset(set("01")), "NeuralTreeNode::__init__: Provided value for 'node_location' must have only '0' and '1' as characters in the string"

		# Store the provided values
		self._n_dims = n_dims
		self._corner_tuple = corner_tuple
		self._width_tuple = width_tuple
		self._node_value = node_value
		self._node_location = node_location

		# Compute the node index using the node location
		self._node_index = int("1" + self._node_location, 2)

		# Initialize any additional needed storage
		self._leaf_flag = True
		self._child_0 = None
		self._child_1 = None

	### Define external functions needed for accessing internally stored information ###
	def getChildNodes(self) -> Tuple[Self, Self]:
		# Return the stored child nodes (or None if they don't exist)
		return (self._child_0, self._child_1)
		
	def getNodeDepth(self) -> int:
		# Return an integer indicating the node depth in the tree
		return len(self._node_location)
		
	def getNodeIndex(self) -> int:
		# Return an integer indicating the node index in the tree
		return self._node_index
		
	def getNodeLocation(self) -> str:
		# Return a string indicating the node location in the tree
		return self._node_location

	def getNodeValue(self) -> float:
		# Return a number indicating the node value in the tree
		return self._node_value
		
	def getLeafFlag(self) -> bool:
		# Return a boolean indicating if this node is a leaf
		return self._leaf_flag

	### Define functions related to managing child nodes ###
	def generateChildNodes(self) -> Tuple[Self, Self]:
		# Perform the steps necessary for creating a pair of child nodes
		# Randomly generate all necessary parameters for defining the child nodes
		# Dimension along which to subdivide
		cut_index = randint(0, self._n_dims)
		# Relative percent at which cut occurs
		cut_percent = random()
		# Node values
		node_value_0 = 2 * random() - 1
		node_value_1 = 2 * random() - 1

		# Compute the corner and width tuples for the child nodes
		# Initialize as lists
		corner_tuple_0 = [None for _ in range(self._n_dims)]
		corner_tuple_1 = [None for _ in range(self._n_dims)]
		width_tuple_0 = [None for _ in range(self._n_dims)]
		width_tuple_1 = [None for _ in range(self._n_dims)]
		# Compute the entries accordingly
		for dim_index in range(self._n_dims):
			if dim_index == cut_index:
				# Cut along this dimension
				corner_tuple_0[dim_index] = self._corner_tuple[dim_index]
				corner_tuple_1[dim_index] = self._corner_tuple[dim_index] + self._width_tuple[dim_index] * cut_percent
				width_tuple_0[dim_index] = self._width_tuple[dim_index] * cut_percent
				width_tuple_1[dim_index] = self._width_tuple[dim_index] * (1 - cut_percent)
			else:
				# Don't cut along this dimension
				corner_tuple_0[dim_index] = self._corner_tuple[dim_index]
				corner_tuple_1[dim_index] = self._corner_tuple[dim_index]
				width_tuple_0[dim_index] = self._width_tuple[dim_index]
				width_tuple_1[dim_index] = self._width_tuple[dim_index]
		# Convert to tuples
		corner_tuple_0 = tuple(corner_tuple_0)
		corner_tuple_1 = tuple(corner_tuple_1)
		width_tuple_0 = tuple(width_tuple_0)
		width_tuple_1 = tuple(width_tuple_1)

		# Generate the child nodes accordingly
		self._child_0 = NeuralTreeNode(n_dims = self._n_dims,
									   corner_tuple = corner_tuple_0,
									   width_tuple = width_tuple_0,
									   node_value = node_value_0,
									   node_location = "0" + self._node_location)
		self._child_1 = NeuralTreeNode(n_dims = self._n_dims,
									   corner_tuple = corner_tuple_1,
									   width_tuple = width_tuple_1,
									   node_value = node_value_1,
									   node_location = "1" + self._node_location)
		
		# Mark that this node is no longer a leaf node
		self._leaf_flag = False

		# Return the newly created child nodes
		return (self._child_0, self._child_1)

	def removeChildNodes(self):
		# Perform the steps necessary for deleting any existing child nodes
		if self._leaf_flag == False:
			# Delete the child nodes
			self._child_0 = None
			self._child_1 = None

			# Mark that this node is now a leaf node
			self._leaf_flag = True

root = NeuralTreeNode(n_dims = 2, corner_tuple = (0, 0), width_tuple = (1, 1), node_value = 0, node_location = "")
child_0, child_1 = root.generateChildNodes()
child_00, child_01 = child_0.generateChildNodes()
child_10, child_11 = child_1.generateChildNodes()

print(root.getNodeIndex())
print(child_0.getNodeIndex())
print(child_1.getNodeIndex())
print(child_00.getNodeIndex())
print(child_01.getNodeIndex())
print(child_10.getNodeIndex())
print(child_11.getNodeIndex())
