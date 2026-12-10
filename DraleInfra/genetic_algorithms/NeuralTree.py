##########################################
### Import needed general dependencies ###
##########################################
# DraleInfra objects
from DraleInfra.common_needs.privacy_helper import privacyDecorator
from DraleInfra.common_needs.type_helper import isNumeric, isTupleWithNumericEntries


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
		self._node_index = 2**len(self._node_location)
		for char_index in range(len(self._node_location)):
			if self._node_location[char_index] == "1":
				self._node_index += 2**(len(self._node_location) - char_index - 1)

		# Initialize any additional needed storage
		self._leaf_flag = True
		self._child_0 = None
		self._child_1 = None

	### Define external functions needed for accessing internally stored information ###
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

print(NeuralTreeNode(n_dims = 2, corner_tuple = (0, 0), width_tuple = (1, 1), node_value = 0, node_location = "").getNodeIndex())
print(NeuralTreeNode(n_dims = 2, corner_tuple = (0, 0), width_tuple = (1, 1), node_value = 0, node_location = "0").getNodeIndex())
print(NeuralTreeNode(n_dims = 2, corner_tuple = (0, 0), width_tuple = (1, 1), node_value = 0, node_location = "1").getNodeIndex())
print(NeuralTreeNode(n_dims = 2, corner_tuple = (0, 0), width_tuple = (1, 1), node_value = 0, node_location = "00").getNodeIndex())
print(NeuralTreeNode(n_dims = 2, corner_tuple = (0, 0), width_tuple = (1, 1), node_value = 0, node_location = "01").getNodeIndex())
print(NeuralTreeNode(n_dims = 2, corner_tuple = (0, 0), width_tuple = (1, 1), node_value = 0, node_location = "10").getNodeIndex())
print(NeuralTreeNode(n_dims = 2, corner_tuple = (0, 0), width_tuple = (1, 1), node_value = 0, node_location = "11").getNodeIndex())
