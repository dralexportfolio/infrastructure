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
neural_tree_node_decorator = privacyDecorator([],						# class variables
							 				  deepcopy_flag = False)

# Define the class with private attributes
@neural_tree_node_decorator
class NeuralTreeNone:
	### Initialize the class ###
	def __init__(self, n_dims:int, corner_tuple:tuple, width_tuple:tuple):
		# Verify the inputs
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