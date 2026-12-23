import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    y = np.array(y)
    #returns classes as first array and counts as the second array
    classes, counts = np.unique(y, return_counts = True)
    probs = counts / len(y)

    result = -np.sum(probs * np.log2(probs))
    return float(result)
    
    
    

    
    