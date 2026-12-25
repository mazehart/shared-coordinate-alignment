"""Shared coordinate operations used in the SCA experiments.

Arrays are NumPy or PyTorch objects; the caller supplies the orthonormal
attribute basis and the reference means from the frozen protocol.
"""

def centered_projection(states, basis):
    """Coordinates of isolated words centered over the supplied vocabulary."""
    return (states - states.mean(0)) @ basis


def match_scale(reference_coordinates, word_coordinates):
    """Match the root mean squared length to the centered reference coordinates."""
    return (reference_coordinates ** 2).sum(1).mean() ** 0.5 / (
        (word_coordinates ** 2).sum(1).mean() ** 0.5
    )


def replace(state, mean, basis, target_coordinates):
    """Replace attribute coordinates, keeping the orthogonal residual unchanged."""
    return state + (target_coordinates - (state - mean) @ basis) @ basis.T


def contribution(target_coordinates, basis):
    """Map an attribute vector back to the common residual-state space."""
    return target_coordinates @ basis.T
