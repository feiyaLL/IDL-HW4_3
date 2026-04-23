import torch

def PadMask(padded_input, input_lengths):
    """ 
    Create a mask for padding positions. 
    Args:
        padded_input: The input tensor, shape (N, T, ...).
        input_lengths: Actual lengths before padding, shape (N,).
    Returns:
        Boolean mask tensor with shape (N, T).
    """
    T = padded_input.size(1)
    mask = torch.arange(T, device=padded_input.device).unsqueeze(0) >= input_lengths.unsqueeze(1)
    return mask

def CausalMask(padded_input):
    """ 
    Create a causal mask for self-attention. 
    Args:
        padded_input: Input tensor, shape (N, T, ...).
    Returns:
        Boolean mask tensor with shape (T, T).
    """
    T = padded_input.size(1)
    mask = torch.triu(torch.ones(T, T, device=padded_input.device), diagonal=1).bool()
    return mask
