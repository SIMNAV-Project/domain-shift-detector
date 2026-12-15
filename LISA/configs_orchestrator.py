from enum import Enum
import numpy as np
import enum

def uniform(embeddings, key_embedding):
    return np.array([1/len(embeddings) for _ in range(len(embeddings))])

def softmax(embeddings, key_embedding):
    distances = [1/eucledean(key_embedding)(e) for e in embeddings]
    exp_distances = np.exp(np.divide(distances, .01))
    return exp_distances / np.sum(exp_distances, axis=0)

class MERGING_STRATEGY(Enum):
    UNIFORM = enum.member(uniform)
    SOFTMAX = enum.member(softmax)

def eucledean(key_embedding):
    return lambda e: np.linalg.norm(e[1] - key_embedding)

class DISTANCE_FUNCTION(Enum):
    EUCLIDEAN = enum.member(eucledean)