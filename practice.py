import numpy as np

q = np.random.rand(64, 20, 64)
k = q.copy()
v = q.copy()

w_q = np.random.rand(64, 8, 8)
w_k = np.random.rand(64, 8, 8)
w_v = np.random.rand(64, 8, 8)

q = np.einsum('bse,ehn->bhsn', q, w_q)  # (64, 8, 20, 8)
k = np.einsum('bse,ehn->bhsn', k, w_k)
v = np.einsum('bse,ehn->bhsn', v, w_v)

qk = np.einsum('bhsd,bhtd->bhst', q, k)
qk /= np.sqrt(q.shape[-1])
score = np.exp(qk - np.max(qk, axis=-1, keepdims=True))
score /= score.sum(axis=-1, keepdims=True)
print(score.shape)

final = np.einsum('bhst,bhtd->bhsd', score, v)      # (64, 8, 20, 8)
B, H, S, D = final.shape
final = np.einsum('bhsd->bshd', final).reshape(B, S, H * D)
print(final.shape)

def softmax(x: np.ndarray):
    x = x - np.max(x, axis = -1, keepdims=True)
    score = np.exp(x)
    return score / np.sum(score, axis=-1, keepdims=True)

def ReLU(x: np.ndarray):
    return np.maximum(0, x)

arr = np.array([[-1, 2, -3], [4, -5, 6]])
print(ReLU(arr))