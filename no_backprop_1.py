"""
I hereby declare this the "Stick" method, named as such because it was the only thing I could think of that didn't sound as silly as the egg thing this is based off
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

class DenseStick(nn.Module):
	def __init__(self, feat_in, feat_out, count=8, alpha=0.01):
		super().__init__()
		
		self.feat_in      = feat_in
		self.feat_out     = feat_out
		self.count        = count
		self.alpha_bias   = alpha
		self.alpha_weight = math.sqrt(alpha)
				
		self.weights  = nn.Parameter(torch.randn(self.feat_out, self.feat_in))
		self.bias     = nn.Parameter(torch.zeros(self.feat_out))
		
		self.createPerturbations()
	
	def createPerturbations(self):
		# existing + (lowrank_a*lowrank_b^T)(x)
		# existing + lowrank_a*(lowrank_b@x)
		
		self.lowrank_a = torch.cat((
			torch.zeros(1, self.feat_out), # a non-disturbed baselinea
			nn.Parameter(torch.randn(self.count-1, self.feat_out)) * self.alpha_weight
		))
		
		self.lowrank_b = torch.cat((
			torch.zeros(1, self.feat_in), # a non-disturbed baselinea
			nn.Parameter(torch.randn(self.count-1, self.feat_in)) * self.alpha_weight
		))
		
		self.bias_update = torch.cat((
			torch.zeros(1, self.feat_out), # a non-disturbed baseline
			nn.Parameter(torch.randn(self.count-1, self.feat_out)) * self.alpha_bias
		))
	
	def forward(self, x):
		# x is in the form batch, self.count, feat_in
		regular = x @ self.weights.t()
		additional = (x * self.lowrank_b).sum(dim=-1).unsqueeze(-1)  # dot product within each perturbation's channel
		additional = additional * self.lowrank_a.unsqueeze(0)
		
		return regular + additional + self.bias + self.bias_update
	
	def updateWeights(self, reward):
		# reward is of shape (self.count)
		# we want to update the weights by the low rank outer product weighted by the reward for each configuration.
		# Note that we do not want to instantiate more memory than is neccecary
		
		adv = reward-reward[0]
		abs_sum = torch.abs(adv[1:]).sum(0)
		
		if abs_sum == 0:
			self.createPerturbations()
			return
		
		adv = adv[1:] / abs_sum
		
		A = self.lowrank_a[1:] * adv[:, None]
		self.weights.addmm_(A.T, self.lowrank_b[1:])   # weights += A.T @ B, in place
		self.bias.addmv_(self.bias_update[1:].T, adv)  # bias += bias_update.T @ adv, in place
		self.createPerturbations()


class Model(nn.Module):
	def __init__(self, count=8, alpha=0.01):
		super().__init__()
		
		self.count = count
		self.alpha = alpha
		
		self.l1 = DenseStick(3, 20, count=count, alpha=alpha)
		self.l2 = DenseStick(20, 1, count=count, alpha=alpha)
	
	def forward(self, x):
		x = x.unsqueeze(1).expand(-1, self.count, -1)
		out = self.l2(torch.relu(self.l1(x)))
		return torch.sigmoid(out)
	
	def updateWeights(self, reward):
		self.l1.updateWeights(reward)
		self.l2.updateWeights(reward)


def train_pure_parity(steps=1000):
	m = Model()

	X = torch.tensor([
		[0.,0.,0.], [0.,0.,1.], [0.,1.,0.], [0.,1.,1.],
		[1.,0.,0.], [1.,0.,1.], [1.,1.,0.], [1.,1.,1.]
	], dtype=torch.float32)
	y = torch.tensor([[0.],[1.],[1.],[0.],[1.],[0.],[0.],[1.]], dtype=torch.float32)

	for i in range(steps):
		with torch.no_grad():
			o = m(X)                          # [8, count, 1]
			reward = (-(o - y.unsqueeze(2)).square()).sum(0).squeeze(-1)

			if i % 200 == 0 or i == steps-1:
				# take the *baseline* (index 0) prediction
				pred = (o[:, 0, 0] > 0.5).float()
				acc  = (pred == y.squeeze()).float().mean().item()
				# also show which points are still wrong
				wrong = (pred != y.squeeze()).nonzero(as_tuple=True)[0].tolist()
				print(f"iter {i:4d}  reward[0]={reward[0].item():.4f}  "
					  f"acc={acc:.3f}  wrong_idx={wrong}")

			m.updateWeights(reward)

	return m

train_pure_parity()

#batch    =
#count    = 100
#feat_in  = 256
#feat_out = 384
#
#with torch.no_grad():
#	layer = DenseStick(feat_in, feat_out, count)
#	
#	x = torch.randn(batch, count, feat_in)
#	# dummy input
#	
#	out = layer(x)
#	print(out[0,0,0], out.shape)
#	# dummy reward later to be calculated as a function of the output - the reward for the zeroth element (baseline)
#	reward = torch.randn(count)
#	
#	# updates the weights based on the reward for each layer
#	layer.updateWeights(reward)
#	
#	# test the update
#	out = layer(x)
#	print(out[0,0,0], out.shape)