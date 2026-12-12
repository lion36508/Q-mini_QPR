# SPDX-License-Identifier: Apache-2.0
"""50M-class single-agent QZ1 V2 recurrent cortex; no self-attention."""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Optional, Sequence
import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class SingleAgentCortexConfig:
    vocab_size: int = 272
    model_dim: int = 512
    num_layers: int = 16
    num_heads: int = 8
    key_dim: int = 64
    value_dim: int = 64
    ffn_dim: int = 1322
    sensory_dim: int = 128
    vitals_dim: int = 16
    action_count: int = 8
    alpha_max: float = 0.999
    rotation_max: float = 4.0
    norm_eps: float = 1e-6

    def __post_init__(self):
        for name in ("vocab_size","model_dim","num_layers","num_heads","key_dim",
                     "value_dim","ffn_dim","sensory_dim","vitals_dim","action_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.num_heads * self.key_dim != self.model_dim:
            raise ValueError("num_heads * key_dim must equal model_dim")
        if self.num_heads * self.value_dim != self.model_dim:
            raise ValueError("num_heads * value_dim must equal model_dim")
        if self.key_dim % 2:
            raise ValueError("key_dim must be even for pairwise Cayley transport")
        for value, name in ((self.alpha_max,"alpha_max"),(self.rotation_max,"rotation_max"),
                            (self.norm_eps,"norm_eps")):
            if isinstance(value, bool) or not isinstance(value,(int,float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.alpha_max >= 1:
            raise ValueError("alpha_max must be strictly below 1")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        scale = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (xf * scale).to(x.dtype) * self.weight.to(x.dtype)


class RecurrentDeltaBlock(nn.Module):
    def __init__(self, c: SingleAgentCortexConfig):
        super().__init__()
        d,h,k,v = c.model_dim,c.num_heads,c.key_dim,c.value_dim
        self.c = c
        self.norm_mem = RMSNorm(d,c.norm_eps)
        self.norm_ffn = RMSNorm(d,c.norm_eps)
        self.q_proj = nn.Linear(d,h*k)
        self.k_proj = nn.Linear(d,h*k)
        self.v_proj = nn.Linear(d,h*v)
        self.out_proj = nn.Linear(h*v,d)
        self.gates = nn.Linear(d,2*h)
        self.pairs = k//2
        self.rotation_weight = nn.Parameter(torch.zeros(h,self.pairs,2))
        self.rotation_bias = nn.Parameter(torch.zeros(h,self.pairs))
        self.ffn_gate = nn.Linear(d,c.ffn_dim)
        self.ffn_up = nn.Linear(d,c.ffn_dim)
        self.ffn_down = nn.Linear(c.ffn_dim,d)

    def _rotate_state(self, state: Tensor, key: Tensor) -> Tensor:
        b,h = key.shape[:2]
        kp = key.float().reshape(b,h,self.pairs,2)
        omega = (kp*self.rotation_weight.float().unsqueeze(0)).sum(-1)
        omega = (omega+self.rotation_bias.float().unsqueeze(0)).clamp(
            -self.c.rotation_max,self.c.rotation_max
        )
        r = 0.5*omega
        den = 1.0+r.square()
        co, si = (1.0-r.square())/den, (2.0*r)/den
        a, z = state[...,0::2], state[...,1::2]
        a2 = co.unsqueeze(-2)*a-si.unsqueeze(-2)*z
        z2 = si.unsqueeze(-2)*a+co.unsqueeze(-2)*z
        return torch.stack((a2,z2),dim=-1).flatten(-2)

    def initial_state(self,batch:int,device:torch.device)->Tensor:
        return torch.zeros(batch,self.c.num_heads,self.c.value_dim,self.c.key_dim,
                           device=device,dtype=torch.float32)

    def forward(self, hidden:Tensor, initial_state:Optional[Tensor]=None,
                eos_mask:Optional[Tensor]=None)->tuple[Tensor,Tensor]:
        if hidden.ndim!=3 or hidden.shape[-1]!=self.c.model_dim:
            raise ValueError("hidden must have shape [batch,time,model_dim]")
        b,t,_=hidden.shape
        if b<=0 or t<=0: raise ValueError("batch and time dimensions must be positive")
        if eos_mask is not None:
            if not isinstance(eos_mask,Tensor) or tuple(eos_mask.shape)!=(b,t):
                raise ValueError("eos_mask must have shape [batch,time]")
            if eos_mask.dtype!=torch.bool or eos_mask.device!=hidden.device:
                raise TypeError("eos_mask must be bool and share hidden device")
        expected=(b,self.c.num_heads,self.c.value_dim,self.c.key_dim)
        if initial_state is None:
            state=self.initial_state(b,hidden.device)
        else:
            if not isinstance(initial_state,Tensor) or tuple(initial_state.shape)!=expected:
                raise ValueError(f"initial_state must have shape {expected}")
            if initial_state.device!=hidden.device or not torch.is_floating_point(initial_state):
                raise TypeError("initial_state must be floating point and share hidden device")
            if not bool(torch.isfinite(initial_state).all()):
                raise ValueError("initial_state contains NaN or Inf")
            state=initial_state.float()

        x=self.norm_mem(hidden)
        q=F.normalize(self.q_proj(x).view(b,t,self.c.num_heads,self.c.key_dim).float(),dim=-1,eps=self.c.norm_eps)
        k=F.normalize(self.k_proj(x).view(b,t,self.c.num_heads,self.c.key_dim).float(),dim=-1,eps=self.c.norm_eps)
        v=self.v_proj(x).view(b,t,self.c.num_heads,self.c.value_dim).float()
        gates=self.gates(x).view(b,t,self.c.num_heads,2).float()
        alpha=self.c.alpha_max*torch.sigmoid(gates[...,0])
        beta=2.0*torch.sigmoid(gates[...,1])
        outputs=[]
        for i in range(t):
            if eos_mask is not None:
                state=torch.where(eos_mask[:,i].view(b,1,1,1),torch.zeros_like(state),state)
            ki,qi,vi=k[:,i],q[:,i],v[:,i]
            rotated=self._rotate_state(state,ki)
            projected=torch.einsum("bhvk,bhk->bhv",rotated,ki)
            a=alpha[:,i].view(b,self.c.num_heads,1,1)
            w=beta[:,i].view(b,self.c.num_heads,1,1)
            state=a*(rotated-w*projected.unsqueeze(-1)*ki.unsqueeze(-2)) \
                  + w*vi.unsqueeze(-1)*ki.unsqueeze(-2)
            outputs.append(torch.einsum("bhvk,bhk->bhv",state,qi).flatten(1))
        memory=torch.stack(outputs,dim=1).to(hidden.dtype)
        hidden=hidden+self.out_proj(memory)
        f=self.norm_ffn(hidden)
        hidden=hidden+self.ffn_down(F.silu(self.ffn_gate(f))*self.ffn_up(f))
        return hidden,state


@dataclass(frozen=True)
class CortexOutput:
    logits: Tensor
    action_logits: Tensor
    value: Tensor
    uncertainty: Tensor
    states: tuple[Tensor,...]


class SingleAgent50MCortex(nn.Module):
    """One 50M-class cortex. Training batch rows are samples, not agents."""
    def __init__(self,c:SingleAgentCortexConfig=SingleAgentCortexConfig()):
        super().__init__()
        self.config=c
        d=c.model_dim
        self.token_embedding=nn.Embedding(c.vocab_size,d)
        self.sensory_projection=nn.Linear(c.sensory_dim,d)
        self.vitals_projection=nn.Linear(c.vitals_dim,d)
        self.memory_context_projection=nn.Linear(d,d)
        self.blocks=nn.ModuleList([RecurrentDeltaBlock(c) for _ in range(c.num_layers)])
        self.final_norm=RMSNorm(d,c.norm_eps)
        self.action_head=nn.Linear(d,c.action_count)
        self.value_head=nn.Linear(d,1)
        self.uncertainty_head=nn.Linear(d,1)

    def parameter_count(self)->int:
        return sum(p.numel() for p in self.parameters())

    def forward(self,input_ids:Tensor,*,sensory:Optional[Tensor]=None,
                vitals:Optional[Tensor]=None,memory_context:Optional[Tensor]=None,
                initial_states:Optional[Sequence[Tensor]]=None,
                eos_mask:Optional[Tensor]=None)->CortexOutput:
        if not isinstance(input_ids,Tensor) or input_ids.ndim!=2:
            raise ValueError("input_ids must have shape [batch,time]")
        if input_ids.dtype not in (torch.int32,torch.int64):
            raise TypeError("input_ids must use int32 or int64")
        b,t=input_ids.shape
        if b<=0 or t<=0: raise ValueError("batch and time dimensions must be positive")
        if input_ids.device!=self.token_embedding.weight.device:
            raise ValueError("input_ids and model must share a device")
        if bool((input_ids<0).any()) or bool((input_ids>=self.config.vocab_size).any()):
            raise ValueError("input_ids contain an out-of-vocabulary token")
        hidden=self.token_embedding(input_ids.long())
        for source,projection,width,name in (
            (sensory,self.sensory_projection,self.config.sensory_dim,"sensory"),
            (vitals,self.vitals_projection,self.config.vitals_dim,"vitals"),
            (memory_context,self.memory_context_projection,self.config.model_dim,"memory_context"),
        ):
            if source is None: continue
            if not isinstance(source,Tensor) or tuple(source.shape)!=(b,t,width):
                raise ValueError(f"{name} must have shape [batch,time,{width}]")
            if source.device!=hidden.device or source.dtype!=hidden.dtype:
                raise TypeError(f"{name} must match hidden device and dtype")
            if not bool(torch.isfinite(source).all()): raise ValueError(f"{name} contains NaN or Inf")
            hidden=hidden+projection(source)
        if eos_mask is not None:
            if not isinstance(eos_mask,Tensor) or tuple(eos_mask.shape)!=(b,t):
                raise ValueError("eos_mask must have shape [batch,time]")
            if eos_mask.dtype!=torch.bool or eos_mask.device!=hidden.device:
                raise TypeError("eos_mask must be bool and share model device")
        if initial_states is not None and len(initial_states)!=len(self.blocks):
            raise ValueError(f"initial_states must contain {len(self.blocks)} states")
        states=[]
        for i,block in enumerate(self.blocks):
            initial=None if initial_states is None else initial_states[i]
            hidden,state=block(hidden,initial,eos_mask)
            states.append(state)
        hidden=self.final_norm(hidden)
        return CortexOutput(
            logits=F.linear(hidden,self.token_embedding.weight),
            action_logits=self.action_head(hidden),
            value=self.value_head(hidden).squeeze(-1),
            uncertainty=torch.sigmoid(self.uncertainty_head(hidden).squeeze(-1)),
            states=tuple(states),
        )


__all__=["SingleAgentCortexConfig","SingleAgent50MCortex","CortexOutput","RecurrentDeltaBlock","RMSNorm"]
