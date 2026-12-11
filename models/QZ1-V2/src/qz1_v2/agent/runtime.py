# SPDX-License-Identifier: Apache-2.0
"""One-agent orchestration: reflex -> homeostasis -> recall -> neural cortex."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Sequence
import torch
from torch import Tensor

from .episodic_store import SQLiteEpisodicStore, RetrievedEpisode
from .instincts import (
    HomeostasisDecision,HomeostasisMonitor,HomeostasisSignals,
    InstinctReflex,OneShotThreatMemory,ReflexDecision,SafetySignals,ThreatMatch,
)
from .model_50m import CortexOutput,SingleAgent50MCortex


@dataclass(frozen=True)
class SingleAgentStep:
    reflex:ReflexDecision
    homeostasis:HomeostasisDecision
    threat_match:Optional[ThreatMatch]
    retrieved_episodes:tuple[RetrievedEpisode,...]
    cortex_output:Optional[CortexOutput]
    bypass_reason:Optional[str]


class SingleAgentRuntime:
    """One runtime agent only; no multi-agent registry or scheduler."""
    def __init__(self,cortex:SingleAgent50MCortex,*,episodic_store:Optional[SQLiteEpisodicStore]=None,
                 instinct:Optional[InstinctReflex]=None,homeostasis:Optional[HomeostasisMonitor]=None,
                 threat_memory:Optional[OneShotThreatMemory]=None):
        if not isinstance(cortex,SingleAgent50MCortex): raise TypeError("cortex must be SingleAgent50MCortex")
        self.cortex=cortex; self.episodic_store=episodic_store
        self.instinct=instinct or InstinctReflex()
        self.homeostasis=homeostasis or HomeostasisMonitor()
        self.threat_memory=threat_memory or OneShotThreatMemory()

    @staticmethod
    def _context(records:tuple[RetrievedEpisode,...],device,dtype,time_steps:int)->Optional[Tensor]:
        if not records: return None
        dims={len(x.record.context_vector) for x in records}
        if len(dims)!=1: raise ValueError("episode context dimensions differ")
        scores=[max(0.0,x.similarity) for x in records]; total=sum(scores)
        weights=[1/len(scores)]*len(scores) if total<=1e-12 else [s/total for s in scores]
        dim=next(iter(dims))
        values=[sum(x.record.context_vector[j]*weights[i] for i,x in enumerate(records)) for j in range(dim)]
        return torch.tensor(values,device=device,dtype=dtype).view(1,1,dim).expand(1,time_steps,dim)

    def step(self,input_ids:Tensor,*,safety:SafetySignals,homeostasis:HomeostasisSignals,
             sensory:Optional[Tensor]=None,vitals:Optional[Tensor]=None,
             observation_embedding:Optional[Sequence[float]]=None,
             initial_states:Optional[Sequence[Tensor]]=None,eos_mask:Optional[Tensor]=None)->SingleAgentStep:
        if not isinstance(input_ids,Tensor) or input_ids.ndim!=2 or input_ids.shape[0]!=1:
            raise ValueError("single-agent runtime requires input_ids shape [1,time]")
        reflex=self.instinct.evaluate(safety)
        homeo=self.homeostasis.evaluate(homeostasis)
        if reflex.overridden_cortex:
            return SingleAgentStep(reflex,homeo,None,(),None,"reflex safety override")
        if homeo.pause_cortex:
            return SingleAgentStep(reflex,homeo,None,(),None,"compute budget exhausted")
        threat=self.threat_memory.match(observation_embedding) if observation_embedding is not None else None
        retrieved=()
        if self.episodic_store is not None and observation_embedding is not None:
            retrieved=self.episodic_store.retrieve(observation_embedding,top_k=5)
        mem=self._context(retrieved,self.cortex.token_embedding.weight.device,
                          self.cortex.token_embedding.weight.dtype,input_ids.shape[1])
        output=self.cortex(input_ids,sensory=sensory,vitals=vitals,memory_context=mem,
                           initial_states=initial_states,eos_mask=eos_mask)
        return SingleAgentStep(reflex,homeo,threat,retrieved,output,None)

    def store_experience(self,embedding:Sequence[float],context:Sequence[float],*,
                         action:str,outcome:str,prediction_error:float,
                         storage_consent:bool,threat_tag:Optional[str]=None)->int:
        if storage_consent is not True: raise PermissionError("experience storage requires explicit consent")
        if self.episodic_store is None: raise RuntimeError("episodic storage is not configured")
        return self.episodic_store.add(embedding,context,action=action,outcome=outcome,
            prediction_error=prediction_error,threat_tag=threat_tag)


__all__=["SingleAgentStep","SingleAgentRuntime"]
