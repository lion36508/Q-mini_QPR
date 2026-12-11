# SPDX-License-Identifier: Apache-2.0
"""Non-neural reflex, homeostasis and one-shot association for one agent."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import math
from typing import Optional, Sequence


class ReflexAction(str,Enum):
    NONE="NONE"
    EMERGENCY_STOP="EMERGENCY_STOP"
    WITHDRAW_FROM_THREAT="WITHDRAW_FROM_THREAT"
    REQUEST_HELP="REQUEST_HELP"


@dataclass(frozen=True)
class SafetySignals:
    sensor_valid:bool=True
    actuator_fault:bool=False
    collision_imminent:bool=False
    withdraw_available:bool=True
    damage_level:float=0.0

    def __post_init__(self):
        for n in ("sensor_valid","actuator_fault","collision_imminent","withdraw_available"):
            if not isinstance(getattr(self,n),bool): raise TypeError(f"{n} must be bool")
        if isinstance(self.damage_level,bool) or not isinstance(self.damage_level,(int,float)):
            raise TypeError("damage_level must be numeric")
        if not math.isfinite(float(self.damage_level)) or not 0<=self.damage_level<=1:
            raise ValueError("damage_level must be finite and in [0,1]")


@dataclass(frozen=True)
class ReflexDecision:
    action:ReflexAction
    overridden_cortex:bool
    request_help:bool
    reason:str


class InstinctReflex:
    def __init__(self,damage_threshold:float=0.85):
        if isinstance(damage_threshold,bool) or not isinstance(damage_threshold,(int,float)):
            raise TypeError("damage_threshold must be numeric")
        if not math.isfinite(float(damage_threshold)) or not 0<damage_threshold<=1:
            raise ValueError("damage_threshold must be in (0,1]")
        self.damage_threshold=float(damage_threshold)

    def evaluate(self,s:SafetySignals)->ReflexDecision:
        if not isinstance(s,SafetySignals): raise TypeError("s must be SafetySignals")
        if not s.sensor_valid:
            return ReflexDecision(ReflexAction.EMERGENCY_STOP,True,True,"invalid safety sensor")
        if s.actuator_fault:
            return ReflexDecision(ReflexAction.EMERGENCY_STOP,True,True,"actuator fault")
        hazard=s.collision_imminent or s.damage_level>=self.damage_threshold
        if hazard and s.withdraw_available:
            return ReflexDecision(ReflexAction.WITHDRAW_FROM_THREAT,True,True,"emergency threshold")
        if hazard:
            return ReflexDecision(ReflexAction.EMERGENCY_STOP,True,True,"withdrawal unavailable")
        return ReflexDecision(ReflexAction.NONE,False,False,"no reflex override")


@dataclass(frozen=True)
class HomeostasisSignals:
    resource_level:float=1.0
    fatigue_level:float=0.0
    compute_budget:float=1.0
    damage_level:float=0.0

    def __post_init__(self):
        for n in ("resource_level","fatigue_level","compute_budget","damage_level"):
            v=getattr(self,n)
            if isinstance(v,bool) or not isinstance(v,(int,float)): raise TypeError(f"{n} must be numeric")
            if not math.isfinite(float(v)) or not 0<=v<=1: raise ValueError(f"{n} must be in [0,1]")


@dataclass(frozen=True)
class HomeostasisDecision:
    compute_scale:float
    request_help:bool
    pause_cortex:bool
    reason:str


class HomeostasisMonitor:
    def __init__(self,low_resource:float=0.15,high_fatigue:float=0.90,min_compute:float=0.01):
        for v,n in ((low_resource,"low_resource"),(high_fatigue,"high_fatigue"),(min_compute,"min_compute")):
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(float(v)) or not 0<=v<=1:
                raise ValueError(f"{n} must be in [0,1]")
        self.low_resource=float(low_resource)
        self.high_fatigue=float(high_fatigue)
        self.min_compute=float(min_compute)

    def evaluate(self,s:HomeostasisSignals)->HomeostasisDecision:
        if not isinstance(s,HomeostasisSignals): raise TypeError("s must be HomeostasisSignals")
        pause=s.compute_budget<=self.min_compute
        help_needed=(s.resource_level<=self.low_resource or s.fatigue_level>=self.high_fatigue or s.damage_level>=0.5)
        reason=("compute budget exhausted" if pause else
                "resource/damage threshold reached" if help_needed else "operating limits normal")
        return HomeostasisDecision(min(1.0,max(0.0,s.compute_budget)),help_needed or pause,pause,reason)


@dataclass(frozen=True)
class ThreatMatch:
    memory_id:int
    similarity:float
    tag:str


@dataclass
class _ThreatRecord:
    memory_id:int
    vector:tuple[float,...]
    tag:str
    severity:float


class OneShotThreatMemory:
    """Non-gradient threat association; verified writes only, editable/forgettable."""
    def __init__(self,capacity:int=4096,similarity_threshold:float=0.78):
        if isinstance(capacity,bool) or not isinstance(capacity,int) or capacity<=0:
            raise ValueError("capacity must be a positive integer")
        if isinstance(similarity_threshold,bool) or not isinstance(similarity_threshold,(int,float)):
            raise TypeError("similarity_threshold must be numeric")
        if not math.isfinite(float(similarity_threshold)) or not -1<=similarity_threshold<=1:
            raise ValueError("similarity_threshold must be in [-1,1]")
        self.capacity=capacity
        self.similarity_threshold=float(similarity_threshold)
        self.records:list[_ThreatRecord]=[]
        self.next_id=1

    @staticmethod
    def _normalize(values:Sequence[float])->tuple[float,...]:
        if isinstance(values,(str,bytes,bytearray)): raise TypeError("vector must be numeric sequence")
        try: v=tuple(float(x) for x in values)
        except (TypeError,ValueError,OverflowError) as exc: raise TypeError("invalid vector") from exc
        if not v or any(not math.isfinite(x) for x in v): raise ValueError("vector must be finite/non-empty")
        norm=math.sqrt(math.fsum(x*x for x in v))
        if norm<=1e-12: raise ValueError("zero vector is not allowed")
        return tuple(x/norm for x in v)

    def remember(self,vector:Sequence[float],*,tag:str,severity:float,verified:bool)->int:
        if verified is not True: raise PermissionError("threat memory requires a verified event")
        if not isinstance(tag,str) or not tag.strip(): raise ValueError("tag must be non-empty")
        if isinstance(severity,bool) or not isinstance(severity,(int,float)) or not math.isfinite(float(severity)) or not 0<=severity<=1:
            raise ValueError("severity must be in [0,1]")
        v=self._normalize(vector)
        if self.records and len(v)!=len(self.records[0].vector): raise ValueError("vector dimension mismatch")
        mid=self.next_id; self.next_id+=1
        self.records.append(_ThreatRecord(mid,v,tag,float(severity)))
        if len(self.records)>self.capacity: self.records.pop(0)
        return mid

    def match(self,vector:Sequence[float])->Optional[ThreatMatch]:
        if not self.records: return None
        q=self._normalize(vector)
        if len(q)!=len(self.records[0].vector): raise ValueError("vector dimension mismatch")
        scores=[math.fsum(a*b for a,b in zip(q,r.vector)) for r in self.records]
        i=max(range(len(scores)),key=scores.__getitem__)
        if scores[i]<self.similarity_threshold: return None
        r=self.records[i]
        return ThreatMatch(r.memory_id,scores[i],r.tag)

    def forget(self,memory_id:int)->bool:
        old=len(self.records)
        self.records=[r for r in self.records if r.memory_id!=memory_id]
        return len(self.records)!=old


__all__=["ReflexAction","SafetySignals","ReflexDecision","InstinctReflex",
         "HomeostasisSignals","HomeostasisDecision","HomeostasisMonitor",
         "ThreatMatch","OneShotThreatMemory"]
