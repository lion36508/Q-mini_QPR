# SPDX-License-Identifier: Apache-2.0
"""Opt-in SQLite episodic backend; exact retrieval for small-scale validation.

The exact query scans O(N*d). It is not a millisecond index for billions of
records or a claim that 5 TB Google Drive storage is a hot vector database.
"""
from __future__ import annotations
from dataclasses import dataclass
import json, math, sqlite3, struct, threading, time
from typing import Optional, Sequence


@dataclass(frozen=True)
class EpisodeRecord:
    episode_id:int
    action:str
    outcome:str
    prediction_error:float
    threat_tag:Optional[str]
    embedding:tuple[float,...]
    context_vector:tuple[float,...]
    created_at:float


@dataclass(frozen=True)
class RetrievedEpisode:
    record:EpisodeRecord
    similarity:float


class SQLiteEpisodicStore:
    def __init__(self,path:str=":memory:"):
        if not isinstance(path,str) or not path: raise ValueError("path must be non-empty")
        self.db=sqlite3.connect(path,check_same_thread=False)
        self.db.execute("""CREATE TABLE IF NOT EXISTS episodes(
          id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL NOT NULL,
          embedding BLOB NOT NULL, embedding_dim INTEGER NOT NULL,
          context BLOB NOT NULL, context_dim INTEGER NOT NULL,
          action TEXT NOT NULL, outcome TEXT NOT NULL,
          error REAL NOT NULL, threat_tag TEXT)""")
        self.db.execute("CREATE INDEX IF NOT EXISTS episodes_error ON episodes(error DESC,id ASC)")
        self.db.commit(); self.lock=threading.RLock(); self.closed=False

    @staticmethod
    def _vec(xs:Sequence[float],name:str)->tuple[float,...]:
        if isinstance(xs,(str,bytes,bytearray)): raise TypeError(f"{name} must be numeric sequence")
        try: v=tuple(float(x) for x in xs)
        except (TypeError,ValueError,OverflowError) as e: raise TypeError(f"{name} invalid") from e
        if not v or any(not math.isfinite(x) for x in v): raise ValueError(f"{name} must be finite/non-empty")
        if math.sqrt(math.fsum(x*x for x in v))<=1e-12: raise ValueError(f"{name} cannot be zero")
        return v

    @staticmethod
    def _pack(v:tuple[float,...])->bytes: return struct.pack("<"+"f"*len(v),*v)

    @staticmethod
    def _unpack(blob:bytes,n:int)->tuple[float,...]:
        if len(blob)!=4*n: raise ValueError("stored vector byte length mismatch")
        return struct.unpack("<"+"f"*n,blob)

    @classmethod
    def _record(cls,row)->EpisodeRecord:
        i,created,emb,ed,ctx,cd,act,out,err,tag=row
        return EpisodeRecord(int(i),json.loads(act),json.loads(out),float(err),tag,
                             cls._unpack(emb,int(ed)),cls._unpack(ctx,int(cd)),float(created))

    def add(self,embedding:Sequence[float],context_vector:Sequence[float],*,
            action:str,outcome:str,prediction_error:float,threat_tag:Optional[str]=None)->int:
        if self.closed: raise RuntimeError("store is closed")
        e,c=self._vec(embedding,"embedding"),self._vec(context_vector,"context_vector")
        if not isinstance(action,str) or not isinstance(outcome,str): raise TypeError("action/outcome must be strings")
        if isinstance(prediction_error,bool) or not isinstance(prediction_error,(int,float)) or not math.isfinite(float(prediction_error)) or prediction_error<0:
            raise ValueError("prediction_error must be finite and non-negative")
        if threat_tag is not None and not isinstance(threat_tag,str): raise TypeError("threat_tag must be str or None")
        with self.lock:
            cur=self.db.execute("INSERT INTO episodes(created,embedding,embedding_dim,context,context_dim,action,outcome,error,threat_tag) VALUES(?,?,?,?,?,?,?,?,?)",
                (time.time(),self._pack(e),len(e),self._pack(c),len(c),json.dumps(action),json.dumps(outcome),float(prediction_error),threat_tag))
            self.db.commit(); return int(cur.lastrowid)

    def count(self)->int:
        if self.closed: raise RuntimeError("store is closed")
        with self.lock: return int(self.db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])

    def retrieve(self,query:Sequence[float],*,top_k:int=5)->tuple[RetrievedEpisode,...]:
        if self.closed: raise RuntimeError("store is closed")
        q=self._vec(query,"query")
        if isinstance(top_k,bool) or not isinstance(top_k,int) or top_k<=0: raise ValueError("top_k must be positive")
        with self.lock:
            rows=self.db.execute("SELECT id,created,embedding,embedding_dim,context,context_dim,action,outcome,error,threat_tag FROM episodes").fetchall()
        qn=math.sqrt(math.fsum(x*x for x in q)); matches=[]
        for row in rows:
            rec=self._record(row)
            if len(rec.embedding)!=len(q): continue
            en=math.sqrt(math.fsum(x*x for x in rec.embedding))
            score=math.fsum(a*b for a,b in zip(q,rec.embedding))/(qn*en)
            matches.append(RetrievedEpisode(rec,score))
        matches.sort(key=lambda x:(-x.similarity,x.record.episode_id))
        return tuple(matches[:top_k])

    def select_surprising(self,*,top_fraction:float=0.01,min_records:int=1,max_records:int=128)->tuple[EpisodeRecord,...]:
        if self.closed: raise RuntimeError("store is closed")
        if isinstance(top_fraction,bool) or not isinstance(top_fraction,(int,float)) or not math.isfinite(float(top_fraction)) or not 0<top_fraction<=1:
            raise ValueError("top_fraction must be in (0,1]")
        if any(isinstance(x,bool) or not isinstance(x,int) or x<=0 for x in (min_records,max_records)):
            raise ValueError("min_records and max_records must be positive integers")
        with self.lock:
            n=self.count()
            if not n: return ()
            limit=min(max_records,max(min_records,math.ceil(n*top_fraction)))
            rows=self.db.execute("SELECT id,created,embedding,embedding_dim,context,context_dim,action,outcome,error,threat_tag FROM episodes ORDER BY error DESC,id ASC LIMIT ?",(limit,)).fetchall()
        return tuple(self._record(row) for row in rows)

    def close(self):
        if not self.closed:
            with self.lock: self.db.close(); self.closed=True

    def __enter__(self): return self
    def __exit__(self,*args): self.close()


__all__=["EpisodeRecord","RetrievedEpisode","SQLiteEpisodicStore"]
