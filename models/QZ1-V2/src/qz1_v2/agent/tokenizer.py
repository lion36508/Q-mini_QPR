# SPDX-License-Identifier: Apache-2.0
"""Deterministic UTF-8 byte tokenizer for the QZ1 V2 272-ID vocabulary.

IDs 0..255 are literal UTF-8 bytes. IDs 256..271 are structural tokens.
No learned BPE merges or pretrained tokenizer files are implied.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Iterable


SPECIAL_TOKENS=(
    "<pad>","<eos>","<bos>","<unk>","<system>","<user>","<assistant>",
    "<tool>","<image>","<audio>","<video>","<observation>","<action>",
    "<vitals>","<memory>","<end>",
)
SPECIAL_TO_ID={token:256+i for i,token in enumerate(SPECIAL_TOKENS)}
ID_TO_SPECIAL={value:key for key,value in SPECIAL_TO_ID.items()}
ROLE_TO_TOKEN={"system":"<system>","user":"<user>","assistant":"<assistant>","tool":"<tool>"}


class ByteLevelTokenizer:
    format_id="qz1-v2-utf8-byte-272-v1"
    vocab_size=272

    def __init__(self):
        self.special_to_id=dict(SPECIAL_TO_ID)
        self.id_to_special=dict(ID_TO_SPECIAL)

    @property
    def fingerprint(self)->str:
        payload=json.dumps(
            {"format":self.format_id,"vocab_size":self.vocab_size,
             "special_tokens":list(SPECIAL_TOKENS)},
            ensure_ascii=False,separators=(",",":"),sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def encode(self,text:str,*,add_bos:bool=False,add_eos:bool=False)->list[int]:
        if not isinstance(text,str): raise TypeError("text must be str")
        if not isinstance(add_bos,bool) or not isinstance(add_eos,bool):
            raise TypeError("add_bos and add_eos must be bool")
        ids=[258] if add_bos else []
        ids.extend(text.encode("utf-8"))
        if add_eos: ids.append(257)
        return ids

    def encode_message(self,role:str,text:str,*,add_bos:bool=True)->list[int]:
        if role not in ROLE_TO_TOKEN: raise ValueError("unsupported message role")
        ids=[258] if add_bos else []
        ids.append(self.special_to_id[ROLE_TO_TOKEN[role]])
        ids.extend(self.encode(text))
        ids.append(257)
        return ids

    def decode(self,token_ids:Iterable[int],*,skip_special_tokens:bool=True)->str:
        if not isinstance(skip_special_tokens,bool): raise TypeError("skip_special_tokens must be bool")
        pieces=[]
        raw=bytearray()
        def flush():
            if raw:
                pieces.append(raw.decode("utf-8",errors="replace"))
                raw.clear()
        for value in token_ids:
            if isinstance(value,bool) or not isinstance(value,int):
                raise TypeError("token IDs must be integers")
            if not 0<=value<self.vocab_size: raise ValueError("token ID outside vocabulary")
            if value<256:
                raw.append(value)
            else:
                flush()
                if not skip_special_tokens:
                    pieces.append(self.id_to_special[value])
        flush()
        return "".join(pieces)

    def save(self,path:str|Path)->None:
        payload={
            "format":self.format_id,
            "vocab_size":self.vocab_size,
            "special_tokens":list(SPECIAL_TOKENS),
            "fingerprint":self.fingerprint,
            "token_unit":"utf8_byte",
        }
        Path(path).write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n",encoding="utf-8")

    @classmethod
    def load(cls,path:str|Path)->"ByteLevelTokenizer":
        try:
            payload=json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError,json.JSONDecodeError) as exc:
            raise ValueError("invalid tokenizer manifest") from exc
        obj=cls()
        expected={
            "format":obj.format_id,
            "vocab_size":obj.vocab_size,
            "special_tokens":list(SPECIAL_TOKENS),
            "fingerprint":obj.fingerprint,
            "token_unit":"utf8_byte",
        }
        if payload!=expected: raise ValueError("tokenizer manifest/fingerprint mismatch")
        return obj


__all__=["ByteLevelTokenizer","SPECIAL_TOKENS","SPECIAL_TO_ID","ID_TO_SPECIAL"]
