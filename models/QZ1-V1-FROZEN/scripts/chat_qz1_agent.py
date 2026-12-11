#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""QZ1 CPU chat with opt-in episodic memory and correction capture."""
from __future__ import annotations
import argparse, json, os, re, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import torch
from qz1.agent_runtime_40m import QZ1AgentMemoryStore,QZ1DriveEngine,build_agent_system_context
from qz1.advanced_brain_40m import QZ1AdvancedMemoryState, load_qz1_advanced_package
from qz1.advanced_generation_40m import QZ1AdvancedBrainGenerator
from qz1.conversation_tokenizer import ByteConversationTokenizer

def resolve_external(path,model_dir,training_dir,label):
    if path is None: return None
    if path.is_symlink(): raise ValueError(label+" cannot be a symlink")
    for parent in (path.parent,*path.parent.parents):
        if parent.exists() and parent.is_symlink(): raise ValueError(label+" cannot pass through a symlink")
    target=path.expanduser().resolve()
    for root in [model_dir]+([training_dir] if training_dir else []):
        try: target.relative_to(root)
        except ValueError: continue
        raise ValueError(label+" must be outside model and training directories")
    if target.exists() and not target.is_file(): raise IsADirectoryError(target)
    return target

def save_state(path,state):
    if path is None: return
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+".",suffix=".tmp",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            torch.save(state.state_dict(),f); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    except BaseException:
        try: os.unlink(tmp)
        except FileNotFoundError: pass
        raise

def help_text(enabled):
    print("Commands: /help /drives /reset /exit")
    if enabled:
        print("/remember TEXT | /remember-preference TEXT | /remember-goal TEXT | /memory | /forget ID")
        print("/correct TEXT (after an answer) | /corrections | /confirm-correction ID")
        print("/export-learning (verified corrections only; pending manual review)")
    else: print("Long-term memory disabled; relaunch with --agent-memory PATH.")

def command(line,store,last_turn,engine):
    if line=="/memory" and store:
        rows=store.active(); print(f"{len(rows)} active memory item(s)")
        for r in rows[-20:]: print(r["id"],r["kind"],r["trust"],r["text"][:200].replace("\n"," "))
        return True
    for prefix,kind in (("/remember-preference ","preference"),("/remember-goal ","goal"),("/remember ","note")):
        if line.startswith(prefix) and store:
            print("Saved:",store.remember(line[len(prefix):].strip(),kind)); return True
    if line=="/corrections" and store:
        rows=[r for r in store.active() if r["kind"]=="correction" and r["trust"]=="needs_verification"]
        if not rows: print("No pending corrections.")
        for row in rows[-20:]: print(row["id"],row["text"])
        print("Review each correction before /confirm-correction ID.")
        return True
    if line=="/export-learning" and store:
        destination=store.path.parent/"exports"/"verified-corrections.jsonl"
        path,count,digest=store.export_verified_corrections(destination)
        print("Exported",count,"user-confirmed correction(s):",path)
        print("SHA-256:",digest)
        print("Status: pending manual review; no model weights were changed.")
        return True
    if line.startswith("/correct ") and store:
        if last_turn is None: print("Ask a normal question first."); return True
        rid=store.correct(last_turn[0],last_turn[1],line[9:].strip())
        triggered=engine.activate(request_active=True,correction_event=True)
        print("Correction candidate saved:",rid,"(unverified; model weights unchanged)")
        print("Triggered goal:",triggered.active_goals[-1]); return True
    if line.startswith("/confirm-correction ") and store:
        rid=store.confirm_correction(line[len("/confirm-correction "):].strip())
        print("User-confirmed correction:",rid,"(not independent fact verification; no weight update)"); return True
    if line.startswith("/forget ") and store:
        store.forget(line[8:].strip()); print("Memory hidden by tombstone."); return True
    return False

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model-package",type=Path,required=True)
    p.add_argument("--training-dir",type=Path,default=None)
    p.add_argument("--session-state",type=Path,default=None)
    p.add_argument("--agent-memory",type=Path,default=None)
    p.add_argument("--memory-items",type=int,default=4)
    p.add_argument("--max-new-tokens",type=int,default=128)
    p.add_argument("--allow-untrained",action="store_true")
    p.add_argument("--allow-unvalidated",action="store_true")
    a=p.parse_args()
    if type(a.memory_items) is not int or not 1<=a.memory_items<=20 or a.max_new_tokens<=0: raise ValueError("invalid memory-items or max-new-tokens")
    model_dir=a.model_package.expanduser().resolve()
    training=a.training_dir.expanduser().resolve() if a.training_dir else None
    session=resolve_external(a.session_state,model_dir,training,"session state")
    memory=resolve_external(a.agent_memory,model_dir,training,"agent memory")
    if session and memory and session==memory: raise ValueError("session state and memory must use different files")
    model=load_qz1_advanced_package(str(model_dir),device="cpu")
    tokenizer=ByteConversationTokenizer.load(model_dir/"tokenizer.json")
    manifest=json.loads((model_dir/"manifest.json").read_text(encoding="utf-8"))
    integration=manifest.get("advanced_integration",{})
    history=integration.get("training_history",[]) if isinstance(integration,dict) else []
    conversation_records=[
        row for row in history
        if isinstance(row,dict) and row.get("stage")=="conversation"
        and isinstance(row.get("best_validation_loss"),(int,float))
        and not isinstance(row.get("best_validation_loss"),bool)
    ]
    trained=bool(conversation_records)
    validated=trained and all(
        torch.isfinite(torch.tensor(float(row["best_validation_loss"])))
        for row in conversation_records
    )
    if not trained and not a.allow_untrained:
        raise RuntimeError("The same Drive model has not completed English conversation training; run Stage 0 and Stage 1 first. --allow-untrained is only for a smoke test.")
    if trained and not validated and not a.allow_unvalidated:
        raise RuntimeError("The active model has no finite held-out English conversation validation record.")
    latest_conversation=conversation_records[-1] if conversation_records else {}
    meta={
        "trained":trained,
        "validated":validated,
        "step":latest_conversation.get("step",0),
        "training_status":integration.get("training_status","initialized_not_trained"),
        "trained_stage":integration.get("trained_stage","none"),
        "parameter_count":integration.get("advanced_parameter_count"),
        "checkpoint":integration.get("active_checkpoint","advanced_initial_checkpoint.pt"),
    }
    torch.set_num_threads(max(1,min(2,os.cpu_count() or 1)))
    model.eval(); chat=QZ1AdvancedBrainGenerator(model,tokenizer)
    store=QZ1AgentMemoryStore(memory) if memory else None
    engine=QZ1DriveEngine(); state=model.initial_memory_state(batch_size=1,device="cpu")
    if session and session.is_file():
        state=QZ1AdvancedMemoryState.from_state_dict(torch.load(session,map_location="cpu",weights_only=True))
        if state.base_state.batch_size not in (None,1) or state.base_state.model_fingerprint!=model.base.session_fingerprint:
            raise ValueError("saved advanced working memory belongs to another model or tokenizer")
    print(f"QZ1 Advanced Brain | trained={meta['trained']} | validated={meta['validated']} | step={meta['step']} | CPU")
    if store: print("Persistent memory:",store.path)
    if not meta["trained"]: print("WARNING: random initialization; generated replies are not meaningful.")
    help_text(store is not None); last_turn=None
    while True:
        try: line=input("You: ").strip()
        except (EOFError,KeyboardInterrupt): print(); break
        if not line: continue
        if line=="/exit": break
        if line=="/help": help_text(store is not None); continue
        if line=="/reset":
            state=model.reset_memory_state(batch_size=1,device="cpu"); last_turn=None
            print("Working memory reset; long-term memory retained."); continue
        if line=="/drives":
            d=engine.activate(request_active=False)
            print("Active goals:",*d.active_goals,sep="\n- "); print("Boundaries:",*d.boundaries,sep="\n- "); continue
        if line.startswith("/"):
            try:
                if command(line,store,last_turn,engine): continue
            except (ValueError,KeyError) as exc: print("Command rejected:",exc); continue
            print("Unknown command; use /help."); continue
        recalled=store.search(line,a.memory_items) if store else []
        folded=line.casefold()
        verification_markers=(
            "not sure","uncertain","verify","double check","check the source",
            "source","latest","current","prove","evidence","confirm",
            "पक्का","जांच","जाँच","स्रोत","नवीनतम","ताज़ा","सही है",
        )
        uncertainty_event=any(marker in folded for marker in verification_markers)
        drives=engine.activate(
            request_active=True,
            memory_hits=len(recalled),
            uncertainty_event=uncertainty_event,
        )
        system=build_agent_system_context("You are a helpful assistant. Reply clearly and accurately in English.",recalled,drives)
        result=chat.generate_reply(
            [{"role":"system","content":system},{"role":"user","content":line}],
            memory_state=state,max_new_tokens=a.max_new_tokens,do_sample=False,
        )
        state=result.memory_state; last_turn=(line,result.text)
        print("Assistant:",result.text or "[no text generated]")
        words=re.findall(r"\w+",result.text.casefold())
        grams=[tuple(words[i:i+4]) for i in range(max(0,len(words)-3))]
        if not words: print("[Self-check: empty response; factual verification is not performed.]")
        elif len(grams)>=8 and 1-len(set(grams))/len(grams)>.45: print("[Self-check: repetitive response; factual verification is not performed.]")
        save_state(session,state)
    save_state(session,state)
    return 0

if __name__=="__main__": raise SystemExit(main())
