import {test} from "node:test";
import assert from "node:assert/strict";
import {PRESETS,encodeSession,decodeSession,saveLocal,readLocal,clearLocal,STORAGE_KEY} from "../session.mjs";
test("strict schema and frozen model identity",()=>{
 const p=PRESETS.balanced;assert.deepEqual(decodeSession(JSON.stringify(encodeSession(p))),p);
 for(const bad of [{...encodeSession(p),raw:[1,2,3]}, {...encodeSession(p),model_sha256:"wrong"}, {...encodeSession(p),policy:{...p,threshold:1.1}},{...encodeSession(p),policy:{...p,budget_ms:"3"}}])assert.throws(()=>decodeSession(JSON.stringify(bad)));
 assert.throws(()=>decodeSession(" ".repeat(4097)));
});
test("local storage contains policy only",()=>{
 const m=new Map(),storage={getItem:k=>m.get(k)??null,setItem:(k,v)=>m.set(k,v),removeItem:k=>m.delete(k)};
 assert.equal(readLocal(storage),null);saveLocal(storage,PRESETS.full);assert.deepEqual(readLocal(storage),PRESETS.full);
 assert.deepEqual(Object.keys(JSON.parse(m.get(STORAGE_KEY))).sort(),["model_sha256","policy","schema"]);clearLocal(storage);assert.equal(readLocal(storage),null);
});
