import {MODEL_SHA256} from "./engine.mjs";
export const STORAGE_KEY="siliconforge.session.v1";
export const PRESETS=Object.freeze({
 balanced:Object.freeze({mode:"auto",threshold:.85,budget_ms:3}),
 economical:Object.freeze({mode:"auto",threshold:.9,budget_ms:1}),
 abstain:Object.freeze({mode:"auto",threshold:1,budget_ms:0}),
 full:Object.freeze({mode:"full",threshold:.85,budget_ms:3})
});
export function validatePolicy(p){
 if(!p||typeof p!=="object"||Array.isArray(p)||Object.keys(p).sort().join()!=="budget_ms,mode,threshold"||
 !["auto","shallow","full"].includes(p.mode)||typeof p.threshold!=="number"||!Number.isFinite(p.threshold)||p.threshold<0||p.threshold>1||
 typeof p.budget_ms!=="number"||!Number.isFinite(p.budget_ms)||p.budget_ms<0||p.budget_ms>5||
 Math.abs(p.threshold*100-Math.round(p.threshold*100))>1e-8||Math.abs(p.budget_ms*10-Math.round(p.budget_ms*10))>1e-8)throw Error("Invalid policy");
 return {mode:p.mode,threshold:p.threshold,budget_ms:p.budget_ms};
}
export function encodeSession(policy){
 return {schema:1,model_sha256:MODEL_SHA256,policy:validatePolicy(policy)};
}
export function decodeSession(text){
 if(typeof text!=="string"||text.length>4096)throw Error("Session too large");
 const s=JSON.parse(text);
 if(!s||typeof s!=="object"||Array.isArray(s)||Object.keys(s).sort().join()!=="model_sha256,policy,schema"||s.schema!==1||s.model_sha256!==MODEL_SHA256)throw Error("Incompatible session");
 return validatePolicy(s.policy);
}
export function readLocal(storage){
 const raw=storage.getItem(STORAGE_KEY);return raw===null?null:decodeSession(raw);
}
export function saveLocal(storage,policy){storage.setItem(STORAGE_KEY,JSON.stringify(encodeSession(policy)));}
export function clearLocal(storage){storage.removeItem(STORAGE_KEY);}
