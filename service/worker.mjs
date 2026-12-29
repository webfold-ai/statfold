// Thin HTTP host; every statistic is computed by the real Rust Statfold API.
import module from "./statfold_api_bg.wasm";
import {initSync,authorize,invoke} from "./web/statfold_api.js";
initSync({module});
const MAX=128*1024;
const headers={"cache-control":"no-store","x-content-type-options":"nosniff","referrer-policy":"no-referrer"};
const json=(status,value)=>Response.json(value,{status,headers});
const contract={version:1,authentication:"operator Bearer token (64 lowercase hex characters)",max_body_bytes:MAX,
 max_values:4096,operations:[
 {method:"POST",path:"/v1/summary",input:{values:"1..4096 finite f64 or null values",quantiles:"optional array of 0..16 probabilities in [0,1] (default [0.5])"},output:"count/missing/mean/sample variance/standard deviation/SEM and requested DdSketch quantiles"},
 {method:"POST",path:"/v1/merge",input:{a:"finite f64 or null",b:"finite f64 or null",limit:"4096 combined rows, at least one finite value each"},output:"both groups, merge and verified complement"}
 ],retained:false,hosted_webfold_auth:false};
async function body(request){
 const l=request.headers.get("content-length"),enc=request.headers.get("content-encoding"),ct=request.headers.get("content-type");
 if(!/^application\/json(?:;\s*charset=utf-8)?$/i.test(ct??"")||enc&&enc!=="identity"||!request.body)
  return {status:400,error:"invalid_body"};
 if(l!==null&&(!/^\d{1,9}$/.test(l)||Number(l)===0))return {status:400,error:"invalid_body"};
 if(l!==null&&Number(l)>MAX)return {status:413,error:"body_limit"};
 const out=new Uint8Array(MAX),reader=request.body.getReader();let n=0;
 try{while(true){const {done,value}=await reader.read();if(done)break;
 if(value.byteLength>MAX-n){await reader.cancel();return {status:413,error:"body_limit"}}
 out.set(value,n);n+=value.byteLength}
 if(!n||l!==null&&n!==Number(l))return {status:400,error:"invalid_body"};
 return {bytes:out.subarray(0,n)};
 }catch{return {status:400,error:"invalid_body"}}finally{reader.releaseLock()}
}
export default {async fetch(request,env){
 const url=new URL(request.url);
 if(url.search||url.hash)return json(404,{error:"not_found"});
 if(request.headers.get("origin")&&request.headers.get("origin")!==url.origin)return json(403,{error:"origin_refused"});
 // Bound the Rust/WASM string transfer; never retain or log credential values.
 const configured=env.STATFOLD_API_TOKEN;
 const secret=typeof configured==="string"&&configured.length===64?configured:"";
 const supplied=request.headers.get("authorization")??"";
 const gate=authorize(secret,supplied.length<=71?supplied:"");
 if(request.method==="GET"&&url.pathname==="/health")return json(gate===0?503:200,{ok:gate!==0,service:"statfold-api",version:1});
 if(request.method==="GET"&&url.pathname==="/contract.json")return json(200,contract);
 if(request.method!=="POST"||!["/v1/summary","/v1/merge"].includes(url.pathname))return json(404,{error:"not_found"});
 if(gate===0)return json(503,{error:"unconfigured"});
 if(gate!==1)return new Response(JSON.stringify({error:"unauthenticated"}),{status:401,headers:{...headers,"content-type":"application/json","www-authenticate":"Bearer"}});
 const b=await body(request);if(!b.bytes)return json(b.status,{error:b.error});
 let result;
 try{result=invoke(url.pathname,b.bytes);
 return new Response(result.body(),{status:result.status(),headers:{...headers,"content-type":"application/json"}});
 }catch{return json(503,{error:"unavailable"})}finally{result?.free()}
}};
