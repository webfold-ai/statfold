// Actual standalone Workerd HTTP entrypoint test, no preview data restrictions.
import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {createServer} from "node:net";
import {randomBytes} from "node:crypto";
import {mkdtemp,writeFile,rm} from "node:fs/promises";
import {tmpdir} from "node:os";
import {resolve} from "node:path";
const dir=import.meta.dirname,state=await mkdtemp(resolve(tmpdir(),"statfold-api-test-"));
const token=randomBytes(32).toString("hex"),file=resolve(state,"token");await writeFile(file,token,{mode:0o600});
const socket=createServer();await new Promise((r,j)=>socket.listen(0,"127.0.0.1",r).once("error",j));
const port=socket.address().port;await new Promise(r=>socket.close(r));
const origin="http://127.0.0.1:"+port;
const child=spawn("sh",[resolve(dir,"run-local.sh")],{cwd:dir,env:{...process.env,STATFOLD_API_TOKEN_FILE:file,STATFOLD_LISTEN:"127.0.0.1:"+port},stdio:["ignore","pipe","pipe"],detached:true});
let diagnostics="";child.stderr.on("data",b=>diagnostics+=b.toString());child.stdout.on("data",b=>diagnostics+=b.toString());
async function stop(p){
 if(p.exitCode===null&&p.signalCode===null){
   await new Promise(resolve=>{
     const timer=setTimeout(()=>{try{process.kill(-p.pid,"SIGKILL")}catch{}resolve()},3000);
     p.once("exit",()=>{clearTimeout(timer);resolve()});
     try{process.kill(-p.pid,"SIGTERM")}catch{clearTimeout(timer);resolve()}
   });
 }
 p.stdout.destroy();p.stderr.destroy();
}
let passed=0;const status=async(p,n)=>{const r=await p;assert.equal(r.status,n,await r.clone().text());passed++;return r};
const post=(path,input,auth=token,extra={})=>fetch(origin+path,{method:"POST",headers:{"content-type":"application/json",...(auth?{authorization:"Bearer "+auth}:{}),...extra},body:typeof input==="string"?input:JSON.stringify(input)});
try{
 let ready=false;for(let i=0;i<80&&!ready;i++){if(child.exitCode!==null)throw Error(diagnostics);try{ready=(await fetch(origin+"/health",{signal:AbortSignal.timeout(200)})).ok}catch{}if(!ready)await new Promise(r=>setTimeout(r,100))}
 assert.ok(ready,diagnostics);
 assert.deepEqual(await(await status(fetch(origin+"/health"),200)).json(),{ok:true,service:"statfold-api",version:1});
 assert.equal((await(await status(fetch(origin+"/contract.json"),200)).json()).hosted_webfold_auth,false);
 await status(post("/v1/summary",{values:[3,4]},null),401);
 await status(post("/v1/summary",{values:[3,4]},"incorrect"),401);
 await status(post("/v1/summary",{values:[3,4]},"a".repeat(1024)),401);
 await status(post("/v1/summary",{values:[3,4]},token+", Bearer "+token),401);
 const r=await(await status(post("/v1/summary",{values:[1,2,null,3,4,5],quantiles:[0,0.5,1]}),200)).json();
 assert.equal(r.statistics.count,5);assert.equal(r.statistics.missing,1);assert.equal(r.statistics.mean,3);
 assert.equal(r.statistics.sample_variance,2.5);assert.equal(r.retained,false);
 for(const [i,v]of [1,3,5].entries())assert.ok(Math.abs(r.quantiles[i].value-v)/v<=0.01+1e-12);
 const second=await(await status(post("/v1/summary",{values:[1000,2000]}),200)).json();
 assert.equal(second.statistics.mean,1500);assert.equal(second.statistics.count,2);assert.equal(second.statistics.missing,0);
 const missing=await(await status(post("/v1/summary",{values:[null,null]}),200)).json();
 assert.equal(missing.statistics.mean,null);assert.equal(missing.quantiles[0].value,null);
 const merge=await(await status(post("/v1/merge",{a:[1,2,null,3],b:[4,5,null]}),200)).json();
 assert.equal(merge.merged.mean,3);assert.equal(merge.merged.sample_variance,2.5);assert.equal(merge.complement.mean,2);assert.equal(merge.complement.missing,1);
 await status(post("/v1/summary",{values:[1e101]}),400);
 await status(post("/v1/summary",{values:[1],quantiles:[1.5]}),400);
 await status(post("/v1/summary",{values:new Array(4097).fill(1)}),400);
 await status(post("/v1/summary",'{"values":[1],"values":[2]}'),400);
 await status(post("/v1/summary",{values:[1],unexpected:true}),400);
 await status(post("/v1/summary","x".repeat(128*1024+1)),413);
 await status(post("/v1/summary",{values:[1]},token,{origin:"https://not-your-origin.example"}),403);
 await status(post("/v1/summary?x=1",{values:[1]}),404);
 await status(post("/v1/merge",{a:[null],b:[1]}),422);
 await status(fetch(origin+"/v1/summary"),404);
 // A weak configured token must leave the actual service unavailable, not
 // open or issue an authorization. Relaunch the same self-host entrypoint.
 await stop(child);await writeFile(file,"a".repeat(64),{mode:0o600});
 const weak=spawn("sh",[resolve(dir,"run-local.sh")],{cwd:dir,env:{...process.env,STATFOLD_API_TOKEN_FILE:file,STATFOLD_LISTEN:"127.0.0.1:"+port},stdio:["ignore","pipe","pipe"],detached:true});
 weak.stderr.resume();weak.stdout.resume();
 try{
   let available=false;for(let i=0;i<80&&!available;i++){if(weak.exitCode!==null)break;try{available=(await fetch(origin+"/health",{signal:AbortSignal.timeout(200)})).status===503}catch{}if(!available)await new Promise(r=>setTimeout(r,100))}
   assert.ok(available,"weak secret must fail closed");
   await status(fetch(origin+"/health"),503);
   await status(post("/v1/summary",{values:[1]},"a".repeat(64)),503);
 }finally{await stop(weak)}
 assert.ok(!diagnostics.includes(token),"token must not appear in process output");
 console.log("PASS",passed,"actual Workerd HTTP API assertions (caller data, Rust Statfold, operator bearer, no external services)");
}finally{
 await stop(child);await rm(state,{recursive:true,force:true});
}
