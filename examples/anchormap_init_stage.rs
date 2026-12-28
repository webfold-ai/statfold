use statfold::anchormap::init::*;use std::{fs::File,io::Write,time::Instant};
fn doubles(p:&str,v:impl IntoIterator<Item=f64>){let mut f=File::create(p).unwrap();for x in v{f.write_all(&x.to_le_bytes()).unwrap();}}
fn floats(p:&str,v:impl IntoIterator<Item=f32>){let mut f=File::create(p).unwrap();for x in v{f.write_all(&x.to_le_bytes()).unwrap();}}
fn ints(p:&str,v:impl IntoIterator<Item=usize>){let mut f=File::create(p).unwrap();for x in v{f.write_all(&(x as i64).to_le_bytes()).unwrap();}}
fn main(){let(n,d,k)=(37usize,5usize,12usize);let x:Vec<f32>=(0..n).flat_map(|i|(0..d).map(move|j|(((i*41+j*13+i*j*17)%97)as f32-48.)/29.)).collect();let first:Vec<_>=(0..n).map(|i|(i*7)%n).collect();let perms:Vec<Vec<_>>=(0..3).map(|h|(0..n).map(|i|(i*(11+h*2)+h)%n).collect()).collect();let c=emeans_with_permutations(&x,n,d,k,&first,&perms,16).unwrap();
floats("x.f32",x.iter().copied());ints("first.i64",first);ints("perms.i64",perms.into_iter().flatten());floats("centres.f32",c.values.iter().copied());ints("assign.i64",c.assignment.iter().copied());ints("counts.i64",c.counts.iter().copied());
let ds=centre_distances(&c.values,k,d).unwrap();doubles("ds.f64",ds.iter().copied());let y=classical_mds(&ds,k).unwrap();doubles("mds.f64",y.iter().flatten().copied());
for arm in 0..3 {let mut w:Vec<_>=(0..k).map(|i|((i%3)+1)as f64).collect();if arm==1{w[2]=0.;w[7]=0.;}if arm==2{w.fill(0.);w[0]=2.;w[1]=2.;}let z=weighted_smacof(&ds,&y,&w,30).unwrap();doubles(&format!("w{arm}.f64"),w);doubles(&format!("sm{arm}.f64"),z.iter().flatten().copied());}
let off=local_offsets(&x,n,d,&c.values,&y,&c.assignment,7).unwrap();floats("offset.f32",off.iter().flatten().copied());
let t=Instant::now();let init=centre_initial(&x,n,d,&c,&ds,30,7,10.).unwrap();println!("centre_init_ms={}",t.elapsed().as_secs_f64()*1000.);floats("centre_initial.f32",init.iter().flatten().copied());
}
