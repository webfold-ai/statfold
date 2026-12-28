use statfold::anchormap::global::*;use std::{fs::File,io::Write};
fn floats(p:&str,v:impl IntoIterator<Item=f32>){let mut f=File::create(p).unwrap();for x in v{f.write_all(&x.to_le_bytes()).unwrap();}}
fn doubles(p:&str,v:impl IntoIterator<Item=f64>){let mut f=File::create(p).unwrap();for x in v{f.write_all(&x.to_le_bytes()).unwrap();}}
fn ints(p:&str,v:impl IntoIterator<Item=usize>){let mut f=File::create(p).unwrap();for x in v{f.write_all(&(x as i64).to_le_bytes()).unwrap();}}
fn main(){let(n,d,k)=(97,4,11);let x:Vec<f32>=(0..n).flat_map(|i|(0..d).map(move|j|(((i*41+j*13+i*j*17)%97)as f32-48.)/29.)).collect();let y:Vec<_>=(0..n).map(|i|[x[i*d]*0.4,x[i*d+1]*0.5]).collect();let labels:Vec<_>=(0..n).map(|i|i%10).collect();let mut rank:Vec<_>=(0..1234).map(|i|((i*73%997)as f32/117.).sqrt()).collect();floats("rank-in.f32",rank.iter().copied());rank_targets(&mut rank).unwrap();floats("rank-out.f32",rank);
let c=ClusterSample::from_labels(&x,n,d,&labels,k).unwrap();let(f,r)=c.forces(&y,0.5,1.).unwrap();floats("global-y.f32",y.iter().flatten().copied());ints("global-labels.i64",labels.into_iter());doubles("cluster-target.f64",c.targets().iter().copied());floats("cluster-out.f32",f.iter().flatten().copied());doubles("cluster-corr.f64",[r]);
let centers=&x[..k*d];let g=centre_geodesic(centers,k,d,3).unwrap();floats("geo-centres.f32",centers.iter().copied());doubles("geo-out.f64",g);
}
